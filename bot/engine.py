"""Voice cloning engine: XTTS-v2 running locally in a worker process.

* Voices are stored on disk: ``<voices_dir>/<telegram user id>.pt`` (speaker latents).
* The model is downloaded from Hugging Face on first start into ``model_dir``.
* All jobs go through one worker process, one at a time (CPU-bound anyway).
* When idle for ``idle_unload_seconds`` the worker is stopped to free ~2.5 GB of RAM;
  the next request starts it again (takes ~20-60 s to load the model).
"""

from __future__ import annotations

import asyncio
import logging
import multiprocessing
import re
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from . import xtts_worker

log = logging.getLogger(__name__)

MODEL_REPO = "tts-hub/XTTS-v2"
MODEL_FILES = ["config.json", "vocab.json", "model.pth", "speakers_xtts.pth", "mel_stats.pth"]
SUPPORTED_LANGUAGES = {
    "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn", "hu", "ko", "ja", "hi",
}

ProgressCallback = Callable[[int, int], Awaitable[None]]


class EngineError(Exception):
    """Error with a message that can be shown to the user as-is."""


# Max characters XTTS-v2 handles well in one generation (from its tokenizer's char_limits).
CHAR_LIMITS = {
    "en": 250, "de": 253, "fr": 273, "es": 239, "it": 213, "pt": 203, "pl": 224, "zh-cn": 82,
    "ar": 166, "cs": 186, "ru": 182, "nl": 251, "tr": 226, "ja": 71, "hu": 224, "ko": 95, "hi": 150,
}
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\s*\n+\s*")
_CLAUSE_END = re.compile(r"(?<=[,;:])\s+|\s+(?=[—–-]\s)")


def _pack(pieces: list[str], limit: int, joiner: str = " ") -> list[str]:
    """Greedily join pieces into chunks no longer than ``limit``."""
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}{joiner}{piece}" if current else piece
        if len(candidate) <= limit:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks


def _split_long(sentence: str, limit: int) -> list[str]:
    if len(sentence) <= limit:
        return [sentence]
    parts: list[str] = []
    for clause in _CLAUSE_END.split(sentence):
        if len(clause) <= limit:
            parts.append(clause)
            continue
        words: list[str] = []
        for word in clause.split():
            words += [word[i : i + limit] for i in range(0, len(word), limit)]  # absurdly long "words"
        parts += _pack(words, limit)
    return _pack(parts, limit)


def split_text(text: str, language: str) -> list[str]:
    """Split text into chunks XTTS can speak in one go, preferring sentence boundaries."""
    limit = CHAR_LIMITS.get(language, 180)
    sentences = [s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()]
    pieces: list[str] = []
    for sentence in sentences:
        pieces += _split_long(" ".join(sentence.split()), limit)
    return _pack(pieces, limit)


def detect_language(text: str, default: str = "ru") -> str:
    cyrillic = len(re.findall(r"[а-яёА-ЯЁ]", text))
    latin = len(re.findall(r"[a-zA-Z]", text))
    if cyrillic == 0 and latin > 0:
        return "en"
    return default


class XttsEngine:
    def __init__(
        self,
        *,
        voices_dir: Path,
        model_dir: Path,
        language: str = "auto",
        threads: int = 0,
        idle_unload_seconds: int = 600,
        speed: float = 1.0,
        temperature: float = 0.75,
    ):
        self.voices_dir = voices_dir
        self.model_dir = model_dir
        self.language = language
        self.threads = threads
        self.idle_unload_seconds = idle_unload_seconds
        self.speed = speed
        self.temperature = temperature

        self._executor: ProcessPoolExecutor | None = None
        self._lock = asyncio.Lock()
        self._waiting = 0
        self._last_used = time.monotonic()
        self._prepare_task: asyncio.Task[None] | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self.voices_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        """Start downloading the model (if needed) and the idle watchdog."""
        if self._prepare_task is None:
            self._prepare_task = asyncio.create_task(self._prepare())
        if self._idle_task is None and self.idle_unload_seconds > 0:
            self._idle_task = asyncio.create_task(self._idle_watchdog())

    async def close(self) -> None:
        for task in (self._idle_task, self._prepare_task):
            if task:
                task.cancel()
        self._shutdown_worker()

    def model_ready(self) -> bool:
        return all((self.model_dir / f).is_file() for f in MODEL_FILES)

    async def _prepare(self) -> None:
        if self.model_ready():
            return
        log.info("Downloading XTTS-v2 model (~1.9 GB) into %s …", self.model_dir)
        await asyncio.to_thread(self._download_model)
        log.info("Model downloaded")

    def _download_model(self) -> None:
        from huggingface_hub import hf_hub_download

        self.model_dir.mkdir(parents=True, exist_ok=True)
        for name in MODEL_FILES:
            if not (self.model_dir / name).is_file():
                hf_hub_download(MODEL_REPO, name, local_dir=str(self.model_dir))

    async def wait_ready(self) -> None:
        self.start()
        assert self._prepare_task is not None
        try:
            await asyncio.shield(self._prepare_task)
        except Exception as exc:
            log.exception("Model download failed")
            self._prepare_task = None  # allow a retry on the next request
            raise EngineError("Не удалось скачать нейросеть для клонирования. Попробуйте позже.") from exc

    @property
    def loaded(self) -> bool:
        return self._executor is not None

    @property
    def queue_length(self) -> int:
        """Jobs running or waiting right now."""
        return self._waiting

    def _get_executor(self) -> ProcessPoolExecutor:
        if self._executor is None:
            log.info("Starting TTS worker")
            self._executor = ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=xtts_worker.init,
                initargs=(str(self.model_dir), self.threads),
            )
        return self._executor

    def _shutdown_worker(self) -> None:
        if self._executor is not None:
            log.info("Stopping TTS worker")
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    async def _idle_watchdog(self) -> None:
        while True:
            await asyncio.sleep(30)
            idle = time.monotonic() - self._last_used
            if self._executor is not None and not self._lock.locked() and idle > self.idle_unload_seconds:
                log.info("Idle for %.0f s — unloading the model to free memory", idle)
                self._shutdown_worker()

    async def _call(self, fn: Callable[..., Any], *args: Any) -> Any:
        loop = asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(self._get_executor(), fn, *args)
        except BrokenProcessPool as exc:
            log.error("TTS worker crashed (out of memory?)")
            self._executor = None
            raise EngineError(
                "Нейросеть аварийно завершилась (скорее всего, серверу не хватило памяти — нужно 6+ ГБ RAM)."
            ) from exc
        finally:
            self._last_used = time.monotonic()

    @asynccontextmanager
    async def _job(self) -> AsyncIterator[None]:
        self._waiting += 1
        try:
            await self.wait_ready()
            async with self._lock:
                self._last_used = time.monotonic()
                yield
        finally:
            self._waiting -= 1
            self._last_used = time.monotonic()

    # ------------------------------------------------------------------ voices

    def _voice_path(self, user_id: int) -> Path:
        return self.voices_dir / f"{user_id}.pt"

    def has_voice(self, user_id: int) -> bool:
        return self._voice_path(user_id).is_file()

    def delete_voice(self, user_id: int) -> bool:
        path = self._voice_path(user_id)
        if path.is_file():
            path.unlink()
            return True
        return False

    async def clone(self, user_id: int, sample_wav: Path) -> None:
        async with self._job():
            await self._call(xtts_worker.make_voice, str(sample_wav), str(self._voice_path(user_id)))

    def language_for(self, text: str) -> str:
        if self.language in SUPPORTED_LANGUAGES:
            return self.language
        return detect_language(text)

    async def synthesize(
        self,
        user_id: int,
        text: str,
        workdir: Path,
        on_progress: ProgressCallback | None = None,
    ) -> list[Path]:
        """Speak ``text`` with the user's voice. Returns WAV chunk files in order."""
        voice = self._voice_path(user_id)
        if not voice.is_file():
            raise EngineError("Голос не найден — пришлите видео или аудио ещё раз.")
        language = self.language_for(text)
        async with self._job():
            chunks = split_text(text, language)
            files: list[Path] = []
            for i, chunk in enumerate(chunks, 1):
                if on_progress:
                    await on_progress(i - 1, len(chunks))
                out = workdir / f"chunk{i:04d}.wav"
                await self._call(
                    xtts_worker.synthesize, str(voice), chunk, language, str(out), self.speed, self.temperature
                )
                files.append(out)
            if on_progress:
                await on_progress(len(chunks), len(chunks))
            return files
