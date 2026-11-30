"""Voice cloning engine: Qwen3-TTS running locally in a worker process.

* Voices are stored on disk: ``<voices_dir>/<telegram user id>.qwen.pt`` (cloning prompt).
* The models are downloaded from Hugging Face on first start into ``models_dir``.
* All jobs go through one worker process, one at a time (CPU-bound anyway); long texts are
  split into sentence-sized chunks that are generated several at a time (batching is what
  makes CPU inference fast enough).
* When idle for ``idle_unload_seconds`` the worker is stopped to free ~5 GB of RAM;
  the next request starts it again (takes ~20-60 s to load the model).
"""

from __future__ import annotations

import asyncio
import logging
import math
import multiprocessing
import os
import re
import shutil
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from . import qwen_worker

log = logging.getLogger(__name__)

TTS_REPO = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"      # voice cloning model (Apache-2.0)
WHISPER_REPO = "Systran/faster-whisper-small"   # transcribes the reference recording (MIT)
READY_MARKER = ".download-complete"
SUPPORTED_LANGUAGES = set(qwen_worker.LANGUAGES)

ProgressCallback = Callable[[int, int], Awaitable[None]]


class EngineError(Exception):
    """Error with a message that can be shown to the user as-is."""


def effective_cpus() -> int:
    """CPUs this process may really use: honours the container's CPU quota (cgroup), which
    ``os.cpu_count()`` ignores — on a 48-core host with an 8-CPU quota, 48 threads would
    spend most of their time throttled."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            cpus = min(cpus, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, cpus)


# Characters per generated chunk: long enough for natural intonation, short enough to stay
# stable and to batch well.
CHAR_LIMITS = {"zh": 80, "zh-cn": 80, "ja": 80, "ko": 100}
DEFAULT_CHAR_LIMIT = 200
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
    """Split text into chunks the model can speak in one go, preferring sentence boundaries."""
    limit = CHAR_LIMITS.get(language, DEFAULT_CHAR_LIMIT)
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


class VoiceEngine:
    def __init__(
        self,
        *,
        voices_dir: Path,
        models_dir: Path,
        language: str = "auto",
        threads: int = 0,
        batch_size: int = 4,
        idle_unload_seconds: int = 600,
        temperature: float = 0.9,
    ):
        self.voices_dir = voices_dir
        self.models_dir = models_dir
        self.tts_dir = models_dir / "qwen3-tts-0.6b"
        self.whisper_dir = models_dir / "whisper-small"
        self.language = language
        self.threads = threads or effective_cpus()
        self.batch_size = max(1, batch_size)
        self.idle_unload_seconds = idle_unload_seconds
        self.temperature = temperature

        # Measured generation speed (seconds per character), refined after every request and
        # used only for the "about N minutes" estimate. One chunk alone is slower per character
        # than several chunks generated together.
        self._sec_per_char = {False: 0.12, True: 0.06}   # key: was the text batched?

        self._executor: ProcessPoolExecutor | None = None
        self._lock = asyncio.Lock()
        self._waiting = 0
        self._last_used = time.monotonic()
        self._prepare_task: asyncio.Task[None] | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self.voices_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        """Start downloading the models (if needed) and the idle watchdog."""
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
        return all((d / READY_MARKER).is_file() for d in (self.tts_dir, self.whisper_dir))

    async def _prepare(self) -> None:
        if self.model_ready():
            return
        log.info("Downloading models (~3 GB) into %s …", self.models_dir)
        await asyncio.to_thread(self._download_models)
        log.info("Models downloaded")

    def _download_models(self) -> None:
        from huggingface_hub import snapshot_download

        # Free the volume from the previous engine's model before downloading the new ones.
        shutil.rmtree(self.models_dir / "xtts_v2", ignore_errors=True)
        for repo, target in ((WHISPER_REPO, self.whisper_dir), (TTS_REPO, self.tts_dir)):
            if (target / READY_MARKER).is_file():
                continue
            target.mkdir(parents=True, exist_ok=True)
            snapshot_download(repo, local_dir=str(target))
            (target / READY_MARKER).write_text(repo)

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
            log.info("Starting TTS worker (%d threads)", self.threads)
            self._executor = ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=qwen_worker.init,
                initargs=(str(self.tts_dir), str(self.whisper_dir), self.threads),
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
                "Нейросеть аварийно завершилась (скорее всего, серверу не хватило памяти — нужно 7+ ГБ RAM)."
            ) from exc
        except qwen_worker.VoiceError as exc:
            raise EngineError(str(exc)) from exc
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
        return self.voices_dir / f"{user_id}.qwen.pt"

    def has_voice(self, user_id: int) -> bool:
        return self._voice_path(user_id).is_file()

    def delete_voice(self, user_id: int) -> bool:
        path = self._voice_path(user_id)
        if path.is_file():
            path.unlink()
            return True
        return False

    async def clone(self, user_id: int, sample_wav: Path) -> dict:
        """Clone the voice in ``sample_wav`` (mono 24 kHz WAV). Returns info about the reference."""
        async with self._job():
            return await self._call(qwen_worker.make_voice, str(sample_wav), str(self._voice_path(user_id)))

    async def benchmark(self, batch_sizes: list[int]) -> None:
        """Diagnostic (BENCHMARK_ON_START): log generation speed for the given batch sizes."""
        try:
            async with self._job():
                for size in batch_sizes:
                    await self._call(qwen_worker.benchmark, size)
        except Exception:
            log.exception("Benchmark failed")

    def estimate_seconds(self, text: str) -> float:
        """Rough time to voice ``text`` (excluding queue and model loading)."""
        batched = len(split_text(text, self.language_for(text))) > 1
        return 3.0 + len(text) * self._sec_per_char[batched]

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
            files = [workdir / f"chunk{i:04d}.wav" for i in range(1, len(chunks) + 1)]
            was_loaded, started = self.loaded, time.monotonic()
            for start in range(0, len(chunks), self.batch_size):
                if on_progress:
                    await on_progress(start, len(chunks))
                stop = start + self.batch_size
                await self._call(
                    qwen_worker.synthesize_batch,
                    str(voice),
                    chunks[start:stop],
                    language,
                    [str(f) for f in files[start:stop]],
                    self.temperature,
                )
            if on_progress:
                await on_progress(len(chunks), len(chunks))
            if was_loaded and len(text) >= 20:      # don't learn from runs that include model loading
                measured = (time.monotonic() - started) / len(text)
                key = len(chunks) > 1
                self._sec_per_char[key] = 0.5 * self._sec_per_char[key] + 0.5 * measured
            return files
