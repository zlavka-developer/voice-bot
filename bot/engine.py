"""Voice cloning engine: ESpeech-TTS (F5-TTS, Russian, stress-aware) in a worker process.

* Voices are stored on disk: ``<voices_dir>/<telegram user id>.f5.pt`` (reference clip + text).
  Instead of a voice of their own a user may pick one of the ready-made voices (``presets``);
  the choice is kept in ``<voices_dir>/selected.json``.
* The models are downloaded from Hugging Face on first start into ``models_dir``.
* All jobs go through one worker process, one at a time (CPU-bound anyway); a text is split
  into sentence-sized units that are generated one after another.
* When idle for ``idle_unload_seconds`` the worker is stopped to free its ~4 GB of RAM, and
  the files it has read (models, libraries) are dropped from the kernel's cache: that copy is
  another ~3 GB, which the container is billed for until the kernel needs the room — on
  Railway 8-14 hours (see ``filecache``). The next request starts the worker again (takes
  ~25 s to load the models from disk).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from . import filecache, presets, tts_worker
from .normalize import normalize
from .pauses import PauseSettings, split_units

log = logging.getLogger(__name__)

# (repository, files or None for everything, folder under models_dir)
TTS_REPO = ("ESpeech/ESpeech-TTS-1_RL-V2", [tts_worker.CHECKPOINT_NAME, "vocab.txt"], "espeech-rlv2")  # Apache-2.0
VOCODER_REPO = ("charactr/vocos-mel-24khz", ["config.yaml", "pytorch_model.bin"], "vocos-mel-24khz")       # MIT
WHISPER_REPO = ("Systran/faster-whisper-small", None, "whisper-small")                                      # MIT
ALIGNER_REPO = (
    "bond005/wav2vec2-large-ru-golos",                                                                      # Apache-2.0
    ["config.json", "preprocessor_config.json", "pytorch_model.bin", "vocab.json"],
    "wav2vec2-ru",
)
SEPARATOR_REPO = ("adefossez/HTDemucs-ft", ["04573f0d.safetensors"], "htdemucs-ft")                     # MIT
MODEL_REPOS = (WHISPER_REPO, VOCODER_REPO, ALIGNER_REPO, SEPARATOR_REPO, TTS_REPO)
OBSOLETE_MODEL_DIRS = ("xtts_v2", "qwen3-tts-0.6b", "htdemucs")   # models no longer used
READY_MARKER = ".download-complete"
WORKER_MEMORY_SHARE = 0.9      # of the container's memory the worker may hold before it is restarted
IDLE_CHECK_SECONDS = 30        # how often the idle watchdog looks
WORKER_STOP_SECONDS = 120      # how long an idle worker is given to exit
WORKER_ANSWER_SECONDS = 30     # ...and to say which files it has read

ProgressCallback = Callable[[int, int], Awaitable[None]]


class EngineError(Exception):
    """Error with a message that can be shown to the user as-is."""


class WorkerCrashed(EngineError):
    """The process with the models died (in practice: the server ran out of memory)."""


def memory_limit_mb() -> int:
    """Memory the container may use, or 0 when there is no limit."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            value = Path(path).read_text().strip()
        except OSError:
            continue
        if value.isdigit() and int(value) < 2**50:
            return int(value) // 2**20
    return 0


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


# Characters of speech per generated unit: the model was trained on clips up to ~30 s including
# the reference, so a unit must stay well under 20 s of speech.
UNIT_CHAR_LIMIT = 200


def spoken_length(text: str) -> int:
    """Length of the text as it will be said: numbers, units and symbols spelled out."""
    return len(normalize(text))


def split_text(text: str) -> list[str]:
    """Texts of the units ``text`` is generated in (see ``pauses.split_units``)."""
    return [u.text for u in split_units(text, UNIT_CHAR_LIMIT, measure=spoken_length)]


class VoiceEngine:
    def __init__(
        self,
        *,
        voices_dir: Path,
        models_dir: Path,
        threads: int = 0,
        batch_size: int = 2,
        idle_unload_seconds: int = 600,
        steps: int = 8,
        precision: str = "auto",
        speed: float = 1.0,
        pauses: PauseSettings | None = PauseSettings(),
    ):
        self.voices_dir = voices_dir
        self.models_dir = models_dir
        self.threads = threads or effective_cpus()
        self.batch_size = max(1, batch_size)       # units per worker call = how often progress is reported
        self.idle_unload_seconds = idle_unload_seconds
        self.idle_check_seconds = IDLE_CHECK_SECONDS
        self.steps = steps
        self.precision = precision
        self.speed = speed
        self.pauses = pauses        # None = leave pacing entirely to the model
        # Over hours of work the worker's memory creeps up. Before it reaches the container's
        # limit (where the whole bot would be killed) the worker is restarted between two
        # batches; the models load again in seconds.
        self.worker_memory_limit_mb = int(memory_limit_mb() * WORKER_MEMORY_SHARE)

        # Measured generation speed (seconds per character), refined after every request and
        # used only for the "about N minutes" estimate.
        self._sec_per_char = 0.12

        self._executor: ProcessPoolExecutor | None = None
        self._lock = asyncio.Lock()
        self._waiting = 0
        self._last_used = time.monotonic()
        self._prepare_task: asyncio.Task[None] | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self._selected: dict[int, str] = self._read_selection()   # user id -> ready-made voice id

    def _dir(self, repo: tuple) -> Path:
        return self.models_dir / repo[2]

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
        return all((self._dir(repo) / READY_MARKER).is_file() for repo in MODEL_REPOS)

    async def _prepare(self) -> None:
        if not self.model_ready():
            log.info("Downloading models (~5 GB) into %s …", self.models_dir)
            await asyncio.to_thread(self._download_models)
            log.info("Models downloaded")
        # The code read at start-up (and the models, if they were just downloaded) stays in the
        # kernel's cache, and the container is billed for it.
        await self.drop_file_cache(filecache.files_in_use())

    def _download_models(self) -> None:
        from huggingface_hub import snapshot_download

        # Free the volume from the previous engines' models before downloading the new ones.
        for name in OBSOLETE_MODEL_DIRS:
            shutil.rmtree(self.models_dir / name, ignore_errors=True)
        for old_voice in self.voices_dir.glob("*.pt"):       # voices made for the previous engines
            if not old_voice.name.endswith(".f5.pt"):
                old_voice.unlink(missing_ok=True)
        for repo in MODEL_REPOS:
            repo_id, files, _ = repo
            target = self._dir(repo)
            if (target / READY_MARKER).is_file():
                continue
            target.mkdir(parents=True, exist_ok=True)
            if repo is TTS_REPO:
                self._download_voice_model(target)
            else:
                snapshot_download(repo_id, local_dir=str(target), allow_patterns=files)
                shutil.rmtree(target / ".cache", ignore_errors=True)
            (target / READY_MARKER).write_text(repo_id)

    @staticmethod
    def _download_voice_model(target: Path) -> None:
        """The published checkpoint is 2.7 GB, of which inference needs half. It is downloaded
        to temporary storage and only the needed 1.3 GB are written to the models folder, so
        that everything fits on a small persistent volume."""
        from huggingface_hub import snapshot_download

        repo_id, files, _ = TTS_REPO
        with tempfile.TemporaryDirectory(prefix="voicebot-model-") as tmp:
            snapshot_download(repo_id, local_dir=tmp, allow_patterns=files)
            shutil.copyfile(Path(tmp) / "vocab.txt", target / "vocab.txt")
            subprocess.run(
                [sys.executable, "-m", "bot.convert", str(Path(tmp) / tts_worker.CHECKPOINT_NAME),
                 str(target / tts_worker.WEIGHTS_NAME)],
                check=True,
            )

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
                initializer=tts_worker.init,
                initargs=(
                    str(self._dir(TTS_REPO)), str(self._dir(VOCODER_REPO)), str(self._dir(WHISPER_REPO)),
                    str(self._dir(ALIGNER_REPO)), str(self.models_dir / "ruaccent"),
                    self.threads, self.steps, self.precision, str(self._dir(SEPARATOR_REPO)),
                ),
            )
        return self._executor

    def _shutdown_worker(self) -> None:
        if self._executor is not None:
            log.info("Stopping TTS worker")
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    async def _unload(self) -> None:
        """Stop the idle worker, wait until it is gone, then drop the files it read from the
        kernel's cache: the models and libraries, ~3 GB, would otherwise stay in the bill for
        hours. The code this process has imported since start-up goes with them. A request that
        comes meanwhile waits for the worker to exit, then starts a new one."""
        async with self._lock:
            executor, self._executor = self._executor, None
            if executor is None:
                return
            used = await self._files_in_use(executor)
            log.info("Stopping TTS worker")
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(executor.shutdown, True, cancel_futures=True), WORKER_STOP_SECONDS
                )
            except asyncio.TimeoutError:
                log.warning("TTS worker did not exit in %d s", WORKER_STOP_SECONDS)
        await self.drop_file_cache([*used, *filecache.files_in_use()])

    @staticmethod
    async def _files_in_use(executor: ProcessPoolExecutor) -> list[str]:
        """The files the worker has read: its libraries and the code of the modules it imported."""
        loop = asyncio.get_running_loop()
        try:
            return await asyncio.wait_for(
                loop.run_in_executor(executor, filecache.files_in_use), WORKER_ANSWER_SECONDS
            )
        except Exception:  # noqa: BLE001 — the models are dropped all the same
            log.warning("Could not ask the TTS worker which files it has read")
            return []

    async def drop_file_cache(self, files: Iterable[str] = ()) -> None:
        """Drop from the kernel's cache the models, ffmpeg and ``files`` (see ``filecache``).
        Never fails: the bot works the same without it, it only costs more."""
        files = list(files)

        def drop() -> int:
            return filecache.drop([self.models_dir, *files, *filecache.ffmpeg_files()])

        try:
            before = filecache.container_memory_mb()
            dropped = await asyncio.to_thread(drop)
            after = filecache.container_memory_mb()
        except Exception:  # noqa: BLE001
            log.exception("Could not drop the file cache")
            return
        memory = f": container memory {before} MB -> {after} MB" if before >= 0 and after >= 0 else ""
        log.info("Dropped %d MB of models and libraries from the file cache%s", dropped // 2**20, memory)

    async def _restart_worker(self) -> None:
        """Stop the worker and wait until it is gone: two copies of the models do not fit in
        memory. The next call starts a new one."""
        executor, self._executor = self._executor, None
        if executor is not None:
            await asyncio.to_thread(executor.shutdown, True)

    async def _batch(self, *args: Any) -> None:
        """One batch of units. A long text is hours of work, so a worker that died is started
        again once, and one that has grown close to the memory limit is restarted in time."""
        try:
            await self._call(tts_worker.synthesize_batch, *args)
        except WorkerCrashed:
            log.warning("Saying the batch again with a new worker")
            await self._call(tts_worker.synthesize_batch, *args)
        if self.worker_memory_limit_mb > 0:
            used = await self._call(tts_worker.memory_mb)
            if used > self.worker_memory_limit_mb:
                log.info("Worker holds %d MB (limit %d MB) — restarting it", used, self.worker_memory_limit_mb)
                await self._restart_worker()

    async def _idle_watchdog(self) -> None:
        while True:
            await asyncio.sleep(self.idle_check_seconds)
            idle = time.monotonic() - self._last_used
            if self._executor is not None and not self._lock.locked() and idle > self.idle_unload_seconds:
                log.info("Idle for %.0f s — unloading the model to free memory", idle)
                try:
                    await self._unload()
                except Exception:  # noqa: BLE001 — keep watching; the next round tries again
                    log.exception("Could not unload the model")

    async def _call(self, fn: Callable[..., Any], *args: Any) -> Any:
        loop = asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(self._get_executor(), fn, *args)
        except BrokenProcessPool as exc:
            log.error("TTS worker crashed (out of memory?)")
            self._executor = None
            raise WorkerCrashed(
                "Нейросеть аварийно завершилась (скорее всего, серверу не хватило памяти — нужно 7+ ГБ RAM)."
            ) from exc
        except tts_worker.VoiceError as exc:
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

    def _own_path(self, user_id: int) -> Path:
        return self.voices_dir / f"{user_id}.f5.pt"

    def _selection_file(self) -> Path:
        return self.voices_dir / "selected.json"

    def _read_selection(self) -> dict[int, str]:
        try:
            raw = json.loads(self._selection_file().read_text(encoding="utf-8"))
            return {int(uid): str(voice) for uid, voice in raw.items()}
        except (OSError, ValueError, AttributeError):
            return {}

    def _save_selection(self) -> None:
        tmp = self._selection_file().with_suffix(".tmp")
        tmp.write_text(json.dumps({str(uid): voice for uid, voice in self._selected.items()}), encoding="utf-8")
        os.replace(tmp, self._selection_file())

    def has_own_voice(self, user_id: int) -> bool:
        """Has the user cloned a voice of their own?"""
        return self._own_path(user_id).is_file()

    def selected_preset(self, user_id: int) -> presets.Preset | None:
        """The ready-made voice the user speaks with, or None (their own voice, or no voice yet)."""
        return presets.get(self._selected.get(user_id, ""))

    def select_preset(self, user_id: int, preset_id: str) -> presets.Preset:
        preset = presets.get(preset_id)
        if preset is None:
            raise EngineError("Такого голоса нет. Откройте список голосов ещё раз.")
        self._selected[user_id] = preset.id
        self._save_selection()
        return preset

    def select_own(self, user_id: int) -> bool:
        """Go back from a ready-made voice to the user's own. False if they have none."""
        if not self.has_own_voice(user_id):
            return False
        if self._selected.pop(user_id, None) is not None:
            self._save_selection()
        return True

    def _voice_path(self, user_id: int) -> Path | None:
        """The file the worker speaks from: a ready-made voice if one is chosen, else the clone."""
        preset = self.selected_preset(user_id)
        if preset is not None:
            return preset.wav
        own = self._own_path(user_id)
        return own if own.is_file() else None

    def has_voice(self, user_id: int) -> bool:
        return self._voice_path(user_id) is not None

    def delete_voice(self, user_id: int) -> bool:
        """Forget the user's own voice and their choice of a ready-made one."""
        existed = self._selected.pop(user_id, None) is not None
        if existed:
            self._save_selection()
        path = self._own_path(user_id)
        if path.is_file():
            path.unlink()
            existed = True
        return existed

    async def clone(self, user_id: int, sample_wav: Path) -> dict:
        """Clone the voice in ``sample_wav`` (mono 24 kHz WAV). Returns info about the reference.
        The new voice becomes the one in use."""
        async with self._job():
            info = await self._call(tts_worker.make_voice, str(sample_wav), str(self._own_path(user_id)))
        if self._selected.pop(user_id, None) is not None:
            self._save_selection()
        return info

    async def benchmark(self) -> None:
        """Diagnostic (BENCHMARK_ON_START): log the generation speed on this server."""
        try:
            async with self._job():
                await self._call(tts_worker.benchmark)
        except Exception:
            log.exception("Benchmark failed")

    def estimate_seconds(self, text: str) -> float:
        """Rough time to voice ``text`` (excluding queue and model loading)."""
        return 3.0 + len(text) * self._sec_per_char

    async def synthesize(
        self,
        user_id: int,
        text: str,
        workdir: Path,
        on_progress: ProgressCallback | None = None,
    ) -> list[Path]:
        """Speak ``text`` with the user's voice. Returns WAV unit files in order."""
        voice = self._voice_path(user_id)
        if voice is None:
            raise EngineError("Голос не найден — пришлите видео или аудио ещё раз либо выберите готовый голос: /voices")
        async with self._job():
            units = split_units(text, UNIT_CHAR_LIMIT, measure=spoken_length)
            texts = [u.text for u in units]
            kinds = [u.pause_kind for u in units]
            pauses = vars(self.pauses) if self.pauses else None
            files = [workdir / f"chunk{i:04d}.wav" for i in range(1, len(units) + 1)]
            was_loaded, started = self.loaded, time.monotonic()
            for start in range(0, len(units), self.batch_size):
                if on_progress:
                    await on_progress(start, len(units))
                stop = start + self.batch_size
                await self._batch(
                    str(voice),
                    texts[start:stop],
                    [str(f) for f in files[start:stop]],
                    self.speed,
                    kinds[start:stop],
                    pauses,
                )
            if on_progress:
                await on_progress(len(units), len(units))
            if was_loaded and len(text) >= 20:      # don't learn from runs that include model loading
                measured = (time.monotonic() - started) / len(text)
                self._sec_per_char = 0.5 * self._sec_per_char + 0.5 * measured
            return files
