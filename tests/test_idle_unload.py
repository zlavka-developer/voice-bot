"""After a voiceover the bot gives its memory back: once nobody has used it for a while, the
worker process with the models is stopped, and the files it read are dropped from the
kernel's file cache, which the container is billed for too (on Railway ~3.3 GB that otherwise
stayed for 8-14 hours)."""

from __future__ import annotations

import asyncio
import importlib
import logging
import mmap
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

import pytest

from bot import filecache
from bot.engine import MODEL_REPOS, READY_MARKER, VoiceEngine

from .test_filecache import resident_fraction, write_file

pytestmark = pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="Linux only")


LIBRARY = "standin_library"
_mapped: list[mmap.mmap] = []


def load_models(models_dir: str, libs_dir: str) -> None:
    """Stands for ``tts_worker.init`` in the worker process: imports code and maps a library
    (as torch does, from outside the model folder), then reads the model files."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, libs_dir)
    importlib.import_module(LIBRARY)
    with open(Path(libs_dir) / "libstandin.so", "rb") as fh:
        library = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    sum(library[i] for i in range(0, len(library), mmap.PAGESIZE))
    _mapped.append(library)                           # stays mapped while the worker lives
    for file in Path(models_dir).rglob("*.bin"):
        file.read_bytes()


def worker_pid() -> int:
    return os.getpid()


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def wait_for(condition: Callable[[], bool], seconds: float = 30.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.05)


def make_libraries(libs: Path) -> list[Path]:
    """The worker's code: a module and a library, outside the model folder."""
    module = libs / f"{LIBRARY}.py"
    libs.mkdir(parents=True)
    with open(module, "w", encoding="utf-8") as fh:
        fh.writelines(f"# {'x' * 1020}\n" for _ in range(2048))   # 2 MB of code
        fh.write("LOADED = True\n")
        fh.flush()
        os.fsync(fh.fileno())
    files = [module, write_file(libs / "libstandin.so", 4)]
    filecache.drop(files)                             # on disk only, until the worker reads them
    return files


def make_engine(tmp_path: Path, idle_seconds: int) -> tuple[VoiceEngine, Path]:
    models = tmp_path / "models"
    for repo in MODEL_REPOS:
        (models / repo[2]).mkdir(parents=True)
        (models / repo[2] / READY_MARKER).write_text(repo[0])
    weights = write_file(models / MODEL_REPOS[-1][2] / "weights.bin", 16)
    libs = tmp_path / "site-packages"
    if not libs.exists():
        make_libraries(libs)
    engine = VoiceEngine(voices_dir=tmp_path / "voices", models_dir=models, idle_unload_seconds=idle_seconds)
    engine.idle_check_seconds = 0.1

    def get_executor() -> ProcessPoolExecutor:        # a real worker process, with stand-in models
        if engine._executor is None:
            engine._executor = ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                initializer=load_models, initargs=(str(models), str(libs)),
            )
        return engine._executor

    engine._get_executor = get_executor  # type: ignore[method-assign]
    return engine, weights


async def test_idle_worker_is_stopped_and_its_files_leave_the_cache(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="bot.engine")
    engine, weights = make_engine(tmp_path, idle_seconds=1)
    code = [tmp_path / "site-packages" / f"{LIBRARY}.py", tmp_path / "site-packages" / "libstandin.so"]
    await engine.wait_ready()                         # start-up: the watchdog runs, the cache is dropped
    assert resident_fraction(weights) < 0.05
    try:
        pid = await engine._call(worker_pid)          # a job: the worker starts and loads the models
        assert engine.loaded and alive(pid)
        for file in (weights, *code):                 # what the worker read is in the cache
            assert resident_fraction(file) > 0.9, file
        await wait_for(lambda: not engine.loaded and caplog.text.count("from the file cache") == 2)
        assert not alive(pid)                         # the worker is gone...
        for file in (weights, *code):                 # ...and so is the cached copy of its files
            assert resident_fraction(file) < 0.05, file
        assert "Stopping TTS worker" in caplog.text
        assert await engine._call(worker_pid) != pid  # the next job starts a new worker
    finally:
        await engine.close()


async def test_worker_and_cache_stay_when_unloading_is_off(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="bot.engine")
    engine, weights = make_engine(tmp_path, idle_seconds=0)
    await engine.wait_ready()
    try:
        pid = await engine._call(worker_pid)
        await asyncio.sleep(1.5)
        assert engine.loaded and alive(pid)
        assert resident_fraction(weights) > 0.9
        assert "Stopping TTS worker" not in caplog.text
    finally:
        await engine.close()


async def test_a_job_during_the_stop_waits_for_the_old_worker_to_exit(tmp_path: Path) -> None:
    engine, _ = make_engine(tmp_path, idle_seconds=3600)
    await engine.wait_ready()
    try:
        old = await engine._call(worker_pid)
        unloading = asyncio.create_task(engine._unload())
        await asyncio.sleep(0)                        # the stop has begun
        async with engine._job():                     # a new request
            assert not alive(old)                     # never two workers with the models at once
            new = await engine._call(worker_pid)
        assert new != old
        await unloading
    finally:
        await engine.close()


async def test_start_up_walks_no_folder_but_the_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Opening a file costs the kernel ~2 KB of the container's memory: walking the libraries'
    folders (tens of thousands of files) cost more than the cache it freed."""
    told: list[Path] = []

    def record(paths: list[str]) -> int:
        told.extend(Path(p) for p in paths)
        return 0

    engine, _ = make_engine(tmp_path, idle_seconds=0)
    monkeypatch.setattr(filecache, "drop", record)
    await engine.wait_ready()
    await engine.close()
    assert [p for p in told if p.is_dir()] == [engine.models_dir]
    assert Path(os.__file__) in told and Path(asyncio.__file__) in told       # the code it has read


async def test_a_failing_cache_drop_does_not_stop_the_bot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(_: object) -> int:
        raise RuntimeError("no luck")

    engine, _ = make_engine(tmp_path, idle_seconds=0)
    monkeypatch.setattr(filecache, "drop", broken)
    await engine.wait_ready()                         # start-up still completes
    assert "Could not drop the file cache" in caplog.text
    await engine.close()
