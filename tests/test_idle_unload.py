"""After a voiceover the bot gives its memory back: once nobody has used it for a while, the
worker process with the models is stopped, and the files it read are dropped from the
kernel's file cache, which the container is billed for too (on Railway ~3.3 GB that otherwise
stayed for 8-14 hours)."""

from __future__ import annotations

import asyncio
import logging
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

import pytest

from bot import filecache
from bot.engine import MODEL_REPOS, READY_MARKER, VoiceEngine

from .test_filecache import resident_fraction, write_file

pytestmark = pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="Linux only")


def load_models(models_dir: str) -> None:
    """Stands for ``tts_worker.init`` in the worker process: reads the model files."""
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


def make_engine(tmp_path: Path, idle_seconds: int) -> tuple[VoiceEngine, Path]:
    models = tmp_path / "models"
    for repo in MODEL_REPOS:
        (models / repo[2]).mkdir(parents=True)
        (models / repo[2] / READY_MARKER).write_text(repo[0])
    weights = write_file(models / MODEL_REPOS[-1][2] / "weights.bin", 16)
    engine = VoiceEngine(voices_dir=tmp_path / "voices", models_dir=models, idle_unload_seconds=idle_seconds)
    engine.idle_check_seconds = 0.1

    def get_executor() -> ProcessPoolExecutor:        # a real worker process, with stand-in models
        if engine._executor is None:
            engine._executor = ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                initializer=load_models, initargs=(str(models),),
            )
        return engine._executor

    engine._get_executor = get_executor  # type: ignore[method-assign]
    return engine, weights


async def test_idle_worker_is_stopped_and_its_files_leave_the_cache(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="bot.engine")
    engine, weights = make_engine(tmp_path, idle_seconds=1)
    await engine.wait_ready()                         # start-up: the watchdog runs, the cache is dropped
    assert resident_fraction(weights) < 0.05
    try:
        pid = await engine._call(worker_pid)          # a job: the worker starts and loads the models
        assert engine.loaded and alive(pid)
        assert resident_fraction(weights) > 0.9       # what the worker read is in the cache
        await wait_for(lambda: not engine.loaded and caplog.text.count("from the file cache") == 2)
        assert not alive(pid)                         # the worker is gone...
        assert resident_fraction(weights) < 0.05      # ...and so is the cached copy of its files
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


async def test_a_failing_cache_drop_does_not_stop_the_bot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(_: object) -> int:
        raise RuntimeError("no luck")

    monkeypatch.setattr(filecache, "drop", broken)
    engine, _ = make_engine(tmp_path, idle_seconds=0)
    await engine.wait_ready()                         # start-up still completes
    assert "Could not drop the file cache" in caplog.text
    await engine.close()
