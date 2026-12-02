"""A text of any length is hours of work for the worker process: it must survive a crash and
never grow into the container's memory limit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from bot import tts_worker
from bot.engine import VoiceEngine, WorkerCrashed, memory_limit_mb

BATCH = ("voice.pt", ["Текст."], ["out.wav"], 1.0, [""], None)


def make_engine(tmp_path: Path, memory_limit: int = 0) -> VoiceEngine:
    engine = VoiceEngine(voices_dir=tmp_path / "v", models_dir=tmp_path / "m")
    engine.worker_memory_limit_mb = memory_limit
    return engine


async def test_batch_is_said_again_after_the_worker_crashed(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    calls: list[str] = []

    async def call(fn: Any, *args: Any) -> Any:
        calls.append(fn.__name__)
        if len(calls) == 1:
            raise WorkerCrashed("Нейросеть аварийно завершилась.")

    engine._call = call  # type: ignore[method-assign]
    await engine._batch(*BATCH)
    assert calls == ["synthesize_batch", "synthesize_batch"]


async def test_second_crash_in_a_row_is_reported(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)

    async def call(fn: Any, *args: Any) -> Any:
        raise WorkerCrashed("Нейросеть аварийно завершилась.")

    engine._call = call  # type: ignore[method-assign]
    with pytest.raises(WorkerCrashed):
        await engine._batch(*BATCH)


async def test_worker_is_restarted_before_memory_runs_out(tmp_path: Path) -> None:
    engine = make_engine(tmp_path, memory_limit=6800)
    memory = iter([6100, 6900])
    restarts: list[int] = []

    async def call(fn: Any, *args: Any) -> Any:
        return next(memory) if fn is tts_worker.memory_mb else None

    async def restart() -> None:
        restarts.append(1)

    engine._call, engine._restart_worker = call, restart  # type: ignore[method-assign]
    await engine._batch(*BATCH)
    assert restarts == []                 # 6100 MB: plenty of room
    await engine._batch(*BATCH)
    assert restarts == [1]                # 6900 MB: restarted before the container's limit


async def test_memory_is_not_asked_for_when_there_is_no_limit(tmp_path: Path) -> None:
    engine = make_engine(tmp_path, memory_limit=0)
    calls: list[str] = []

    async def call(fn: Any, *args: Any) -> Any:
        calls.append(fn.__name__)

    engine._call = call  # type: ignore[method-assign]
    await engine._batch(*BATCH)
    assert calls == ["synthesize_batch"]


def test_memory_limit_is_a_sane_number() -> None:
    assert 0 <= memory_limit_mb() < 2**30
    assert tts_worker.memory_mb() > 0     # this process can read its own memory use
