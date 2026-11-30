"""The real XTTS-v2 model, end to end through the Telegram handlers.

Slow (loads a ~1.9 GB model, runs on CPU). Skipped unless the model files are present:
set XTTS_MODEL_DIR or put them in .models/xtts_v2 (see README).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from aiogram.methods import SendAudio

from bot.__main__ import build_engine
from bot.audio import probe_duration
from bot.config import Settings
from bot.engine import MODEL_FILES, detect_language

from .test_flow import USER_ID, Harness

MODEL_DIR = Path(os.getenv("XTTS_MODEL_DIR", Path(__file__).parent.parent / ".models" / "xtts_v2"))
pytestmark = pytest.mark.skipif(
    not all((MODEL_DIR / f).is_file() for f in MODEL_FILES), reason=f"XTTS model not found in {MODEL_DIR}"
)


def test_detect_language() -> None:
    assert detect_language("Привет, как дела?") == "ru"
    assert detect_language("Hello there") == "en"
    assert detect_language("Привет, John!") == "ru"
    assert detect_language("12345") == "ru"


async def test_clone_and_speak_with_real_model(tmp_path: Path, video_with_audio: Path) -> None:
    settings = Settings(telegram_token="42:TEST", data_dir=tmp_path / "data", idle_unload_minutes=0)
    engine = build_engine(settings)
    engine.model_dir = MODEL_DIR  # use the already-downloaded model
    h = Harness(settings, engine)
    try:
        await h.send_video(video_with_audio)
        await h.press("consent:yes")
        assert "Голос клонирован" in h.tg.last_text(), h.tg.texts()
        assert (settings.voices_dir / f"{USER_ID}.pt").is_file()

        await h.send_text("Привет! Это проверка. Голос должен звучать.")
        [audio] = h.tg.of(SendAudio)
        out = tmp_path / "result.mp3"
        out.write_bytes(audio.audio.data)
        assert 1.5 < await probe_duration(out) < 15
    finally:
        await engine.close()
