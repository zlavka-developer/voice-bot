"""The real Qwen3-TTS + Whisper models, end to end through the Telegram handlers.

Slow (loads ~3 GB of models, runs on CPU). Skipped unless the models are present:
set VOICE_BOT_MODELS_DIR or put them in .models/ (qwen3-tts-0.6b, whisper-small).
The reference "recording" is real speech when VOICE_BOT_TEST_SPEECH points to a WAV file;
otherwise the test only checks that a tone is rejected as "no speech".
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from aiogram.methods import SendAudio

from bot.__main__ import build_engine
from bot.audio import probe_duration
from bot.config import Settings
from bot.engine import detect_language

from .test_flow import USER_ID, Harness

MODELS_DIR = Path(os.getenv("VOICE_BOT_MODELS_DIR", Path(__file__).parent.parent / ".models"))
SPEECH = os.getenv("VOICE_BOT_TEST_SPEECH", "")
have_models = (MODELS_DIR / "qwen3-tts-0.6b" / "model.safetensors").is_file() and (
    MODELS_DIR / "whisper-small" / "model.bin"
).is_file()
needs_models = pytest.mark.skipif(not have_models, reason=f"models not found in {MODELS_DIR}")


TEXT = (
    "Привет! Это проверка клонированного голоса. Сначала идёт длинное предложение, в котором есть запятые, "
    "тире — и даже двоеточие: всё это должно быть слышно.\n\n"
    "А это уже второй абзац, и перед ним должна быть пауза подлиннее."
)


def test_detect_language() -> None:
    assert detect_language("Привет, как дела?") == "ru"
    assert detect_language("Hello there") == "en"
    assert detect_language("Привет, John!") == "ru"
    assert detect_language("12345") == "ru"


def make_harness(tmp_path: Path) -> tuple[Harness, Settings]:
    settings = Settings(telegram_token="42:TEST", data_dir=tmp_path / "data", idle_unload_minutes=0)
    engine = build_engine(settings)
    engine.tts_dir = MODELS_DIR / "qwen3-tts-0.6b"      # use the already-downloaded models
    engine.whisper_dir = MODELS_DIR / "whisper-small"
    engine.stress_dir = MODELS_DIR / "ruaccent"         # downloaded there on first use
    engine.model_ready = lambda: True                   # type: ignore[method-assign]
    return Harness(settings, engine), settings


@needs_models
async def test_recording_without_speech_is_rejected(tmp_path: Path, video_with_audio: Path) -> None:
    h, settings = make_harness(tmp_path)
    try:
        await h.send_video(video_with_audio)            # the "voice" in this video is a pure tone
        await h.press("consent:yes")
        assert "расслышать речь" in h.tg.last_text() or "мало разборчивой речи" in h.tg.last_text(), h.tg.texts()
        assert not list(settings.voices_dir.glob("*.pt"))
    finally:
        await h.engine.close()


@needs_models
@pytest.mark.skipif(not SPEECH, reason="set VOICE_BOT_TEST_SPEECH to a WAV with real speech")
async def test_clone_and_speak_with_real_model(tmp_path: Path) -> None:
    h, settings = make_harness(tmp_path)
    try:
        await h.send_voice(Path(SPEECH))
        await h.press("consent:yes")
        assert "Голос клонирован" in h.tg.last_text(), h.tg.texts()
        assert (settings.voices_dir / f"{USER_ID}.qwen.pt").is_file()

        await h.send_text(TEXT)
        [audio] = h.tg.of(SendAudio)
        out = tmp_path / "result.mp3"
        out.write_bytes(audio.audio.data)
        assert 8 < await probe_duration(out) < 45
        if os.getenv("VOICE_BOT_KEEP_RESULT"):
            Path(os.environ["VOICE_BOT_KEEP_RESULT"]).write_bytes(audio.audio.data)
    finally:
        await h.engine.close()
