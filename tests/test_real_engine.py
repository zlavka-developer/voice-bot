"""The real models (ESpeech-TTS, Whisper, aligner, RUAccent), end to end through the handlers.

Slow (loads ~4 GB of models, runs on CPU). Skipped unless the models are present:
set VOICE_BOT_MODELS_DIR or put them in .models/ (see MODEL_REPOS in bot/engine.py).
The reference "recording" is real speech when VOICE_BOT_TEST_SPEECH points to a WAV file;
otherwise the test only checks that a tone is rejected as "no speech".
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from aiogram.methods import SendDocument

from bot.__main__ import build_engine
from bot.audio import probe_duration
from bot.config import Settings
from bot.engine import ALIGNER_REPO, TTS_REPO, VOCODER_REPO, WHISPER_REPO

from .test_flow import USER_ID, Harness

MODELS_DIR = Path(os.getenv("VOICE_BOT_MODELS_DIR", Path(__file__).parent.parent / ".models"))
SPEECH = os.getenv("VOICE_BOT_TEST_SPEECH", "")
have_models = all(
    (MODELS_DIR / repo[2] / name).is_file()
    for repo, name in ((TTS_REPO, "vocab.txt"), (VOCODER_REPO, "config.yaml"), (WHISPER_REPO, "model.bin"),
                       (ALIGNER_REPO, "pytorch_model.bin"))
)
needs_models = pytest.mark.skipif(not have_models, reason=f"models not found in {MODELS_DIR}")


TEXT = (
    "Привет! Это проверка клонированного голоса. Сначала идёт длинное предложение, в котором есть запятые, "
    "тире — и даже двоеточие: всё это должно быть слышно.\n\n"
    "А это уже второй абзац, и перед ним должна быть пауза подлиннее."
)


def make_harness(tmp_path: Path) -> tuple[Harness, Settings]:
    settings = Settings(telegram_token="42:TEST", data_dir=tmp_path / "data", idle_unload_minutes=0)
    engine = build_engine(settings)
    engine.models_dir = MODELS_DIR                      # use the already-downloaded models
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
        voice_file = settings.voices_dir / f"{USER_ID}.f5.pt"
        assert voice_file.is_file()
        import torch

        probes = torch.load(voice_file, weights_only=True)["pitch_samples"]
        assert len(probes) == 3 and all(60 < hz < 450 for hz in probes), probes   # the voice's usual pitch

        await h.send_text(TEXT)
        [sent] = h.tg.of(SendDocument)
        out = tmp_path / "result.mp3"
        out.write_bytes(sent.document.data)
        assert 8 < await probe_duration(out) < 45
        if os.getenv("VOICE_BOT_KEEP_RESULT"):
            Path(os.environ["VOICE_BOT_KEEP_RESULT"]).write_bytes(sent.document.data)
    finally:
        await h.engine.close()
