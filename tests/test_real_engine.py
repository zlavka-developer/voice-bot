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
from bot.engine import ALIGNER_REPO, SEPARATOR_REPO, TTS_REPO, VOCODER_REPO, WHISPER_REPO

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


needs_separator = pytest.mark.skipif(
    not (MODELS_DIR / SEPARATOR_REPO[2] / SEPARATOR_REPO[1][0]).is_file() or not SPEECH,
    reason="needs the HTDemucs model and VOICE_BOT_TEST_SPEECH",
)


@needs_separator
def test_voice_is_taken_out_of_music() -> None:
    import numpy as np
    import soundfile as sf

    from bot import separate

    speech, sr = sf.read(SPEECH, dtype="float32", always_2d=True)
    speech = speech.mean(axis=1)[: 8 * sr]
    t = np.arange(len(speech)) / sr
    chord = sum(np.sin(2 * np.pi * f * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t)) for f in (196.0, 246.9, 293.7, 392.0))
    beat = np.random.default_rng(0).normal(0, 1, len(t)) * (np.modf(t * 2)[0] < 0.08)   # a "drum" twice a second
    music = (chord + 2 * beat).astype(np.float32)
    music *= float(np.sqrt(np.mean(speech**2)) / np.sqrt(np.mean(music**2))) * 10 ** (-5 / 20)   # 5 dB below the voice

    model = separate.load(MODELS_DIR / SEPARATOR_REPO[2])
    _, clean_background = separate.isolate_voice(model, speech, sr)
    assert clean_background < separate.BACKGROUND_WORTH_REMOVING_DB           # a clean recording is left alone
    voice, background = separate.isolate_voice(model, speech + music, sr)
    assert background > separate.BACKGROUND_WORTH_REMOVING_DB                 # music is noticed...
    assert len(voice) == len(speech)
    left = float(np.dot(voice - speech, music) / np.dot(music, music))        # ...and what is left of it is small
    assert abs(left) < 0.2, left                                              # at least 14 dB quieter


@needs_models
async def test_ready_made_voice_speaks_without_cloning(tmp_path: Path) -> None:
    from bot import presets

    presets.catalog.cache_clear()
    h, settings = make_harness(tmp_path)
    try:
        await h.press("voice:pick:daniil")
        assert "Даниил" in h.tg.last_text()
        await h.send_text("Привет! Скорость — 0,4 м/с, это 2%.")
        [sent] = h.tg.of(SendDocument)
        out = tmp_path / "preset.mp3"
        out.write_bytes(sent.document.data)
        assert 3 < await probe_duration(out) < 15
        assert not list(settings.voices_dir.glob("*.pt"))                    # nothing was cloned
    finally:
        await h.engine.close()
