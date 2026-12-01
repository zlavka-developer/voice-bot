from __future__ import annotations

import numpy as np
import pytest

from bot import tts_worker
from bot.prosody import median_pitch, semitones

SR = 24000


def voice_like(pitch: float, seconds: float = 1.5, harmonics: int = 12, seed: int = 0) -> np.ndarray:
    """A buzzy tone with falling harmonics and a little noise: close enough to a vowel."""
    t = np.arange(int(seconds * SR)) / SR
    wav = sum(np.sin(2 * np.pi * pitch * k * t) / k for k in range(1, harmonics + 1))
    wav = wav / np.abs(wav).max() * 0.3
    return (wav + np.random.default_rng(seed).normal(0, 0.003, len(t))).astype(np.float32)


@pytest.mark.parametrize("pitch", [90.0, 120.0, 165.0, 220.0, 300.0])
def test_pitch_of_a_steady_voice(pitch: float) -> None:
    measured = median_pitch(voice_like(pitch), SR)
    assert measured is not None
    assert abs(semitones(measured[0], pitch)) < 0.3
    assert measured[1] > 1.0                                   # nearly all of it is voiced


def test_pitch_is_the_median_over_the_clip() -> None:
    clip = np.concatenate([voice_like(200.0, 2.0), voice_like(120.0, 0.6)])
    assert abs(semitones(median_pitch(clip, SR)[0], 200.0)) < 0.3


def test_pauses_and_noise_do_not_count() -> None:
    silence = np.zeros(SR, dtype=np.float32)
    noise = np.random.default_rng(1).normal(0, 0.05, SR).astype(np.float32)
    clip = np.concatenate([silence, voice_like(150.0, 1.0), noise])
    measured = median_pitch(clip, SR)
    assert abs(semitones(measured[0], 150.0)) < 0.3 and 0.8 < measured[1] < 1.3
    assert median_pitch(noise, SR) is None
    assert median_pitch(silence, SR) is None
    assert median_pitch(voice_like(150.0, 0.05), SR) is None    # too short to tell


def test_semitones() -> None:
    assert semitones(200.0, 100.0) == pytest.approx(12.0)
    assert semitones(100.0, 200.0) == pytest.approx(-12.0)
    assert semitones(150.0, 150.0) == 0.0


def test_usual_pitch_of_a_voice() -> None:
    key = ("voice.pt", 1.0)
    tts_worker._pitch_history.pop(key, None)
    legacy = {"_key": key, "_ref_pitch": 180.0}                # cloned before pitch probes existed
    assert tts_worker._usual_pitch(legacy) == (180.0, tts_worker.PITCH_TOLERANCE + 1.5)
    probed = {"_key": key, "_ref_pitch": 180.0, "pitch_samples": [150.0, 160.0, 155.0]}
    assert tts_worker._usual_pitch(probed) == (155.0, tts_worker.PITCH_TOLERANCE)
    # What the voice has just said counts too, and only the recent sentences.
    tts_worker._pitch_history[key] = [300.0] * 5 + [170.0] * tts_worker.PITCH_HISTORY
    assert tts_worker._usual_pitch(probed) == (170.0, tts_worker.PITCH_TOLERANCE)
    assert tts_worker._usual_pitch(legacy) == (170.0, tts_worker.PITCH_TOLERANCE)
    tts_worker._pitch_history.pop(key, None)
