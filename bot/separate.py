"""Take the voice out of a recording that has music or noise behind it.

A cloned voice copies everything in its reference clip, so music under the speech comes back
as a hum in every generated sentence and makes the voice less like the speaker. HTDemucs (the
music source separation model by Meta, MIT licence) separates a recording into drums, bass,
other instruments and vocals; the vocals are the speech. Of the fine-tuned set (htdemucs_ft:
one model per source) only the vocals model is used: it gives exactly the vocals of the whole
set at a quarter of the cost.

Only recordings that need it are changed: ``isolate_voice`` also reports how loud everything
that is not the voice was, and the caller keeps the original when that is negligible.

Measured on speech with music 5 dB below it (2 voices x 4 styles of music): the music gets
14.4 dB quieter (median; the general HTDemucs model used before: 12.5 dB) with the same small
change to the voice. A song with a singer is the hard case: the singer is a voice too.
Rejected after measuring: 2 random shifts (no gain, twice the time), a second pass (no gain),
an extra Wiener mask on top (worse). Hybrid Demucs v3 took speech itself for an instrument in
6 of 29 clean recordings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

REPO_ID = "adefossez/HTDemucs-ft"
WEIGHTS_NAME = "04573f0d.safetensors"       # the vocals model of htdemucs_ft
MODEL_RATE = 44100
# Clean recordings measure well below this (the model's own leakage); music 15 dB below the
# voice measures about -15 dB. Anything quieter than this is left alone.
BACKGROUND_WORTH_REMOVING_DB = -18.0


def load(model_dir: str | Path) -> Any:
    from demucs.hf import load_safetensors_model

    return load_safetensors_model(Path(model_dir) / WEIGHTS_NAME).eval()


def isolate_voice(model: Any, wav: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """(the voice alone, same rate and length; level of everything else in dB relative to the
    voice). ``wav`` is mono float32."""
    import torch
    import torchaudio.functional as AF
    from demucs.apply import apply_model

    mono = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
    mix = AF.resample(mono, sr, MODEL_RATE).repeat(2, 1)             # the model wants stereo 44.1 kHz
    mean, std = mix.mean(), mix.std().clamp_min(1e-8)
    normalized = (mix - mean) / std
    with torch.inference_mode():
        sources = apply_model(model, normalized[None], split=True, overlap=0.25, shifts=0, progress=False)[0]
    voice = sources[model.sources.index("vocals")].mean(0)
    rest = normalized.mean(0) - voice                                 # everything that is not the voice
    voice_power, rest_power = float(voice.pow(2).mean()), float(rest.pow(2).mean())
    background_db = 10.0 * float(np.log10(max(rest_power, 1e-12) / max(voice_power, 1e-12)))
    clean = AF.resample(voice * std + mean, MODEL_RATE, sr).numpy()
    out = np.zeros(len(wav), dtype=np.float32)
    n = min(len(wav), len(clean))
    out[:n] = clean[:n]
    return out, background_db
