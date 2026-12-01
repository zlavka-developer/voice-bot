"""Take the voice out of a recording that has music or noise behind it.

A cloned voice copies everything in its reference clip, so music under the speech comes back
as a hum in every generated sentence and makes the voice less like the speaker. HTDemucs (the
music source separation model by Meta, MIT licence) splits a recording into drums, bass,
other instruments and vocals; the vocals are the speech.

Only recordings that need it are changed: ``isolate_voice`` also reports how loud everything
that is not the voice was, and the caller keeps the original when that is negligible. (Its
predecessor, Hybrid Demucs v3, was tried first and rejected: on 6 of 29 clean recordings it
took the speech itself for an instrument.)

What it can and cannot do, measured with music 5 dB below the voice: instrumental music gets
19-26 dB quieter; a song with a singer only 4-15 dB, because the singer is a voice too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

REPO_ID = "adefossez/HTDemucs"
WEIGHTS_NAME = "955717e8.safetensors"
MODEL_RATE = 44100
# Clean recordings measure -21...-44 dB of "background" (the model's own leakage); music that
# is 15 dB below the voice measures about -15 dB. Anything quieter than this is left alone.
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
    with torch.inference_mode():
        sources = apply_model(model, ((mix - mean) / std)[None], split=True, overlap=0.25, shifts=0, progress=False)[0]
    vocals = model.sources.index("vocals")
    voice = sources[vocals].mean(0)
    rest = sum(sources[i].mean(0) for i in range(len(model.sources)) if i != vocals)
    voice_power, rest_power = float(voice.pow(2).mean()), float(rest.pow(2).mean())
    background_db = 10.0 * float(np.log10(max(rest_power, 1e-12) / max(voice_power, 1e-12)))
    clean = AF.resample(voice * std + mean, MODEL_RATE, sr).numpy()
    out = np.zeros(len(wav), dtype=np.float32)
    n = min(len(wav), len(clean))
    out[:n] = clean[:n]
    return out, background_db
