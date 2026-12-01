"""Keep only the inference weights of the published voice-model checkpoint.

The checkpoint (2.7 GB) holds two copies of the model plus training state. Run as
``python -m bot.convert <checkpoint.pt> <weights.safetensors>`` it writes the copy used for
inference (1.3 GB, loads instantly). It runs as a separate short process so that the bot's
main process never has to import PyTorch.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def convert(checkpoint_path: Path, weights_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    state = {
        key.replace("ema_model.", ""): value.contiguous()
        for key, value in checkpoint["ema_model_state_dict"].items()
        if key not in ("initted", "step")
    }
    for key in ("mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"):
        state.pop(key, None)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = weights_path.with_suffix(".tmp")
    save_file(state, str(tmp))
    os.replace(tmp, weights_path)


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
