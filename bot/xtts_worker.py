"""Code that runs inside the separate TTS worker process.

The heavy XTTS-v2 model (PyTorch, ~2 GB of RAM) lives only in this process, so the
Telegram bot stays responsive and the memory can be freed by simply stopping the
worker when nobody has used the bot for a while.

Nothing here is imported by the main bot process except through the process pool.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SAMPLE_RATE = 24000  # XTTS-v2 output sample rate

_model: Any = None
_latents_cache: dict[tuple[str, float], tuple[Any, Any]] = {}


def _load_audio(audiopath: str, sampling_rate: int):  # replacement for TTS's torchaudio-based loader
    import soundfile as sf
    import torch
    import torchaudio.functional as AF

    data, sr = sf.read(audiopath, dtype="float32", always_2d=True)
    audio = torch.from_numpy(data.T.copy())
    if audio.size(0) != 1:
        audio = audio.mean(dim=0, keepdim=True)
    if sr != sampling_rate:
        audio = AF.resample(audio, sr, sampling_rate)
    return audio.clamp_(-1, 1)


def _load_checkpoint_mmap(path: Any, map_location: Any = None, **kwargs: Any) -> Any:
    """Memory-map the 1.8 GB checkpoint instead of reading a full copy into RAM first."""
    import torch

    return torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)


def _rss_mb() -> int:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


def init(model_dir: str, threads: int) -> None:
    """Process-pool initializer: load the model once per worker process."""
    global _model
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s tts-worker: %(message)s")
    import torch

    if threads > 0:
        torch.set_num_threads(threads)
    import TTS.tts.models.xtts as xtts_module
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    xtts_module.load_audio = _load_audio  # avoid torchaudio backend differences
    xtts_module.load_fsspec = _load_checkpoint_mmap

    config = XttsConfig()
    config.load_json(str(Path(model_dir) / "config.json"))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=model_dir, eval=True, use_deepspeed=False)
    model.eval()
    _model = model
    import gc

    gc.collect()
    log.info("XTTS model loaded (%d threads, %d MB RAM)", torch.get_num_threads(), _rss_mb())


def ping() -> bool:
    return _model is not None


def make_voice(sample_wav: str, out_path: str) -> None:
    """Compute speaker conditioning from a reference recording and save it."""
    import torch

    cfg = _model.config
    with torch.inference_mode():
        gpt_cond_latent, speaker_embedding = _model.get_conditioning_latents(
            audio_path=[sample_wav],
            gpt_cond_len=cfg.gpt_cond_len,
            gpt_cond_chunk_len=cfg.gpt_cond_chunk_len,
            max_ref_length=cfg.max_ref_len,
            sound_norm_refs=cfg.sound_norm_refs,
        )
    tmp = out_path + ".tmp"
    torch.save({"gpt_cond_latent": gpt_cond_latent, "speaker_embedding": speaker_embedding}, tmp)
    os.replace(tmp, out_path)


def _latents(path: str) -> tuple[Any, Any]:
    import torch

    key = (path, os.path.getmtime(path))
    if key not in _latents_cache:
        if len(_latents_cache) > 32:
            _latents_cache.clear()
        data = torch.load(path, map_location="cpu")
        _latents_cache[key] = (data["gpt_cond_latent"], data["speaker_embedding"])
    return _latents_cache[key]


def synthesize(
    voice_path: str, text: str, language: str, out_wav: str, speed: float, temperature: float
) -> float:
    """Speak one chunk of text with the given voice; returns the duration in seconds."""
    import soundfile as sf
    import torch

    gpt_cond_latent, speaker_embedding = _latents(voice_path)
    cfg = _model.config
    with torch.inference_mode():
        out = _model.inference(
            text,
            language,
            gpt_cond_latent,
            speaker_embedding,
            temperature=temperature,
            length_penalty=cfg.length_penalty,
            repetition_penalty=cfg.repetition_penalty,
            top_k=cfg.top_k,
            top_p=cfg.top_p,
            speed=speed,
            enable_text_splitting=False,
        )
    wav = out["wav"]
    sf.write(out_wav, wav, SAMPLE_RATE, subtype="PCM_16")
    return len(wav) / SAMPLE_RATE
