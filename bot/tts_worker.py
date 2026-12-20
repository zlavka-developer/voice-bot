"""Code that runs inside the separate TTS worker process.

Voice cloning with ESpeech-TTS (an F5-TTS model trained on Russian with marked stress,
Apache-2.0) on CPU, plus:

* Whisper — finds and transcribes the cleanest part of the user's recording (the model
  clones from a short reference clip *and* its exact text) and checks every generated unit;
* RUAccent — marks the stress of every word, which the voice model then follows.

The heavy models live only in this process, so the Telegram bot stays responsive and the
memory is freed by stopping the worker when nobody has used the bot for a while. Once a model
is loaded, its files are dropped from the kernel's cache (``filecache``): the copy there is
not needed any more, and the container is billed for it.
Nothing heavy is imported at module level: the main process imports this module only to
reference the functions.
"""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from . import filecache
from .align import MAX_EXTRA_LETTERS, MIN_LETTER_RATIO

log = logging.getLogger("tts-worker")

SAMPLE_RATE = 24000
HOP_LENGTH = 256
TARGET_RMS = 0.1
MODEL_CONFIG = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
CHECKPOINT_NAME = "espeech_tts_rlv2.pt"
WEIGHTS_NAME = "model_ema.safetensors"
MAX_ATTEMPTS = 3             # generations of one unit before the best attempt is accepted
SPLIT_ATTEMPTS = 2           # ...and of each half, when a unit is said in two parts after that
RETRY_STEPS = 16             # sampling steps of a retry (the first take uses the configured number)
CUT_OFF_SLOWDOWN = 0.12      # more time for the next take when the last word did not fit in
HARD_WORD_SCORE = -4.0       # a word scored below this is garbled or missing: the take is rejected
EDGE_WORD_SCORE = -0.3       # an edge word scored above this is there, whatever the recogniser wrote
SOFT_ATTEMPTS = 2            # takes spent on a blemish (a slurred word, an odd pitch) rather than a defect
WORD_HOLE_SECONDS = 0.15     # silence inside a word longer than this is a hesitation (real speech: up to ~0.1 s)
# An end louder than this (next to the speech) is worth one more take. A quieter one that has
# not quite died away (down to -20 dB) is only faded out: one sentence in five ended like that,
# and a second take of each cost more time than the fade leaves to hear.
RETAKE_END_DB = -15.0
PITCH_TOLERANCE = 3.0        # semitones a sentence may differ from the usual pitch of the voice
PITCH_HEADROOM = 2.0         # more room upwards for exclamations and questions
PITCH_HISTORY = 12           # recent sentences that define the usual pitch
# Neutral sentences said once with a new voice to learn its usual pitch as the model renders it.
PITCH_PROBES = (
    "Сегодня утром мы вышли из дома пораньше.",
    "Потом долго шли по тихой улице вдоль реки.",
    "К вечеру все спокойно вернулись обратно.",
)
INNER_SENTENCE_BONUS = 0.4   # seconds of extra time per sentence end inside a unit
VOCODER_CONTEXT_FRAMES = 24  # reference frames (~0.25 s) decoded before the new speech, then cut off
# The model is given a fixed length and often runs out of it while the sentence's last sound is
# still at full strength — above all when the sentence ends in a vowel ("баллы", "равно эй").
# Such a clip is decoded once more with the last sound going on and dying away, as a voice does
# before a pause: by 2.5 dB every 11 ms, that is from loud to silent in about 0.1 s (people:
# 0.15 s at the median).
RING_OUT_FRAMES = 16
RING_OUT_DB_PER_FRAME = 2.5
MEL_FLOOR = -11.5            # log of the quietest value the vocoder's input takes
STILL_SOUNDING_DB = -25.0    # an end louder than this (next to the speech) has not died away: 11 of 42 first takes
RING_OUT_WITHIN = 0.3        # ...and is the last word's own sound when that word was heard this close to the end
LAST_SOUND_SCORE = -8.0      # the sentence's last sound scored below this is not there (people: 1 recording in 120)
WHISPER_LANGUAGES = {"ru", "en", "uk", "be", "kk", "de", "fr", "es", "it"}

_model: Any = None
_vocoder: Any = None
_last_take: dict = {}        # what the vocoder was given for the latest take (see _ring_out)
_whisper: Any = None
_whisper_dir: str = ""
_aligner: Any = None
_aligner_dir: str = ""
_separator_dir: str = ""
_accentuator: Any = None
_threads: int = 0
_steps: int = 8
_autocast: Any = None        # torch.bfloat16 when the CPU computes it natively, else None
_voice_cache: dict[tuple[str, float], dict] = {}
_pitch_history: dict[tuple[str, float], list[float]] = {}   # pitch of the sentences spoken with a voice
INNER_SENTENCE_END = re.compile(r"[.!?…]+(?=\s)")


class VoiceError(Exception):
    """Problem with the user's recording; the message is shown to the user."""


def _rss_mb() -> int:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


def cpu_has_bf16() -> bool:
    """True when the CPU has native bfloat16 math (Intel AMX / AVX512-BF16): about 2.5x faster."""
    try:
        with open("/proc/cpuinfo") as fh:
            flags = next((line for line in fh if line.startswith("flags")), "")
    except OSError:
        return False
    return "amx_bf16" in flags or "avx512_bf16" in flags


def _import_f5() -> tuple[Any, Any, Any, Any]:
    """Import the inference classes of f5_tts without its training stack.

    ``f5_tts.model.__init__`` imports the trainer, which needs wandb, datasets and more.
    Registering the package by hand skips that file; the modules used here only need torch."""
    import importlib.util
    import sys
    import types

    if "f5_tts.model" not in sys.modules:
        root = Path(importlib.util.find_spec("f5_tts").submodule_search_locations[0])
        package = types.ModuleType("f5_tts.model")
        package.__path__ = [str(root / "model")]
        sys.modules["f5_tts.model"] = package
    from f5_tts.model.backbones.dit import DiT
    from f5_tts.model.cfm import CFM
    from f5_tts.model.utils import convert_char_to_pinyin, get_tokenizer

    return CFM, DiT, get_tokenizer, convert_char_to_pinyin


def _weights_file(model_dir: Path) -> Path:
    """The inference weights. Normally prepared when the models are downloaded (see
    ``engine``); a raw checkpoint placed in the folder by hand is converted here on first use."""
    from .convert import convert

    weights = model_dir / WEIGHTS_NAME
    checkpoint = model_dir / CHECKPOINT_NAME
    if not weights.is_file() and checkpoint.is_file():
        log.info("Preparing model weights from %s (once)…", checkpoint.name)
        convert(checkpoint, weights)
        checkpoint.unlink()
    return weights


def init(
    model_dir: str, vocos_dir: str, whisper_dir: str, aligner_dir: str, stress_dir: str,
    threads: int, steps: int, precision: str, separator_dir: str = "",
) -> None:
    """Process-pool initializer: load the models once per worker process."""
    global _model, _vocoder, _whisper_dir, _aligner_dir, _accentuator, _threads, _steps, _autocast
    global _separator_dir
    import sys
    import warnings

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout
    )
    warnings.filterwarnings("ignore")
    logging.getLogger("faster_whisper").setLevel(logging.ERROR)
    import torch
    from safetensors.torch import load_file
    from vocos import Vocos

    from .stress import Accentuator

    if threads > 0:
        torch.set_num_threads(threads)
    _threads = torch.get_num_threads()
    _steps = steps
    _whisper_dir = whisper_dir
    _aligner_dir = aligner_dir
    _separator_dir = separator_dir
    _accentuator = Accentuator(Path(stress_dir))
    use_bf16 = precision == "bf16" or (precision == "auto" and cpu_has_bf16())
    _autocast = torch.bfloat16 if use_bf16 else None

    started = time.time()
    CFM, DiT, get_tokenizer, _ = _import_f5()
    vocab_char_map, vocab_size = get_tokenizer(str(Path(model_dir) / "vocab.txt"), "custom")
    model = CFM(
        transformer=DiT(**MODEL_CONFIG, text_num_embeds=vocab_size, mel_dim=100),
        mel_spec_kwargs=dict(
            n_fft=1024, hop_length=HOP_LENGTH, win_length=1024, n_mel_channels=100,
            target_sample_rate=SAMPLE_RATE, mel_spec_type="vocos",
        ),
        odeint_kwargs=dict(method="euler"),
        vocab_char_map=vocab_char_map,
    )
    model.load_state_dict(load_file(str(_weights_file(Path(model_dir)))))
    _model = model.eval()

    vocoder = Vocos.from_hparams(str(Path(vocos_dir) / "config.yaml"))
    vocoder.load_state_dict(torch.load(str(Path(vocos_dir) / "pytorch_model.bin"), map_location="cpu", weights_only=True))
    _vocoder = vocoder.eval()
    filecache.drop([model_dir, vocos_dir])
    import gc

    gc.collect()
    log.info(
        "Voice model loaded in %.0f s (%d threads, %s, %d steps, %d MB RAM)",
        time.time() - started, _threads, "bfloat16" if use_bf16 else "float32", _steps, _rss_mb(),
    )


def ping() -> bool:
    return _model is not None


def memory_mb() -> int:
    """Memory this worker holds right now (-1 when it cannot be read)."""
    return _rss_mb()


# --------------------------------------------------------------------------- text


def spoken_form(text: str) -> str:
    """What the model is given to read: numbers and Latin as Russian words, every stress marked."""
    from .normalize import normalize

    return _accentuator.mark(normalize(text))


# --------------------------------------------------------------------------- listening (Whisper)


def _get_whisper() -> Any:
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel

        _whisper = WhisperModel(_whisper_dir, device="cpu", compute_type="int8", cpu_threads=_threads)
        filecache.drop([_whisper_dir])
    return _whisper


def _to_16k(wav_24k: Any) -> Any:
    import librosa

    return librosa.resample(wav_24k, orig_sr=SAMPLE_RATE, target_sr=16000)


def _transcribe(wav_24k: Any) -> tuple[list, str]:
    """Word-level transcript of the user's recording. Returns (words, language code)."""
    from .reference import Word

    segments, info = _get_whisper().transcribe(
        _to_16k(wav_24k), beam_size=5, word_timestamps=True, vad_filter=True, condition_on_previous_text=False
    )
    words: list[Word] = []
    for seg in segments:
        if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
            continue          # most likely not speech at all
        for w in seg.words or []:
            words.append(Word(float(w.start), float(w.end), w.word, float(w.probability)))
    return words, info.language


def _get_aligner() -> tuple[Any, dict]:
    global _aligner
    if _aligner is None:
        import json

        from transformers import Wav2Vec2ForCTC

        model = Wav2Vec2ForCTC.from_pretrained(_aligner_dir).eval()
        vocab = json.loads((Path(_aligner_dir) / "vocab.json").read_text(encoding="utf-8"))
        filecache.drop([_aligner_dir])
        _aligner = (model, vocab)
    return _aligner


def _listen(wav_24k: Any, spoken_text: str) -> tuple[list | None, dict]:
    """The clip as the acoustic model hears it, against the text it should contain:

    - (word, start, end, score) for every word of ``spoken_text`` (forced alignment), or None
      when the text does not fit the audio at all;
    - how the letters it hears on its own compare with the text (``letter_check``): what is
      missing, what was added or said twice, whether the edges are in place."""
    import torch

    from .align import align_words, heard_letters, last_sound_score, letter_check

    model, vocab = _get_aligner()
    audio = _to_16k(wav_24k)
    audio = (audio - audio.mean()) / max(float(audio.std()), 1e-7)
    with torch.inference_mode():
        log_probs = torch.log_softmax(model(torch.from_numpy(audio)[None]).logits[0], dim=-1).numpy()
    blank = vocab.get("<pad>", 0)
    aligned = align_words(log_probs, vocab, spoken_text, len(audio) / 16000, blank=blank)
    heard = letter_check(spoken_text, heard_letters(log_probs, vocab, blank), vocab)
    heard["last_sound"] = round(last_sound_score(log_probs, vocab, spoken_text, blank), 1)
    return aligned, heard


def _align(wav_24k: Any, spoken_text: str) -> list | None:
    """(word, start, end, score) for every word of ``spoken_text`` in the clip; see ``_listen``."""
    return _listen(wav_24k, spoken_text)[0]


# --------------------------------------------------------------------------- cloning


def _background_profile(original: Any, voice: Any, sr: int) -> Any:
    """``level(start, end)``: how loud the removed music was in that stretch, dB relative to the
    voice there."""
    import numpy as np

    hop = sr // 100
    n = min(len(original), len(voice)) // hop
    rest = (np.asarray(original[: n * hop]) - np.asarray(voice[: n * hop])).reshape(n, hop)
    speech = np.asarray(voice[: n * hop]).reshape(n, hop)
    rest_power = np.concatenate([[0.0], np.cumsum(np.mean(rest.astype(np.float64) ** 2, axis=1))])
    voice_power = np.concatenate([[0.0], np.cumsum(np.mean(speech.astype(np.float64) ** 2, axis=1))])

    def level(start: float, end: float) -> float:
        a, b = max(0, int(start * 100)), min(n, max(int(end * 100), int(start * 100) + 1))
        if b <= a:
            return -120.0
        return 10.0 * float(np.log10(max(rest_power[b] - rest_power[a], 1e-12) / max(voice_power[b] - voice_power[a], 1e-12)))

    return level


def _without_background(wav: Any, sr: int) -> tuple[Any, float | None, bool, Any]:
    """(the recording, or only the voice from it when there is music or noise behind;
    level of that background in dB relative to the voice; whether it was removed;
    ``level(start, end)`` of the removed background over time, or None)."""
    import gc

    from . import separate

    if not _separator_dir or not (Path(_separator_dir) / separate.WEIGHTS_NAME).is_file():
        return wav, None, False, None
    try:
        model = separate.load(_separator_dir)
        filecache.drop([_separator_dir])
        voice, background_db = separate.isolate_voice(model, wav, sr)
    except Exception:  # noqa: BLE001 — cloning works without this step
        log.exception("Could not separate the voice from the background")
        return wav, None, False, None
    finally:
        model = None
        gc.collect()                                           # the separator is needed once per voice
    cleaned = background_db > separate.BACKGROUND_WORTH_REMOVING_DB
    log.info("Background is %+.1f dB relative to the voice: %s", background_db,
             "removed" if cleaned else "recording left as it is")
    if not cleaned:
        return wav, round(background_db, 1), False, None
    return voice, round(background_db, 1), True, _background_profile(wav, voice, sr)


def make_voice(sample_wav: str, out_path: str) -> dict:
    """Pick the reference clip from a recording, transcribe it and save the voice."""
    import soundfile as sf
    import torch

    from .reference import pick_reference_window, window_text

    started = time.time()
    wav, sr = sf.read(sample_wav, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz sample, got {sr}")

    wav, background_db, cleaned, background = _without_background(wav, sr)
    words, language = _transcribe(wav)
    # The reference is processed together with every generated unit, so a compact clip keeps
    # generation fast; 6-10 s is plenty for this model.
    # With music removed, the clip is taken where the music was quietest: what the separator
    # leaves of it is copied into every cloned sentence.
    picked = pick_reference_window(words, min_len=5.0, target=8.0, max_len=10.5, background=background)
    if picked is None:
        raise VoiceError(
            "Не удалось расслышать речь в записи. Пришлите запись, где человек чётко говорит "
            "хотя бы 5–10 секунд, без громкой музыки."
        )
    words = [w for w in words if w.text.strip()]
    i, j = picked
    t0 = max(0.0, words[i].start - 0.15)
    t1 = min(len(wav) / sr, words[j].end + 0.25)
    clip = wav[int(t0 * sr) : int(t1 * sr)]
    text = window_text(words, i, j)
    if len(clip) < 2 * sr or len(text) < 8:
        raise VoiceError(
            "В записи слишком мало разборчивой речи. Пришлите запись, где человек говорит "
            "хотя бы 5–10 секунд подряд."
        )
    voice = reference_voice(clip, text, language)
    clip = voice["audio"].numpy()
    voice["pitch_samples"] = _probe_pitch(voice)
    tmp = out_path + ".tmp"
    torch.save(voice, tmp)
    os.replace(tmp, out_path)
    info = {
        "ref_seconds": round(len(clip) / sr, 1),
        "ref_from": round(t0, 1),
        "language": language,
        "ref_text": text,
        "cleaned": cleaned,
        "background_db": background_db,
        "ref_background_db": round(background(t0, t1), 1) if background else None,
        "seconds_taken": round(time.time() - started, 1),
    }
    log.info("Voice made: %s", {k: v for k, v in info.items() if k != "ref_text"})
    return info


# --------------------------------------------------------------------------- speaking


def _load_voice(path: str) -> dict:
    import torch

    from .pauses import measure_room
    from .prosody import median_pitch

    key = (path, os.path.getmtime(path))
    if key not in _voice_cache:
        if len(_voice_cache) > 32:
            _voice_cache.clear()
            _pitch_history.clear()
        voice = _load_preset(path) if path.endswith(".wav") else torch.load(path, map_location="cpu", weights_only=True)
        measured = median_pitch(voice["audio"].numpy(), SAMPLE_RATE)
        voice["_key"] = key
        voice["_ref_pitch"] = measured[0] if measured else None
        voice["_room"] = measure_room(voice["audio"].numpy(), SAMPLE_RATE)   # the background behind this voice
        _voice_cache[key] = voice
    return _voice_cache[key]


def reference_voice(clip: Any, text: str, language: str = "ru") -> dict:
    """A voice from a reference clip (float32 mono at SAMPLE_RATE) and exactly what is said in it."""
    import numpy as np
    import torch

    clip = np.concatenate([np.asarray(clip, dtype=np.float32), np.zeros(int(0.05 * SAMPLE_RATE), dtype=np.float32)])
    marked = spoken_form(text).rstrip()
    if not marked.endswith((".", "!", "?", "…")):
        marked += "."
    return {
        "version": 2,
        "audio": torch.from_numpy(clip.copy()),
        "ref_text": text,
        "ref_marked": marked + " ",
        "ref_seconds": len(clip) / SAMPLE_RATE,
        "language": language,
    }


def _load_preset(path: str) -> dict:
    """A ready-made voice: its reference clip lies next to the code, with its text in voices.json."""
    import soundfile as sf

    from . import presets

    preset = presets.by_wav(path)
    if preset is None:
        raise FileNotFoundError(f"unknown ready-made voice: {path}")
    clip, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz, got {sr}")
    voice = reference_voice(clip.mean(axis=1), preset.text)
    voice["pitch_samples"] = list(preset.pitch_samples)
    voice["speed"] = preset.speed
    return voice


def probe_preset(path: str) -> list[float]:
    """Pitch probes of a ready-made voice (run once when the voice is added to the bot)."""
    return _probe_pitch(_load_voice(path))


def _probe_pitch(voice: dict) -> list[float]:
    """Pitch (Hz) of a few neutral sentences said with a new voice. The reference clip alone is
    a poor guide: it is short, often lively, and the model may settle a little lower or higher."""
    from .prosody import median_pitch

    samples: list[float] = []
    if _model is None:
        return samples
    for number, text in enumerate(PITCH_PROBES):
        try:
            wav = _synthesize(voice, spoken_form(text), float(voice.get("speed", 1.0)), seed=7000 + number)
            measured = median_pitch(wav, SAMPLE_RATE)
        except Exception:  # noqa: BLE001 — the voice works without the probes
            log.exception("Pitch probe failed")
            break
        if measured and measured[1] >= 0.4:
            samples.append(round(measured[0], 1))
    return samples


def _usual_pitch(voice: dict) -> tuple[float | None, float]:
    """(usual pitch of the voice in Hz, how many semitones a sentence may differ from it)."""
    import numpy as np

    known = list(voice.get("pitch_samples") or []) + _pitch_history.get(voice.get("_key"), [])[-PITCH_HISTORY:]
    if len(known) >= 3:
        return float(np.median(known)), PITCH_TOLERANCE
    return voice.get("_ref_pitch"), PITCH_TOLERANCE + 1.5       # only the reference clip to go by


def planned_frames(ref_frames: int, ref_text: str, gen_text: str, speed: float) -> int:
    """Total length (reference + new speech) in mel frames. The new part gets as much time per
    character as the speaker took in the reference — that is what clones the tempo."""
    gen_bytes = len(gen_text.encode("utf-8"))
    if gen_bytes < 10:
        speed = speed * 0.3                               # very short texts need room, or they get clipped
    frames = ref_frames + int(ref_frames / max(len(ref_text.encode("utf-8")), 1) * gen_bytes / speed)
    # Sentences inside the unit: given a little extra time the model makes a real pause there.
    inner_sentences = len(INNER_SENTENCE_END.findall(gen_text.strip()))
    return frames + int(inner_sentences * INNER_SENTENCE_BONUS * SAMPLE_RATE / HOP_LENGTH)


def _synthesize(voice: dict, marked_text: str, speed: float, seed: int, steps: int | None = None) -> Any:
    """One unit of stress-marked text -> waveform (float32, 24 kHz)."""
    import contextlib

    import torch

    convert = _import_f5()[3]
    audio = voice["audio"].unsqueeze(0)
    rms = float(torch.sqrt(torch.mean(torch.square(audio))))
    if 0 < rms < TARGET_RMS:
        audio = audio * TARGET_RMS / rms
    ref_text = voice["ref_marked"]
    ref_frames = audio.shape[-1] // HOP_LENGTH
    duration = planned_frames(ref_frames, ref_text, marked_text, speed)
    precision = torch.autocast("cpu", dtype=_autocast) if _autocast is not None else contextlib.nullcontext()
    with torch.inference_mode():
        with precision:
            generated, _ = _model.sample(
                cond=audio,
                text=convert([ref_text + marked_text]),
                duration=duration,
                steps=steps or _steps,
                cfg_strength=2.0,
                sway_sampling_coef=-1.0,
                seed=seed,
            )
        # Decode with a little of the reference before the new speech and cut it off afterwards:
        # a vocoder that starts exactly on the first sound smears that sound.
        context = min(VOCODER_CONTEXT_FRAMES, ref_frames)
        mel = generated.to(torch.float32)[:, ref_frames - context :, :].permute(0, 2, 1)
        wav = _vocoder.decode(mel).squeeze(0).numpy()[context * HOP_LENGTH :]
    scale = rms / TARGET_RMS if 0 < rms < TARGET_RMS else 1.0
    _last_take.update(mel=mel, context=context, scale=scale)
    return wav * scale


def _ring_out() -> Any:
    """The latest take once more, with its last sound left to die away instead of stopping
    where the clip ends. The sound itself is not changed: the vocoder is given the same
    frames, followed by the last of them growing quieter."""
    import math

    import torch

    mel, context = _last_take["mel"], _last_take["context"]
    quieter = torch.arange(1, RING_OUT_FRAMES + 1, dtype=mel.dtype) * (RING_OUT_DB_PER_FRAME * math.log(10) / 20)
    last = mel[:, :, -3:].mean(dim=2, keepdim=True)          # the sound the clip stops on
    tail = torch.clamp(last - quieter.view(1, 1, -1), min=MEL_FLOOR)
    with torch.inference_mode():
        wav = _vocoder.decode(torch.cat([mel, tail], dim=2)).squeeze(0).numpy()[context * HOP_LENGTH :]
    return wav * _last_take["scale"]


def _take(voice: dict, marked: str, plain: str, speed: float, seed: int, steps: int | None = None) -> dict:
    """One generation of a piece of text and what the checks say about it."""
    from .align import acoustic_check
    from .pauses import ABRUPT_END_DB, CUT_OFF_END_DB, drop_trailing_sound, end_level_db, silence_inside_words
    from .prosody import median_pitch, semitones

    wav = _synthesize(voice, marked, speed, seed=seed, steps=steps)
    audible = len(wav) > SAMPLE_RATE // 2
    nothing = {"ratio": 0.0, "first": False, "last": False, "extra": 0, "ok": False, "last_sound": -99.0}
    aligned, heard = _listen(wav, plain) if audible else (None, nothing)       # nothing repeated or added?
    end_db = end_level_db(wav, SAMPLE_RATE) if audible else 0.0
    if aligned and end_db > STILL_SOUNDING_DB:
        # Something still sounds at the very end. If the last word had died away before it,
        # it is an added sound: cut it off. If the last word was heard right at the end, it
        # is that word's own last sound, stopped by the end of the clip: let it ring out.
        shorter = drop_trailing_sound(wav, SAMPLE_RATE, aligned[-1][2])
        if len(shorter) > SAMPLE_RATE // 10 and end_level_db(shorter, SAMPLE_RATE) <= ABRUPT_END_DB:
            wav, end_db = shorter, end_level_db(shorter, SAMPLE_RATE)
            heard = _listen(wav, plain)[1]
        elif len(wav) / SAMPLE_RATE - aligned[-1][2] <= RING_OUT_WITHIN:
            wav = _ring_out()
            end_db = end_level_db(wav, SAMPLE_RATE)
    acoustic = acoustic_check(aligned)                       # is every word clearly there?
    # A word said with a stop in the middle ("рас…сказ") has all its letters: only the silence gives it away.
    hole = silence_inside_words(wav, SAMPLE_RATE, [(start, end) for _, start, end, _ in aligned]) if aligned else 0.0
    words_ok, last_missing = judge(heard, acoustic, cut_off=end_db > CUT_OFF_END_DB,
                                   hesitates=hole > WORD_HOLE_SECONDS)
    abrupt = end_db > RETAKE_END_DB                          # the last sound has not died away
    clean = acoustic["ok"] and not abrupt                    # no word is even slurred
    # Is the sentence in the usual register of the voice, or did it come out an interval off?
    usual, tolerance = _usual_pitch(voice)
    too_high = tolerance + (PITCH_HEADROOM if plain.rstrip().endswith(("!", "?")) else 0.0)
    measured = median_pitch(wav, SAMPLE_RATE) if audible else None
    pitch = measured[0] if measured and measured[1] >= 0.4 else None
    offset = semitones(pitch, usual) if pitch and usual else 0.0
    off_by = max(0.0, offset - too_high, -tolerance - offset)
    # The words decide first (2 points); among equals the cleaner end and the pitch closest to
    # the usual one.
    rank = (2.0 * words_ok + heard["ratio"] + 0.15 * heard["first"] + 0.15 * heard["last"]
            - 0.03 * min(heard["extra"], 10) + 0.05 * max(acoustic["worst"], -10.0) - 0.25 * min(off_by, 6.0)
            - 0.02 * max(0.0, end_db - ABRUPT_END_DB))
    return {"wav": wav, "aligned": aligned, "heard": heard, "acoustic": acoustic, "words_ok": words_ok,
            "ok": words_ok and clean and off_by == 0.0, "rank": rank, "pitch": pitch, "offset": offset,
            "end_db": round(end_db, 1), "last_missing": last_missing, "hole": round(hole, 2)}


def judge(heard: dict, acoustic: dict, cut_off: bool, hesitates: bool = False) -> tuple[bool, bool]:
    """(the take can be used, its last word is missing) for one take.

    Both verdicts come from the acoustic model. Laid along the text it scores every word
    (``acoustic``: garbled and missing words); left to itself it writes down the letters it
    hears (``heard``: what was added or said twice, and the edges). A speech recogniser used
    to do the second job, but it spells — "NND" for "нэнд", "0,0,1" for "ноль ноль один",
    "майтник" for "маятник" — and had the bot redo, up to seven times, sentences that were
    fine. An edge word is there when either verdict finds it. And the clip must not stop in
    the middle of a sound (``cut_off``) or have a word with a silence in the middle of it
    (``hesitates``)."""
    first_ok = heard["first"] or acoustic["first"] >= EDGE_WORD_SCORE
    last_ok = (heard["last"] or acoustic["last"] >= EDGE_WORD_SCORE) and heard.get("last_sound", 0.0) >= LAST_SOUND_SCORE
    usable = bool(acoustic["worst"] >= HARD_WORD_SCORE and first_ok and last_ok and not cut_off
                  and not hesitates and heard["extra"] <= MAX_EXTRA_LETTERS and heard["ratio"] >= MIN_LETTER_RATIO)
    return usable, not last_ok


def _pauses_between_words(wav: Any, plain: str, planned: list, room: Any) -> list:
    """The planned pauses that really fall between two words.

    A pause with a piece of a word on either side of it ("рас…сказ") is heard as a stutter,
    while a comma read without a pause is not noticed at all. So the clip with the pauses in
    it is laid against the text once more, and a pause found inside a word is left out."""
    from .pauses import add_pauses, inserts_inside_words

    if not planned:
        return planned
    aligned = _align(add_pauses(wav, SAMPLE_RATE, planned, room), plain)
    if not aligned:                                     # cannot be checked
        return planned
    inside = inserts_inside_words(planned, [(start, end) for _, start, end, _ in aligned], SAMPLE_RATE)
    if inside:
        log.info("%d of %d pause(s) would fall inside a word — left out", len(inside), len(planned))
    return [pause for pause in planned if pause not in inside]


def _best_take(voice: dict, marked: str, plain: str, speed: float, seed: int, attempts: int) -> dict:
    """Say a piece of text up to ``attempts`` times and keep the best take.

    The first take is quick. A retry starts from other noise and takes more sampling steps
    (slower but steadier). It gets more time only when the last word did not fit in: measured
    on ten sentences, 0.3 s of spare time made five of them stop before the last sound had
    died away and garbled a word in two, against one and none without it. (Saying a spare
    word after the text and cutting it off was tried too: three sentences in ten came out
    with a garbled word, against none.) A take with only a blemish — a slurred word, a
    pitch off the usual one, an end that has not quite died away — is worth one more try,
    not three."""
    best: dict | None = None
    slowdown = 0.0
    speed = speed * float(voice.get("speed", 1.0))            # a ready-made voice may have a pace of its own
    for attempt in range(attempts):
        take = _take(voice, marked, plain, speed * (1.0 - slowdown), seed=1000 * attempt + seed,
                     steps=None if attempt == 0 else max(_steps, RETRY_STEPS))
        if best is None or take["rank"] > best["rank"]:
            best = take
        if take["ok"] or (best["words_ok"] and attempt + 1 >= SOFT_ATTEMPTS):
            break
        if not take["words_ok"]:
            if take["last_missing"]:
                slowdown = min(slowdown + CUT_OFF_SLOWDOWN, 0.3)
            log.warning("Take failed the check (heard %s, acoustic %s, end %+.0f dB, silence inside a word %.2f s)"
                        " — generating again", take["heard"], take["acoustic"], take["end_db"], take["hole"])
        else:
            log.info("Take has a blemish (worst word %.1f, %+.1f semitones from the usual pitch, end %+.0f dB)"
                     " — one more try", take["acoustic"]["worst"], take["offset"], take["end_db"])
    assert best is not None
    best["attempts"] = attempt + 1
    return best


def synthesize_batch(
    voice_path: str,
    texts: list[str],
    out_wavs: list[str],
    speed: float = 1.0,
    pause_kinds: list[str] | None = None,
    pauses: dict | None = None,
) -> list[dict]:
    """Speak text units with the given voice, one WAV per unit.

    Every unit is checked three ways: the acoustic model says whether each word is clearly
    there and whether anything was repeated, added or cut off; the silences, whether a word
    has a stop in the middle of it; and the pitch, whether the sentence is in the voice's
    usual register rather than several semitones off. A unit that
    fails is generated again (up to MAX_ATTEMPTS, the best attempt wins), and one that still
    has garbled or missing words is said in two shorter parts. Then punctuation is
    enforced: pauses after commas etc. inside the unit are lengthened where the model rushed,
    and the unit ends with the pause its final punctuation asks for (``pause_kinds``;
    durations in ``pauses``, see ``PauseSettings``).
    """
    import numpy as np
    import soundfile as sf

    from .pauses import (
        PauseSettings, TimedWord, _kind_of_tail, add_pauses, fill_edges, plan_pauses, room_tone, soften_end,
        split_in_two, trim_silence,
    )
    from .stress import strip_marks

    voice = _load_voice(voice_path)
    room = voice.get("_room")
    settings = PauseSettings(**pauses) if pauses else None
    kinds = pause_kinds or [""] * len(texts)
    started = time.time()
    results: list[dict] = []
    added = 0.0

    def finish(take: dict, plain: str) -> Any:
        """Pauses at the punctuation inside the piece, clean edges."""
        nonlocal added
        wav = take["wav"]
        if settings is None:
            return wav
        if take["aligned"]:
            words = [TimedWord(start, end, word) for word, start, end, _ in take["aligned"]]
            planned, _ = plan_pauses(wav, SAMPLE_RATE, plain, words, settings, boundary_slack=0.02)
            pauses = _pauses_between_words(wav, plain, planned, room)
            wav = add_pauses(wav, SAMPLE_RATE, pauses, room)
            added += sum(p.samples for p in pauses) / SAMPLE_RATE
            take["extended"], take["left_out"] = len(pauses), len(planned) - len(pauses)
        return fill_edges(soften_end(trim_silence(wav, SAMPLE_RATE), SAMPLE_RATE), SAMPLE_RATE, room=room)

    for index, (text, out, kind) in enumerate(zip(texts, out_wavs, kinds)):
        marked = spoken_form(text)                 # what the model reads: stress marks, no digits or Latin
        plain = strip_marks(marked)                # the same words without the marks
        best = _best_take(voice, marked, plain, speed, seed=index, attempts=MAX_ATTEMPTS)
        pieces = [(best, plain)]
        halves = None if best["words_ok"] else split_in_two(marked)
        if halves:
            # Still not clean after every attempt: say it in two shorter parts. A short text
            # goes wrong less often, and only the part that went wrong is said again.
            log.warning("Unit still fails the check — saying it in two parts")
            parts = [
                _best_take(voice, half, strip_marks(half), speed, seed=index + 500 * (k + 1), attempts=SPLIT_ATTEMPTS)
                for k, half in enumerate(halves)
            ]
            if sum(p["words_ok"] for p in parts) == 2 or min(p["rank"] for p in parts) > best["rank"]:
                pieces = [(part, strip_marks(half)) for part, half in zip(parts, halves)]
                best = {"ok": all(p["ok"] for p in parts), "words_ok": all(p["words_ok"] for p in parts),
                        "attempts": best["attempts"] + sum(p["attempts"] for p in parts),
                        "heard": {"ratio": round(min(p["heard"]["ratio"] for p in parts), 2)},
                        "offset": parts[0]["offset"], "pitch": parts[0]["pitch"], "split": True}
        for take, _ in pieces:
            if take.get("pitch"):
                _pitch_history.setdefault(voice["_key"], []).append(take["pitch"])
        wavs = [finish(take, piece_plain) for take, piece_plain in pieces]
        wav = wavs[0]
        for piece_plain, nxt in zip([p[1] for p in pieces], wavs[1:]):
            gap = settings.for_kind(_kind_of_tail(piece_plain) or "comma") if settings else 0.2
            wav = np.concatenate([wav, room_tone(wav, SAMPLE_RATE, int(gap * SAMPLE_RATE), room=room), nxt])
        if settings is not None:
            tail = settings.for_kind(kind)
            if tail > 0:
                wav = np.concatenate([wav, room_tone(wav, SAMPLE_RATE, int(tail * SAMPLE_RATE), room=room)])
        sf.write(out, wav, SAMPLE_RATE, subtype="PCM_16")
        results.append({"seconds": len(wav) / SAMPLE_RATE, "attempts": best["attempts"],
                        "letters": best["heard"]["ratio"], "ok": best["ok"],
                        "pauses": {"extended": sum(take.get("extended", 0) for take, _ in pieces),
                                   "left_out": sum(take.get("left_out", 0) for take, _ in pieces)},
                        "pitch": round(best["offset"], 1), "split": bool(best.get("split"))})
    audio = sum(r["seconds"] for r in results)
    took = time.time() - started
    log.info(
        "%d unit(s): %.1f s audio in %.1f s (x%.2f realtime), %d MB RAM, letters heard=%s, attempts=%s, "
        "pitch=%s, pauses extended=%d (+%.1f s), left out=%d",
        len(texts), audio, took, took / max(audio, 0.1), _rss_mb(), [r["letters"] for r in results],
        [r["attempts"] for r in results], [r["pitch"] for r in results],
        sum(r["pauses"].get("extended", 0) for r in results), added,
        sum(r["pauses"].get("left_out", 0) for r in results),
    )
    return results


def benchmark() -> dict:
    """Diagnostic: time one typical unit with a synthetic reference (no recording needed)."""
    import torch

    torch.manual_seed(0)
    voice = {
        "audio": 0.05 * torch.randn(8 * SAMPLE_RATE),
        "ref_marked": "+Это прим+ерный т+екст обр+азца, кот+орый н+ужен т+олько для зам+ера ск+орости раб+оты. ",
    }
    text = spoken_form(
        "Вчера вечером мы долго гуляли по набережной, разговаривали обо всём на свете "
        "и совсем не заметили, как наступила ночь."
    )
    started = time.time()
    wav = _synthesize(voice, text, 1.0, seed=0)
    took = time.time() - started
    audio = len(wav) / SAMPLE_RATE
    result = {"audio_s": round(audio, 1), "took_s": round(took, 1), "x_realtime": round(took / max(audio, 0.1), 2),
              "chars_per_s": round(117 / took, 1), "rss_mb": _rss_mb(), "threads": _threads, "steps": _steps,
              "precision": "bfloat16" if _autocast is not None else "float32"}
    log.info("Benchmark: %s", result)
    return result
