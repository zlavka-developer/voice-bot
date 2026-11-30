"""Code that runs inside the separate TTS worker process.

Voice cloning with Qwen3-TTS (0.6B "Base" model, Apache-2.0) on CPU, plus Whisper to find and
transcribe the cleanest part of the user's recording (the model clones best when it gets a
short reference clip *and* its exact text).

The heavy models live only in this process, so the Telegram bot stays responsive and the
memory is freed by stopping the worker when nobody has used the bot for a while.
Nothing heavy is imported at module level: the main process imports this module only to
reference the functions.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("tts-worker")

SAMPLE_RATE = 24000
FRAME_RATE = 12.5            # audio frames (tokens) per second of speech
CONTEXT_FRAMES = 25          # reference frames given to the audio decoder as left context
CHARS_PER_SECOND = 15.0      # typical speaking rate, used only for sanity limits
MIN_SPEAKER_SIMILARITY = 0.45

LANGUAGES = {
    "ru": "Russian", "en": "English", "de": "German", "fr": "French", "es": "Spanish",
    "it": "Italian", "pt": "Portuguese", "ja": "Japanese", "ko": "Korean", "zh": "Chinese",
    "zh-cn": "Chinese",
}

_model: Any = None
_whisper_dir: str = ""
_threads: int = 0
_whisper: Any = None
_accentuator: Any = None     # Russian stress helper; None = disabled
_voice_cache: dict[tuple[str, float], dict] = {}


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


def init(model_dir: str, whisper_dir: str, threads: int, stress_dir: str = "") -> None:
    """Process-pool initializer: load the model once per worker process."""
    global _model, _whisper_dir, _threads, _accentuator
    import sys
    import warnings

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout
    )
    warnings.filterwarnings("ignore")
    for noisy in ("sox", "qwen_tts", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    import torch
    import transformers

    transformers.logging.set_verbosity_error()

    if threads > 0:
        torch.set_num_threads(threads)
    _threads = torch.get_num_threads()
    _whisper_dir = whisper_dir
    if stress_dir:
        from .stress import Accentuator

        _accentuator = Accentuator(Path(stress_dir))

    started = time.time()
    from qwen_tts import Qwen3TTSModel

    from .qwen_fast import install_fast_code_predictor, shrink_text_embedding

    model = Qwen3TTSModel.from_pretrained(model_dir, device_map="cpu", dtype=torch.float32)
    shrink_text_embedding(model)
    install_fast_code_predictor(model)
    _model = model
    import gc

    gc.collect()
    log.info("Qwen3-TTS loaded in %.0f s (%d threads, %d MB RAM)", time.time() - started, _threads, _rss_mb())


def ping() -> bool:
    return _model is not None


# --------------------------------------------------------------------------- cloning


def _get_whisper() -> Any:
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel

        _whisper = WhisperModel(_whisper_dir, device="cpu", compute_type="int8", cpu_threads=_threads)
    return _whisper


def _transcribe(wav_24k: Any) -> tuple[list, str]:
    """Word-level transcript of the user's recording. Returns (words, language code)."""
    import librosa

    from .reference import Word

    audio = librosa.resample(wav_24k, orig_sr=SAMPLE_RATE, target_sr=16000)
    segments, info = _get_whisper().transcribe(
        audio,
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    words: list[Word] = []
    for seg in segments:
        if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
            continue          # most likely not speech at all
        for w in seg.words or []:
            words.append(Word(float(w.start), float(w.end), w.word, float(w.probability)))
    return words, info.language


def _timed_words(wav_24k: Any, language: str) -> list:
    """Word timings of a generated clip (to check it and to place punctuation pauses)."""
    import librosa

    from .pauses import TimedWord

    audio = librosa.resample(wav_24k, orig_sr=SAMPLE_RATE, target_sr=16000)
    code = {"zh-cn": "zh"}.get(language, language)
    segments, _ = _get_whisper().transcribe(
        audio,
        language=code if code in LANGUAGES else None,
        beam_size=1,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    return [TimedWord(float(w.start), float(w.end), w.word) for seg in segments for w in (seg.words or [])]


def make_voice(sample_wav: str, out_path: str) -> dict:
    """Build the cloning prompt from a recording and save it. Returns info for logging."""
    import soundfile as sf
    import torch

    from .reference import pick_reference_window, window_text

    started = time.time()
    wav, sr = sf.read(sample_wav, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz sample, got {sr}")

    words, language = _transcribe(wav)
    picked = pick_reference_window(words)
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

    with torch.inference_mode():
        item = _model.create_voice_clone_prompt(ref_audio=(clip, sr), ref_text=text)[0]
    voice = {
        "version": 1,
        "ref_code": item.ref_code.cpu(),
        "spk": item.ref_spk_embedding.cpu(),
        "ref_text": text,
        "ref_seconds": len(clip) / sr,
        "language": language,
    }
    tmp = out_path + ".tmp"
    torch.save(voice, tmp)
    os.replace(tmp, out_path)
    info = {
        "ref_seconds": round(len(clip) / sr, 1),
        "ref_from": round(t0, 1),
        "language": language,
        "ref_text": text,
        "seconds_taken": round(time.time() - started, 1),
    }
    log.info("Voice made: %s", {k: v for k, v in info.items() if k != "ref_text"})
    return info


# --------------------------------------------------------------------------- speaking


def _load_voice(path: str) -> dict:
    import torch

    key = (path, os.path.getmtime(path))
    if key not in _voice_cache:
        if len(_voice_cache) > 32:
            _voice_cache.clear()
        _voice_cache[key] = torch.load(path, map_location="cpu", weights_only=True)
    return _voice_cache[key]


def expected_frames(text: str) -> float:
    return max(10.0, len(text) / CHARS_PER_SECOND * FRAME_RATE)


def frame_cap(text: str) -> int:
    """Upper bound on generated frames: beyond this the model is rambling, not reading."""
    return int(expected_frames(text) * 2.3) + 38


def frames_ok(text: str, frames: int) -> bool:
    if frames >= frame_cap(text):
        return False
    return not (len(text) > 20 and frames < expected_frames(text) * 0.35)


def _generate(texts: list[str], voice: dict, language: str, icl: bool, temperature: float) -> list:
    m = _model
    n = len(texts)
    input_ids = m._tokenize_texts([m._build_assistant_text(t) for t in texts])
    if icl:
        ref_ids = [m._tokenize_texts([m._build_ref_text(voice["ref_text"])])[0] for _ in range(n)]
        ref_codes = [voice["ref_code"]] * n
    else:
        ref_ids = [None] * n
        ref_codes = [None] * n
    prompt = {
        "ref_code": ref_codes,
        "ref_spk_embedding": [voice["spk"]] * n,
        "x_vector_only_mode": [not icl] * n,
        "icl_mode": [icl] * n,
    }
    kwargs = m._merge_generate_kwargs(
        temperature=temperature,
        subtalker_temperature=temperature,
        max_new_tokens=max(frame_cap(t) for t in texts),
    )
    codes, _ = m.model.generate(
        input_ids=input_ids,
        ref_ids=ref_ids,
        voice_clone_prompt=prompt,
        languages=[language] * n,
        non_streaming_mode=False,
        **kwargs,
    )
    return codes


def _decode(codes: Any, voice: dict, icl: bool) -> Any:
    """Audio codes -> waveform. In ICL mode the tail of the reference is used as left context
    (the model's own chunked decoder uses the same 25-frame context) and then cut off."""
    import torch

    tokenizer = _model.model.speech_tokenizer
    context = voice["ref_code"][-CONTEXT_FRAMES:] if icl else None
    full = torch.cat([context.to(codes.device), codes], dim=0) if context is not None else codes
    wavs, sr = tokenizer.decode([{"audio_codes": full}])
    wav = wavs[0]
    if context is not None:
        wav = wav[int(len(context) / len(full) * len(wav)) :]
    return wav


def _similarity(wav: Any, voice: dict) -> float:
    """Cosine similarity between the generated audio's speaker embedding and the reference's."""
    import torch

    emb = _model.model.extract_speaker_embedding(audio=wav, sr=SAMPLE_RATE)
    return float(torch.nn.functional.cosine_similarity(emb.flatten().float(), voice["spk"].flatten().float(), dim=0))


MIN_WORD_MATCH = 0.6         # share of the text's words that must be heard in the result


def _attempt(text: str, code: Any, voice: dict, icl: bool, language: str, check_words: bool) -> dict:
    """Decode one generated chunk and judge it: length, voice similarity, and (optionally)
    whether the words of the text are actually spoken."""
    from .pauses import match_ratio, tokenize

    wav = _decode(code, voice, icl) if len(code) else None
    usable = wav is not None and len(wav) > SAMPLE_RATE // 2
    sim = _similarity(wav, voice) if usable else -1.0
    words = _timed_words(wav, language) if usable and check_words else None
    tokens = tokenize(text)
    ratio = match_ratio(tokens, words) if words is not None and len(tokens) >= 3 else 1.0
    ok = (
        wav is not None
        and frames_ok(text, len(code))
        and (sim >= MIN_SPEAKER_SIMILARITY or not icl)
        and ratio >= MIN_WORD_MATCH
    )
    return {"wav": wav, "frames": len(code), "sim": sim, "words": words, "ratio": ratio, "ok": ok,
            "mode": "icl" if icl else "xvec"}


def synthesize_batch(
    voice_path: str,
    texts: list[str],
    language: str,
    out_wavs: list[str],
    temperature: float,
    pause_kinds: list[str] | None = None,
    pauses: dict | None = None,
) -> list[dict]:
    """Speak several text units at once with the given voice (batching is much faster on CPU).

    Every result is sanity-checked (length, voice similarity, words actually spoken); a unit
    that fails is regenerated on its own, and as a last resort without the reference
    transcript. Then punctuation is enforced: pauses after commas etc. inside the unit are
    lengthened where the model rushed, and the unit ends with the pause its final
    punctuation asks for (``pause_kinds``; durations in ``pauses``, see ``PauseSettings``).
    """
    import numpy as np
    import soundfile as sf
    import torch

    from .pauses import PauseSettings, enforce_pauses, room_tone, trim_silence

    voice = _load_voice(voice_path)
    lang = LANGUAGES.get(language, "Auto")
    settings = PauseSettings(**pauses) if pauses else None
    kinds = pause_kinds or [""] * len(texts)
    started = time.time()
    # What the model is given to read: for Russian, the text respelled so that stress sounds
    # right (see stress.py). All checks and pauses still use the original text.
    spoken = [_accentuator.mark(t) for t in texts] if _accentuator is not None and language == "ru" else texts
    results: list[dict] = []
    added = 0.0
    with torch.inference_mode():
        codes = _generate(spoken, voice, lang, True, temperature)
        for text, say, code, out, kind in zip(texts, spoken, codes, out_wavs, kinds):
            attempts = 1
            best = _attempt(text, code, voice, True, language, settings is not None)
            for icl in (True, False):
                if best["ok"]:
                    break
                attempts += 1
                log.warning("Unit failed checks (frames=%d, sim=%.2f, words=%.2f) — retrying (%s)",
                            best["frames"], best["sim"], best["ratio"],
                            "same mode" if icl else "voice-embedding-only mode")
                retry = _attempt(text, _generate([say], voice, lang, icl, temperature)[0], voice, icl,
                                 language, settings is not None)
                if retry["ok"] or best["wav"] is None or retry["ratio"] > best["ratio"]:
                    best = retry
            wav = best["wav"]
            if wav is None:
                raise RuntimeError("model produced no audio")
            stats = {}
            if settings is not None:
                if best["words"]:
                    wav, stats = enforce_pauses(wav, SAMPLE_RATE, text, best["words"], settings)
                    added += stats.get("added_s", 0.0)
                wav = trim_silence(wav, SAMPLE_RATE)
                tail = settings.for_kind(kind)
                if tail > 0:
                    wav = np.concatenate([wav, room_tone(wav, SAMPLE_RATE, int(tail * SAMPLE_RATE))])
            sf.write(out, wav, SAMPLE_RATE, subtype="PCM_16")
            results.append({"seconds": len(wav) / SAMPLE_RATE, "attempts": attempts, "mode": best["mode"],
                            "sim": round(best["sim"], 3), "words": round(best["ratio"], 2), "ok": best["ok"],
                            "pauses": stats})
    audio = sum(r["seconds"] for r in results)
    took = time.time() - started
    log.info(
        "Batch of %d: %.1f s audio in %.1f s (x%.2f realtime), %d MB RAM, sims=%s, words=%s, "
        "pauses extended=%d (+%.1f s)",
        len(texts), audio, took, took / max(audio, 0.1), _rss_mb(), [r["sim"] for r in results],
        [r["words"] for r in results], sum(r["pauses"].get("extended", 0) for r in results), added,
    )
    return results


def benchmark(batch_size: int) -> dict:
    """Diagnostic: time one batch with a synthetic voice (no recording needed)."""
    import torch

    # The synthetic voice may ramble up to the frame cap; that is fine, only the speed matters.
    texts = ["Вчера вечером мы долго гуляли по набережной и разговаривали обо всём на свете."] * batch_size
    dim = _model.model.talker.config.hidden_size
    voice = {"spk": torch.zeros(dim), "ref_code": None, "ref_text": ""}
    started = time.time()
    with torch.inference_mode():
        codes = _generate(texts, voice, "Russian", False, 0.9)
        t_lm = time.time() - started
        for code in codes:
            _decode(code, voice, False)
    took = time.time() - started
    audio = sum(len(c) for c in codes) / FRAME_RATE
    result = {"batch": batch_size, "audio_s": round(audio, 1), "took_s": round(took, 1), "lm_s": round(t_lm, 1),
              "x_realtime": round(took / max(audio, 0.1), 2), "chars_per_s": round(sum(map(len, texts)) / took, 1),
              "rss_mb": _rss_mb(), "threads": _threads}
    log.info("Benchmark: %s", result)
    return result
