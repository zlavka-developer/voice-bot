"""Make generated speech respect punctuation.

Two tools, both pure Python + numpy (no model imports) so they can be unit-tested:

* ``split_units`` cuts a text into sentence-sized units and says how long the pause after
  each one must be (full stop, question mark, ellipsis, paragraph break ...). The units are
  generated separately, so these pauses are exact.
* ``enforce_pauses`` handles punctuation *inside* a unit (commas, dashes, short sentences
  that were merged). Given word timings of the generated audio (from Whisper) it finds the
  spot after each punctuated word, measures the silence that is already there and, if it is
  shorter than required, inserts the missing silence at the quietest point.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

SENTENCE_MARKS = ".!?"
ELLIPSIS_MARKS = "…"
CLAUSE_MARKS = ",;:"
DASHES = "—–"


@dataclass(frozen=True)
class PauseSettings:
    comma: float = 0.22        # , ; : and dashes
    sentence: float = 0.45     # . ! ?
    ellipsis: float = 0.65     # … / ...
    paragraph: float = 0.85    # line break

    def for_kind(self, kind: str) -> float:
        return {"comma": self.comma, "sentence": self.sentence, "ellipsis": self.ellipsis,
                "paragraph": self.paragraph}.get(kind, 0.0)


@dataclass(frozen=True)
class Unit:
    text: str
    pause_kind: str            # what follows the unit: "sentence", "ellipsis", "paragraph", "comma" or ""


@dataclass(frozen=True)
class Token:
    norm: str                  # lower-case letters/digits only, for matching with the transcript
    pause_kind: str            # punctuation after this word: "", "comma", "sentence", "ellipsis"


@dataclass(frozen=True)
class TimedWord:
    start: float
    end: float
    text: str


# --------------------------------------------------------------------------- text


def _norm(word: str) -> str:
    return re.sub(r"[^0-9a-zа-я]+", "", word.lower().replace("ё", "е"))


def _kind_of_tail(tail: str) -> str:
    """Pause kind for the punctuation that ends a word or a unit."""
    tail = tail.rstrip("\"'»”)]")
    if tail.endswith(ELLIPSIS_MARKS) or tail.endswith(".."):
        return "ellipsis"
    if tail[-1:] in SENTENCE_MARKS:
        return "sentence"
    if tail[-1:] in CLAUSE_MARKS or tail[-1:] in DASHES:
        return "comma"
    return ""


def tokenize(text: str) -> list[Token]:
    """Words of ``text`` with the kind of pause their trailing punctuation asks for."""
    tokens: list[Token] = []
    for raw in text.split():
        norm = _norm(raw)
        if not norm:                       # a standalone mark such as " — ": pause after the previous word
            kind = _kind_of_tail(raw) or ("comma" if raw in DASHES or raw == "-" else "")
            if tokens and kind and not tokens[-1].pause_kind:
                tokens[-1] = Token(tokens[-1].norm, kind)
            continue
        tokens.append(Token(norm, _kind_of_tail(raw)))
    if tokens:                             # the end of the unit is handled by the unit's own pause
        tokens[-1] = Token(tokens[-1].norm, "")
    return tokens


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])[\"'»”)\]]*\s+")
_CLAUSE_SPLIT = re.compile(r"(?<=[,;:])\s+|\s+(?=[—–]\s)")


Measure = Callable[[str], int]


def _pack(pieces: list[str], limit: int, measure: Measure = len) -> list[str]:
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}" if current else piece
        if measure(candidate) <= limit:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks


def _split_long(sentence: str, limit: int, measure: Measure = len) -> list[str]:
    if measure(sentence) <= limit:
        return [sentence]
    parts: list[str] = []
    for clause in _CLAUSE_SPLIT.split(sentence):
        if measure(clause) <= limit:
            parts.append(clause)
            continue
        words: list[str] = []
        for word in clause.split():
            words += [word[i : i + limit] for i in range(0, len(word), limit)]  # absurdly long "words"
        parts += _pack(words, limit, measure)
    return _pack(parts, limit, measure)


def split_in_two(text: str, min_words: int = 3) -> tuple[str, str] | None:
    """Cut a sentence at the punctuation mark nearest its middle: (first part, second part), or
    None when there is no mark with at least ``min_words`` words on both sides."""
    clauses = [c for c in _CLAUSE_SPLIT.split(text.strip()) if c.strip()]
    best: tuple[int, str, str] | None = None
    for k in range(1, len(clauses)):
        first, second = " ".join(clauses[:k]), " ".join(clauses[k:])
        if len(first.split()) < min_words or len(second.split()) < min_words:
            continue
        balance = abs(len(first) - len(second))
        if best is None or balance < best[0]:
            best = (balance, first, second)
    return (best[1], best[2]) if best else None


def split_units(text: str, limit: int = 200, merge_below: int = 12, measure: Measure = len) -> list[Unit]:
    """Split text into units to generate one by one, each with the pause that must follow it.

    A unit is one sentence: the voice model is at its most reliable on single sentences
    (several short sentences in one go made it swallow words in tests). Only a tiny sentence
    ("Да.", "Привет!") is joined to its neighbour; sentences longer than ``limit`` are cut at
    commas. ``measure`` says how long a piece of text is; the engine passes the length of the
    text as it will be said ("±0,05 см" is 8 characters and 44 letters of speech).
    """
    units: list[Unit] = []
    paragraphs = [p for p in re.split(r"\s*\n+\s*", text.strip()) if p.strip()]
    for p_index, paragraph in enumerate(paragraphs):
        sentences = [" ".join(s.split()) for s in _SENTENCE_SPLIT.split(paragraph) if s and s.strip()]
        merged: list[str] = []
        carry = ""                                   # a tiny sentence waiting to join the next one
        for sentence in sentences:
            if carry and measure(f"{carry} {sentence}") <= limit:
                sentence, carry = f"{carry} {sentence}", ""
            elif carry:
                merged.append(carry)
                carry = ""
            if len(sentence) < merge_below:
                carry = sentence
            else:
                merged.append(sentence)
        if carry:                                    # a tiny last sentence joins the previous one
            if merged and measure(f"{merged[-1]} {carry}") <= limit:
                merged[-1] = f"{merged[-1]} {carry}"
            else:
                merged.append(carry)
        for s_index, sentence in enumerate(merged):
            pieces = _split_long(sentence, limit, measure)
            for k, piece in enumerate(pieces):
                if k < len(pieces) - 1:
                    kind = _kind_of_tail(piece) or "comma"
                elif s_index < len(merged) - 1:
                    kind = _kind_of_tail(piece) or "sentence"
                elif p_index < len(paragraphs) - 1:
                    kind = "paragraph"
                else:
                    kind = ""
                units.append(Unit(piece, kind))
    return units


# --------------------------------------------------------------------------- audio


def rms_envelope(wav: np.ndarray, sr: int, hop: float = 0.01, window: float = 0.02) -> np.ndarray:
    hop_n, win_n = max(1, int(sr * hop)), max(1, int(sr * window))
    if len(wav) < win_n:
        return np.zeros(0, dtype=np.float32)
    frames = 1 + (len(wav) - win_n) // hop_n
    idx = np.arange(win_n)[None, :] + hop_n * np.arange(frames)[:, None]
    return np.sqrt(np.mean(np.square(wav[idx], dtype=np.float64), axis=1)).astype(np.float32)


def quiet_threshold(env: np.ndarray) -> float:
    """Level below which a frame counts as a pause: well under the speech level of this clip."""
    if len(env) == 0:
        return 0.0
    return float(max(0.08 * speech_level(env), 1e-4))


def _longest_quiet_run(env: np.ndarray, lo: int, hi: int, thr: float) -> tuple[int, int]:
    """(start, length) in frames of the longest run below ``thr`` within [lo, hi)."""
    best_start, best_len, run_start = lo, 0, None
    for i in range(lo, hi + 1):
        quiet = i < hi and env[i] < thr
        if quiet and run_start is None:
            run_start = i
        elif not quiet and run_start is not None:
            if i - run_start > best_len:
                best_start, best_len = run_start, i - run_start
            run_start = None
    return best_start, best_len


ROOM_FFT = 512
ROOM_LOUDEST_DB = -30.0      # pauses never carry a background louder than this, relative to the speech
# Sentences that end naturally leave the last 30 ms of a take 30-37 dB below the speech.
ABRUPT_END_DB = -20.0        # a clip whose last 30 ms are louder than this next to its speech ends too soon
CUT_OFF_END_DB = -10.0       # ...and louder than this: it stops in the middle of a sound
STILL_SOUNDING_DB = -30.0    # ...and one whose last 10 ms are louder than this gets a short fade-out
QUIET_END_DB = -35.0         # below this (next to the speech) a word has died away
MIN_PAUSE = 0.1              # seconds of silence between two words that make a pause (a "к" closes for less)


@dataclass(frozen=True)
class Room:
    """The background sound of a voice: its spectrum and its level in dB relative to the speech."""

    psd: np.ndarray
    level_db: float


def speech_level(env: np.ndarray) -> float:
    """Typical level of the speech in a clip (its louder frames)."""
    loud = env[env >= np.percentile(env, 60)] if len(env) else env
    return float(np.median(loud)) if len(loud) else 0.0


def _spectrum(pool: np.ndarray) -> np.ndarray:
    if len(pool) < ROOM_FFT:
        return np.ones(ROOM_FFT // 2 + 1)
    frames = np.lib.stride_tricks.sliding_window_view(pool, ROOM_FFT)[:: ROOM_FFT // 2] * np.hanning(ROOM_FFT)
    return np.mean(np.abs(np.fft.rfft(frames, axis=1)) ** 2, axis=0)


def _quiet_pool(wav: np.ndarray, sr: int, env: np.ndarray, limit: float) -> np.ndarray:
    hop = max(1, int(0.01 * sr))
    quiet = np.flatnonzero(env <= limit)
    return np.concatenate([wav[i * hop : i * hop + hop] for i in quiet if i * hop + hop <= len(wav)] or [np.zeros(0)])


def measure_room(wav: np.ndarray, sr: int, share: float = 3.0) -> Room | None:
    """The background of a recording, from its quietest moments (the pauses between phrases).

    Measured once on the reference clip of a voice and used for every pause made with that
    voice. Measuring it on each generated sentence instead does not work: a sentence without
    pauses has no quiet moments, its softest consonants pass for the background, and the pause
    after it gets a hiss only 16-20 dB below the voice.
    """
    env = rms_envelope(wav, sr)
    live = env[env > 1e-4]
    level = speech_level(env)
    if len(live) < 50 or level <= 0:
        return None
    if len(live) < 0.95 * len(env):                     # the pauses are dead silent (a noise gate): no room at all
        return Room(np.ones(ROOM_FFT // 2 + 1), -120.0)
    # A few dead frames are padding, not pauses, and say nothing about the room: they are skipped.
    pool = _quiet_pool(wav, sr, np.where(env > 1e-4, env, np.inf), float(np.percentile(live, share)))
    if len(pool) < ROOM_FFT:
        return None
    background = float(np.sqrt(np.mean(np.square(pool, dtype=np.float64))))
    level_db = 20.0 * float(np.log10(max(background, 1e-9) / level))
    return Room(_spectrum(pool), min(level_db, ROOM_LOUDEST_DB))


def room_tone(wav: np.ndarray, sr: int, n: int, seed: int = 0, room: Room | None = None) -> np.ndarray:
    """``n`` samples of background sound, to fill a pause in ``wav``.

    Pure digital silence in the middle of speech that has a faint background (any cloned
    voice carries the room of its reference) is heard as the sound cutting out. Instead,
    noise with the spectrum and level of the voice's ``room`` is generated (5 ms fade in/out,
    so joining it to speech never clicks). Without ``room`` the quiet frames of the clip
    itself are the guide, which is less reliable.
    """
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    env = rms_envelope(wav, sr)
    if len(env) == 0:
        return np.zeros(n, dtype=np.float32)
    loudest = speech_level(env) * 10 ** (ROOM_LOUDEST_DB / 20)
    if room is not None:
        psd, level = room.psd, speech_level(env) * 10 ** (room.level_db / 20)
    else:
        floor = float(np.percentile(env, 10))
        pool = _quiet_pool(wav, sr, env, max(floor * 1.6, 1e-6))
        level = float(np.sqrt(np.mean(np.square(pool, dtype=np.float64)))) if len(pool) else 0.0
        psd = _spectrum(pool)
    level = min(level, loudest)
    if level < 1e-5:
        return np.zeros(n, dtype=np.float32)
    kernel = np.roll(np.fft.irfft(np.sqrt(psd), ROOM_FFT), ROOM_FFT // 2) * np.hanning(ROOM_FFT)
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n + ROOM_FFT)
    tone = np.convolve(white, kernel, mode="same")[ROOM_FFT // 2 : ROOM_FFT // 2 + n]
    tone *= level / max(float(np.sqrt(np.mean(tone**2))), 1e-12)
    fade = min(int(0.005 * sr), n // 2)
    if fade:
        ramp = np.linspace(0.0, 1.0, fade)
        tone[:fade] *= ramp
        tone[-fade:] *= ramp[::-1]
    return tone.astype(np.float32)


def trim_silence(wav: np.ndarray, sr: int, keep: float = 0.08) -> np.ndarray:
    """Remove leading/trailing silence, keeping ``keep`` seconds of margin.

    The threshold is well below the pause threshold and the margin is generous: soft sounds at
    the edges of speech ("с", "ф", "х") are quiet and must not be cut off."""
    hop = 0.01
    env = rms_envelope(wav, sr, hop)
    if len(env) == 0:
        return wav
    thr = 0.35 * quiet_threshold(env)
    loud = np.nonzero(env >= thr)[0]
    if len(loud) == 0:
        return wav
    start = max(0, int((loud[0] * hop - keep) * sr))
    end = min(len(wav), int((loud[-1] * hop + 0.02 + keep) * sr))
    return wav[start:end]


def drop_trailing_sound(wav: np.ndarray, sr: int, last_end: float) -> np.ndarray:
    """The clip without what sounds after its last word has died away.

    Now and then the model adds a sound after the sentence (a breath, the start of another
    syllable) that runs up to the end of the clip. ``last_end`` is where the last word's
    final sound appears (seconds, from the alignment). If the level falls to silence after
    that and rises again, the clip is cut in that silence; otherwise it is returned as it is."""
    hop = 0.01
    env = rms_envelope(wav, sr, hop)
    lo = max(int(last_end / hop), 0)
    if lo >= len(env) - 1:
        return wav
    quiet = speech_level(env) * 10 ** (QUIET_END_DB / 20)
    below = np.nonzero(env[lo:] <= quiet)[0]
    if len(below) == 0:
        return wav                                         # the last sound itself runs to the end
    cut = lo + int(below[0])
    margin = 0
    while margin < 8 and cut + 1 < len(env) and env[cut + 1] <= quiet:
        cut, margin = cut + 1, margin + 1                  # a little of the silence, never what follows it
    return wav[: int((cut * hop + 0.01) * sr)]


def end_level_db(wav: np.ndarray, sr: int, window: float = 0.03) -> float:
    """How loud the clip's last moment is next to its speech, in dB (speech that died away
    naturally leaves it far below zero)."""
    n = int(window * sr)
    level = speech_level(rms_envelope(wav, sr))
    if level <= 0 or len(wav) < n:
        return -120.0
    tail = float(np.sqrt(np.mean(np.square(wav[-n:], dtype=np.float64))))
    return float(20.0 * np.log10(max(tail, 1e-9) / level))


def ends_abruptly(wav: np.ndarray, sr: int, louder_than: float = ABRUPT_END_DB) -> bool:
    """True when the clip stops while speech is still sounding: the time planned for the
    sentence ran out before its last sound did."""
    return end_level_db(wav, sr) > louder_than


def soften_end(wav: np.ndarray, sr: int, fade: float = 0.04) -> np.ndarray:
    """Fade out a clip that stops while it is still sounding, so that it never ends in a click."""
    n = min(len(wav), int(fade * sr))
    if n < 2 or end_level_db(wav, sr, window=0.01) < STILL_SOUNDING_DB:
        return wav
    out = wav.copy()
    out[-n:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, n)))).astype(out.dtype)
    return out


def fill_edges(wav: np.ndarray, sr: int, room: Room | None = None) -> np.ndarray:
    """Put the clip's background sound under the dead-silent margins at its edges.

    The model starts and ends a sentence with a few hundredths of a second of digital silence.
    Between two sentences that sit in room tone this is a tiny hole in the background."""
    hop = 0.01
    env = rms_envelope(wav, sr, hop)
    if len(env) == 0:
        return wav
    loud = np.nonzero(env >= 0.35 * quiet_threshold(env))[0]
    if len(loud) == 0:
        return wav
    out = wav.copy()
    head, tail = int(loud[0] * hop * sr), int((loud[-1] * hop + 0.02) * sr)
    for lo, hi in ((0, head), (tail, len(wav))):
        if hi - lo < int(0.02 * sr):
            continue
        tone = room_tone(wav, sr, hi - lo, seed=lo, room=room)
        level = float(np.sqrt(np.mean(np.square(tone, dtype=np.float64))))
        if float(np.sqrt(np.mean(np.square(wav[lo:hi], dtype=np.float64)))) < 0.5 * level:
            out[lo:hi] += tone
    return out


def align(tokens: list[Token], words: list[TimedWord]) -> dict[int, int]:
    """Map token index -> transcript word index for the words both sides agree on."""
    hyp = [_norm(w.text) for w in words]
    matcher = difflib.SequenceMatcher(a=[t.norm for t in tokens], b=hyp, autojunk=False)
    mapping: dict[int, int] = {}
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            mapping[block.a + k] = block.b + k
    return mapping


def match_ratio(tokens: list[Token], words: list[TimedWord]) -> float:
    """Share of the text's words found, in order, in the transcript (1.0 = everything said)."""
    if not tokens:
        return 1.0
    return len(align(tokens, words)) / len(tokens)


@dataclass(frozen=True)
class PauseInsert:
    """Silence to add at one punctuation mark: ``samples`` of it at ``position`` of the clip."""

    position: int
    samples: int


def plan_pauses(
    wav: np.ndarray,
    sr: int,
    text: str,
    words: list[TimedWord],
    settings: PauseSettings,
    boundary_slack: float = 0.12,
) -> tuple[list[PauseInsert], dict]:
    """Where the voice paused at a punctuation mark for less than configured, and by how much.

    Only a pause the voice made itself is lengthened: a silence of at least MIN_PAUSE between
    the two words. Where it read on without stopping ("то, что нам нужно"), the speech is
    left as it is. Running speech used to be cut at such marks and a pause put into the cut,
    and it was heard as the voice breaking off: before a real pause a voice dies away (in
    150 ms at the median, measured on 272 pauses of people reading), and only 1% of real
    pauses begin within 25 ms of loud speech. In a 21-minute voiceover made with the cuts,
    37% of the 432 comma pauses did — 161 abrupt stops.

    A pause is looked for only between the two words: from where the last sound of one
    appears to where the first sound of the next does, give or take ``boundary_slack`` (the
    accuracy of the timings: 0.12 s for Whisper's, about 0.02 s for forced alignment). Looking
    further, into the words themselves, finds the short silence before a "к", "т" or "п"
    inside a word, and stretching that gives "рас…сказ" — heard as a stutter.

    Returns the insertions and statistics: punctuation marks in the text, how many were
    located, how many get a longer pause (``extended``, ``added_s`` seconds in total) and how
    many were read without a stop (``fluent``).
    """
    hop = 0.01
    tokens = tokenize(text)
    words = [w for w in words if _norm(w.text)]
    mapping = align(tokens, words)
    env = rms_envelope(wav, sr, hop)
    stats = {"marks": sum(1 for t in tokens if t.pause_kind), "located": 0, "extended": 0, "fluent": 0, "added_s": 0.0}
    inserts: list[PauseInsert] = []
    if len(env) == 0 or not mapping:
        return inserts, stats
    silent = speech_level(env) * 10 ** (ROOM_LOUDEST_DB / 20)       # a pause, not a soft "с" or "ф"

    for ti, token in enumerate(tokens):
        target = settings.for_kind(token.pause_kind)
        wi = mapping.get(ti)
        if target <= 0 or wi is None or wi + 1 >= len(words):
            continue
        stats["located"] += 1
        this, nxt = words[wi], words[wi + 1]
        lo = min(len(env) - 1, max(0, int((this.end - boundary_slack) / hop)))
        hi = min(len(env), max(lo + 1, int((nxt.start + boundary_slack) / hop) + 1))
        run_start, run_len = _longest_quiet_run(env, lo, hi, silent)
        # The pause may be longer than the gap between the timings: count all of it. The
        # silence is added in the part that lies between the words.
        first, last = run_start, run_start + run_len
        while run_len and first > 0 and env[first - 1] < silent:
            first -= 1
        while run_len and last < len(env) and env[last] < silent:
            last += 1
        existing = (last - first) * hop
        if existing < MIN_PAUSE:
            stats["fluent"] += 1                        # no stop here, or only the closure of a "к" or "т"
            continue
        if existing >= target:
            continue
        position = int(((run_start + run_len // 2) * hop + 0.01) * sr)
        inserts.append(PauseInsert(min(len(wav), max(0, position)), int((target - existing) * sr)))
        stats["extended"] += 1
        stats["added_s"] += target - existing
    stats["added_s"] = round(stats["added_s"], 2)
    return inserts, stats


def add_pauses(wav: np.ndarray, sr: int, inserts: list[PauseInsert], room: Room | None = None) -> np.ndarray:
    """The clip with the planned silences in it, filled with the room's own background."""
    if not inserts:
        return wav
    out = wav.astype(np.float32, copy=True)
    for k, insert in enumerate(sorted(inserts, key=lambda i: i.position, reverse=True)):
        tone = room_tone(wav, sr, insert.samples, seed=k, room=room)
        out = np.concatenate([out[: insert.position], tone, out[insert.position :]])
    return out


def inserts_inside_words(
    inserts: list[PauseInsert], spans: list[tuple[float, float]], sr: int, tolerance: float = 0.015
) -> list[PauseInsert]:
    """The insertions that ended up inside a word rather than between two.

    ``spans`` are the words' start and end times in the clip with the pauses already added
    (a fresh alignment). A pause with a piece of a word on either side of it is what a
    listener hears as a stutter."""
    inside: list[PauseInsert] = []
    shift = 0
    for insert in sorted(inserts, key=lambda i: i.position):
        start = (insert.position + shift) / sr
        end = start + insert.samples / sr
        if any(word_start < start - tolerance and word_end > end + tolerance for word_start, word_end in spans):
            inside.append(insert)
        shift += insert.samples
    return inside


def enforce_pauses(
    wav: np.ndarray,
    sr: int,
    text: str,
    words: list[TimedWord],
    settings: PauseSettings,
    boundary_slack: float = 0.12,
    room: Room | None = None,
) -> tuple[np.ndarray, dict]:
    """Lengthen the pauses the voice made after punctuated words to at least the configured
    duration (see ``plan_pauses``). Returns the new waveform and the statistics."""
    inserts, stats = plan_pauses(wav, sr, text, words, settings, boundary_slack)
    return add_pauses(wav, sr, inserts, room), stats


def silence_inside_words(wav: np.ndarray, sr: int, spans: list[tuple[float, float]]) -> float:
    """The longest silence, in seconds, that lies inside one of the words (``spans`` are their
    start and end times from the alignment).

    In real speech the silence before a "к", "т" or "п" inside a word lasts up to about 0.1 s
    (measured on 1259 words of 150 recordings: 0.08 s at the 99th percentile, one word over
    0.15 s). A longer one is a hesitation in the middle of a word."""
    hop = 0.01
    env = rms_envelope(wav, sr, hop)
    if len(env) == 0:
        return 0.0
    quiet = speech_level(env) * 10 ** (ROOM_LOUDEST_DB / 20)
    longest = 0
    for start, end in spans:
        lo, hi = int(start / hop) + 1, min(len(env), int(end / hop) - 1)
        longest = max(longest, _longest_quiet_run(env, lo, hi, quiet)[1] if hi > lo else 0)
    return longest * hop


def measure_pauses(wav: np.ndarray, sr: int, text: str, words: list[TimedWord]) -> list[tuple[str, float]]:
    """(pause kind, actual silence in seconds) for every punctuation mark that can be located."""
    hop = 0.01
    tokens = tokenize(text)
    words = [w for w in words if _norm(w.text)]
    mapping = align(tokens, words)
    env = rms_envelope(wav, sr, hop)
    if len(env) == 0:
        return []
    thr = quiet_threshold(env)
    result = []
    for ti, token in enumerate(tokens):
        wi = mapping.get(ti)
        if not token.pause_kind or wi is None or wi + 1 >= len(words):
            continue
        lo = int(((words[wi].start + words[wi].end) / 2) / hop)
        hi = min(len(env), int(((words[wi + 1].start + words[wi + 1].end) / 2) / hop) + 1)
        result.append((token.pause_kind, _longest_quiet_run(env, lo, hi, thr)[1] * hop))
    return result
