"""Find exactly when each word is spoken (forced alignment).

A CTC acoustic model gives, for every 20 ms of audio, the probability of each letter. Since
the text is known, the best way to lay its letters along the audio is found with dynamic
programming (Viterbi). The result is accurate to a few hundredths of a second — enough to
insert a pause exactly between two words. (Whisper's own word timings are too coarse for
that: a cut made by them can land inside a word.)

Pure numpy, so it is unit-tested without any model.
"""

from __future__ import annotations

import difflib
import re

import numpy as np

WORD_DELIMITER = "|"
# Found on generated clips: clean words score about 0 ... -0.8, a garbled or skipped word -4 ... -13.
WORST_WORD_SCORE = -2.0
# Measured on 150 recordings of people reading a known text: 99% of the letters are heard (the
# median; 79% in the worst one), a run of letters that are not in the text is never longer than
# two, and the ends match in all of them. A word of four or more letters said twice was noticed
# in 18 of 18 takes.
SHORT_WORD_WEIGHT = {2: 0.5, 3: 0.75}     # how much the score of a two- and three-letter word counts
MIN_LETTER_RATIO = 0.7       # share of the text's letters that must be heard
MAX_EXTRA_LETTERS = 2        # a longer run of letters that are not in the text is a repeated or added word
EDGE_LETTERS = 4             # how far from the edge of the clip the first and last matching letters may be


def ctc_align(log_probs: np.ndarray, tokens: list[int], blank: int = 0) -> list[tuple[int, int]] | None:
    """Viterbi alignment of ``tokens`` to frames. Returns (first_frame, last_frame + 1) for
    every token, or None when the audio is too short for the text."""
    n_frames, n_tokens = log_probs.shape[0], len(tokens)
    if n_tokens == 0 or n_frames < n_tokens:
        return None
    ext = np.full(2 * n_tokens + 1, blank, dtype=np.int64)       # blank, t1, blank, t2, ... blank
    ext[1::2] = tokens
    n_states = len(ext)
    can_skip = np.zeros(n_states, dtype=bool)                    # jump over a blank between different tokens
    can_skip[3::2] = ext[3::2] != ext[1:-2:2]
    neg = -1e30
    score = np.full(n_states, neg)
    score[0] = log_probs[0, blank]
    score[1] = log_probs[0, ext[1]]
    back = np.zeros((n_frames, n_states), dtype=np.int8)
    for t in range(1, n_frames):
        stay = score
        step = np.concatenate(([neg], score[:-1]))
        skip = np.where(can_skip, np.concatenate(([neg, neg], score[:-2])), neg)
        choices = np.stack([stay, step, skip])
        best = choices.argmax(axis=0)
        back[t] = best
        score = choices[best, np.arange(n_states)] + log_probs[t, ext]
    state = n_states - 1 if score[-1] >= score[-2] else n_states - 2
    if score[state] <= neg / 2:
        return None
    first = np.full(n_tokens, -1, dtype=np.int64)
    last = np.full(n_tokens, -1, dtype=np.int64)
    for t in range(n_frames - 1, -1, -1):
        if state % 2 == 1:
            k = state // 2
            first[k] = t
            if last[k] < 0:
                last[k] = t
        state -= int(back[t, state])
    if (first < 0).any():
        return None
    return [(int(a), int(b) + 1) for a, b in zip(first, last)]


def letters_only(word: str, vocab: dict[str, int]) -> str:
    """The word as the acoustic model spells it: lower case, "ё" -> "е", only known letters."""
    word = word.lower().replace("ё", "е") if "ё" not in vocab else word.lower()
    return "".join(ch for ch in word if ch in vocab and ch != WORD_DELIMITER)


def _spell(text: str, vocab: dict[str, int]) -> tuple[list[str], list[int], list[int]]:
    """The words of ``text`` the model can spell, their letters as tokens (with word delimiters
    between the words) and, for every token, the index of its word (-1 for a delimiter)."""
    raw_words = [w for w in re.split(r"\s+", text) if letters_only(w, vocab)]
    tokens: list[int] = []
    owner: list[int] = []
    delimiter = vocab.get(WORD_DELIMITER)
    for index, word in enumerate(raw_words):
        if index and delimiter is not None:
            tokens.append(delimiter)
            owner.append(-1)
        for ch in letters_only(word, vocab):
            tokens.append(vocab[ch])
            owner.append(index)
    return raw_words, tokens, owner


def last_sound_score(log_probs: np.ndarray, vocab: dict[str, int], text: str, blank: int = 0) -> float:
    """How clearly the very last sound of ``text`` is heard: about 0 when it is there, strongly
    negative when the clip stops before it. (A word's own score is the mean over its letters,
    so one missing sound at the end of a long word hardly moves it.)"""
    _, tokens, _ = _spell(text, vocab)
    spans = ctc_align(log_probs, tokens, blank) if tokens else None
    if not spans:
        return 0.0
    first, last = spans[-1]
    return float(log_probs[first:last, tokens[-1]].max())


def align_words(
    log_probs: np.ndarray, vocab: dict[str, int], text: str, seconds: float, blank: int = 0
) -> list[tuple[str, float, float, float]] | None:
    """(word, start, end, score) for every word of ``text`` that has letters the model knows.

    ``start`` is where the word's first sound appears and ``end`` where its last one does (in
    seconds); the true boundary between two words lies between one word's ``end`` and the next
    one's ``start``. ``score`` says how clearly the word's letters are heard: about 0 for a
    clean word, strongly negative (below -2) when the word is garbled or missing.
    """
    raw_words, tokens, owner = _spell(text, vocab)
    if not raw_words:
        return []
    spans = ctc_align(log_probs, tokens, blank)
    if spans is None:
        return None
    frame = seconds / log_probs.shape[0]
    result = []
    for index, word in enumerate(raw_words):
        mine = [(span, token) for span, token, who in zip(spans, tokens, owner) if who == index]
        score = float(np.mean([log_probs[a:b, token].max() for (a, b), token in mine]))
        result.append((word, mine[0][0][0] * frame, mine[-1][0][1] * frame, score))
    return result


def heard_letters(log_probs: np.ndarray, vocab: dict[str, int], blank: int = 0) -> str:
    """What the acoustic model hears, letter by letter, with nothing forced on it and no
    dictionary to tidy it up: the likeliest letter of every frame, repeats merged."""
    letters = {index: letter for letter, index in vocab.items()}
    out: list[str] = []
    previous = blank
    for index in log_probs.argmax(axis=1):
        index = int(index)
        if index != blank and index != previous:
            out.append(" " if letters.get(index) == WORD_DELIMITER else letters.get(index, ""))
        previous = index
    return "".join(ch for ch in out if ch == " " or (len(ch) == 1 and ch.isalpha())).strip()


def letter_check(text: str, heard: str, vocab: dict[str, int]) -> dict:
    """Compare what should have been said with the letters that were heard.

    A speech recogniser writes "NND" for "нэнд" and "0,0,1" for "ноль ноль один": it spells,
    and its spelling says little about the sound. Here both sides are plain sounds in Russian
    letters, so only real differences are left:

    ``ratio``  share of the text's letters that were heard, in order;
    ``extra``  the longest run of letters heard in addition (a repeated word or syllable);
    ``first`` / ``last``  whether the clip begins and ends as the text does.
    """
    want = "".join(letters_only(word, vocab) for word in re.split(r"\s+", text))
    got = "".join(letters_only(word, vocab) for word in heard.split())
    if not want:
        return {"ratio": 1.0, "first": True, "last": True, "extra": 0, "ok": True}
    matcher = difflib.SequenceMatcher(a=want, b=got, autojunk=False)
    blocks = [block for block in matcher.get_matching_blocks() if block.size]
    matched = sum(block.size for block in blocks)
    extra = 0
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op in ("insert", "replace"):
            extra = max(extra, (b1 - b0) - (a1 - a0))
    # An edge is in place when the first (last) letters that match are near the edge on both sides.
    first = bool(blocks) and blocks[0].a <= EDGE_LETTERS and blocks[0].b <= EDGE_LETTERS
    last = bool(blocks) and (
        len(want) - (blocks[-1].a + blocks[-1].size) <= EDGE_LETTERS
        and len(got) - (blocks[-1].b + blocks[-1].size) <= EDGE_LETTERS
    )
    ratio = matched / len(want)
    ok = ratio >= MIN_LETTER_RATIO and extra <= MAX_EXTRA_LETTERS and first and last
    return {"ratio": round(ratio, 2), "first": first, "last": last, "extra": extra, "ok": ok}


def acoustic_check(words: list[tuple[str, float, float, float]] | None) -> dict:
    """Judge a generated clip by how clearly each expected word is heard.

    ``worst`` is the lowest word score; ``ok`` is False when a word is garbled or missing.
    ``first`` / ``last`` are the scores of the edge words.
    """
    if words is None:
        return {"worst": -99.0, "first": -99.0, "last": -99.0, "ok": False, "word": ""}
    if not words:
        return {"worst": 0.0, "first": 0.0, "last": 0.0, "ok": True, "word": ""}
    # A word's score is the mean over its letters, so in a short word one letter decides it —
    # and in "ор", "эй", "пи" (English said in Russian letters) that letter is often only spelt
    # another way by the model ("ар", "ей"). A short word counts in proportion to its length:
    # it is rejected when it is missing, not when one letter of it is in doubt.
    judged = [
        (score * SHORT_WORD_WEIGHT.get(sum(ch.isalpha() for ch in word), 1.0), word)
        for word, _, _, score in words if sum(ch.isalpha() for ch in word) >= 2
    ]
    edges = [score for word, _, _, score in words if sum(ch.isalpha() for ch in word) >= 3]
    worst, word = min(judged) if judged else (0.0, "")
    first, last = (edges[0], edges[-1]) if edges else (0.0, 0.0)
    ok = worst >= WORST_WORD_SCORE
    # ``word`` — the least clear one — is for the log: it shows what the model cannot say.
    return {"worst": round(worst, 2), "first": round(first, 2), "last": round(last, 2), "ok": ok,
            "word": word.strip(".,:;!?…—–\"«»()") if not ok else ""}
