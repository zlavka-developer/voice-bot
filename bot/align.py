"""Find exactly when each word is spoken (forced alignment).

A CTC acoustic model gives, for every 20 ms of audio, the probability of each letter. Since
the text is known, the best way to lay its letters along the audio is found with dynamic
programming (Viterbi). The result is accurate to a few hundredths of a second — enough to
insert a pause exactly between two words. (Whisper's own word timings are too coarse for
that: a cut made by them can land inside a word.)

Pure numpy, so it is unit-tested without any model.
"""

from __future__ import annotations

import re

import numpy as np

WORD_DELIMITER = "|"
# Found on generated clips: clean words score about 0 ... -0.8, a garbled or skipped word -4 ... -13.
WORST_WORD_SCORE = -2.0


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


def align_words(
    log_probs: np.ndarray, vocab: dict[str, int], text: str, seconds: float, blank: int = 0
) -> list[tuple[str, float, float, float]] | None:
    """(word, start, end, score) for every word of ``text`` that has letters the model knows.

    ``start`` is where the word's first sound appears and ``end`` where its last one does (in
    seconds); the true boundary between two words lies between one word's ``end`` and the next
    one's ``start``. ``score`` says how clearly the word's letters are heard: about 0 for a
    clean word, strongly negative (below -2) when the word is garbled or missing.
    """
    raw_words = [w for w in re.split(r"\s+", text) if letters_only(w, vocab)]
    if not raw_words:
        return []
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


def acoustic_check(words: list[tuple[str, float, float, float]] | None) -> dict:
    """Judge a generated clip by how clearly each expected word is heard.

    ``worst`` is the lowest word score; ``ok`` is False when a word is garbled or missing.
    (``first`` / ``last`` — the scores of the edge words — are reported for the log only: a
    slightly damaged first sound does not move them reliably, so edges are judged by the
    speech recogniser instead.)
    """
    if words is None:
        return {"worst": -99.0, "first": -99.0, "last": -99.0, "ok": False}
    if not words:
        return {"worst": 0.0, "first": 0.0, "last": 0.0, "ok": True}
    judged = [score for word, _, _, score in words if sum(ch.isalpha() for ch in word) >= 2]
    edges = [score for word, _, _, score in words if sum(ch.isalpha() for ch in word) >= 3]
    worst = min(judged) if judged else 0.0
    first, last = (edges[0], edges[-1]) if edges else (0.0, 0.0)
    ok = worst >= WORST_WORD_SCORE
    return {"worst": round(worst, 2), "first": round(first, 2), "last": round(last, 2), "ok": ok}
