"""Choose the best part of a recording to use as the voice-cloning reference.

Pure Python (no model imports) so it can be unit-tested. Input is the word-level transcript
of the recording; output is the window of words that is most likely clean, fluent speech of
a comfortable length for the cloning model.
"""

from __future__ import annotations

from dataclasses import dataclass

SENTENCE_END = ".!?…"
PHRASE_END = SENTENCE_END + ",;:"


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str          # as produced by Whisper: usually with a leading space
    prob: float = 1.0


def window_text(words: list[Word], i: int, j: int) -> str:
    return " ".join("".join(w.text for w in words[i : j + 1]).split())


def _score(words: list[Word], i: int, j: int, target: float) -> float:
    span = words[i : j + 1]
    dur = span[-1].end - span[0].start
    score = sum(w.prob for w in span) / len(span)
    score -= 0.03 * abs(dur - target)
    gaps = [b.start - a.end for a, b in zip(span, span[1:])]
    if gaps and max(gaps) > 1.5:          # long silence or music in the middle
        score -= 0.5
    # Natural pauses at commas and full stops are welcome (the clone copies the pacing of the
    # reference); only long hesitations count against a window.
    score -= 0.15 * sum(g for g in gaps if g > 0.9)
    chars = sum(len(w.text.strip()) for w in span)
    if chars / max(dur, 0.1) < 6:          # too few words for the time: music, noise, hallucination
        score -= 0.4
    if span[-1].text.strip()[-1:] in SENTENCE_END:
        score += 0.03
    return score


def pick_reference_window(
    words: list[Word],
    *,
    min_len: float = 6.0,
    target: float = 11.0,
    max_len: float = 15.0,
) -> tuple[int, int] | None:
    """Return (first, last) word indices of the best reference window, or None if no speech."""
    words = [w for w in words if w.text.strip()]
    if not words:
        return None
    last = len(words) - 1
    if words[last].end - words[0].start <= max_len:
        return 0, last

    def is_start(i: int) -> bool:
        if i == 0:
            return True
        prev = words[i - 1]
        return words[i].start - prev.end >= 0.25 or prev.text.strip()[-1:] in SENTENCE_END

    def is_end(j: int) -> bool:
        if j == last:
            return True
        return words[j + 1].start - words[j].end >= 0.2 or words[j].text.strip()[-1:] in PHRASE_END

    best: tuple[float, int, int] | None = None
    for strict in (True, False):           # first try natural phrase boundaries, then anything
        for i in range(len(words)):
            if strict and not is_start(i):
                continue
            for j in range(i, len(words)):
                dur = words[j].end - words[i].start
                if dur > max_len:
                    break
                if dur < min_len or (strict and not is_end(j)):
                    continue
                s = _score(words, i, j, target)
                if best is None or s > best[0]:
                    best = (s, i, j)
        if best is not None:
            return best[1], best[2]
    # A single "word" longer than max_len (should not happen): just take the beginning.
    return 0, 0
