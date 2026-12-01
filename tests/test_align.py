from __future__ import annotations

import numpy as np

from bot.align import acoustic_check, align_words, ctc_align, letters_only

VOCAB = {"<pad>": 0, "|": 1, "а": 2, "б": 3, "в": 4, "д": 5, "е": 6, "о": 7}


def emissions(sequence: list[tuple[str, int]]) -> np.ndarray:
    """Fake acoustic model output: (symbol, number of frames); "_" is blank."""
    rows = []
    for symbol, frames in sequence:
        row = np.full(len(VOCAB), -8.0)
        row[VOCAB["<pad>" if symbol == "_" else symbol]] = -0.01
        rows += [row] * frames
    return np.array(rows)


def test_tokens_land_on_their_frames() -> None:
    lp = emissions([("_", 3), ("а", 2), ("_", 4), ("б", 1), ("б", 1), ("_", 2), ("а", 3), ("_", 2)])
    spans = ctc_align(lp, [VOCAB["а"], VOCAB["б"], VOCAB["а"]])
    assert spans == [(3, 5), (9, 11), (13, 16)]


def test_repeated_letters_need_a_blank_between_them() -> None:
    lp = emissions([("а", 2), ("_", 1), ("а", 2)])
    assert ctc_align(lp, [VOCAB["а"], VOCAB["а"]]) == [(0, 2), (3, 5)]


def test_too_short_audio() -> None:
    lp = emissions([("а", 1), ("б", 1)])
    assert ctc_align(lp, [VOCAB["а"], VOCAB["б"], VOCAB["а"]]) is None
    assert ctc_align(lp, []) is None


def test_word_times() -> None:
    # "вода" (0.2-0.5 s) ... pause ... "да" (0.9-1.1 s); 10 frames per second for easy numbers
    lp = emissions([("_", 2), ("в", 1), ("о", 1), ("д", 1), ("а", 1), ("_", 1), ("|", 1), ("_", 1),
                    ("д", 1), ("а", 1), ("_", 1)])
    words = align_words(lp, VOCAB, "Вода, да!", seconds=1.2)
    assert [w[0] for w in words] == ["Вода,", "да!"]
    (_, s1, e1, score1), (_, s2, e2, score2) = words
    assert (round(s1, 2), round(e1, 2)) == (0.2, 0.6) and (round(s2, 2), round(e2, 2)) == (0.9, 1.1)
    assert score1 > -0.1 and score2 > -0.1                          # every letter is clearly there


def test_words_without_known_letters_are_skipped() -> None:
    lp = emissions([("в", 1), ("о", 1), ("д", 1), ("а", 1)])
    words = align_words(lp, VOCAB, "— вода 123", seconds=0.4)
    assert [w[0] for w in words] == ["вода"]
    assert align_words(lp, VOCAB, "123 — !", seconds=0.4) == []


def test_yo_is_spelled_as_e() -> None:
    assert letters_only("Ёда", VOCAB) == "еда"


def test_missing_word_gets_a_bad_score() -> None:
    # the audio says only "вода"; the text also expects "беда" in the middle of nowhere
    lp = emissions([("_", 2), ("в", 1), ("о", 1), ("д", 1), ("а", 1), ("_", 6)])
    words = align_words(lp, VOCAB, "вода беда", seconds=1.2)
    scores = {w: score for w, _, _, score in words}
    assert scores["вода"] > -0.1 and scores["беда"] < -2.0
    check = acoustic_check(words)
    assert not check["ok"] and check["worst"] < -2.0


def test_acoustic_check_rules() -> None:
    clean = [("Привет,", 0.0, 0.4, -0.01), ("это", 0.5, 0.7, -0.2), ("проверка", 0.8, 1.4, -0.6)]
    assert acoustic_check(clean)["ok"]
    assert not acoustic_check([("это", 0.0, 0.2, 0.0), ("второй", 0.3, 0.7, -4.3), ("абзац", 0.8, 1.2, 0.0)])["ok"]    # garbled word
    assert acoustic_check([("а", 0.0, 0.05, -5.0), ("это", 0.1, 0.3, 0.0), ("вещи", 0.4, 0.8, -0.1)])["ok"]            # a swallowed "а" is fine
    assert not acoustic_check(None)["ok"]
    assert acoustic_check([])["ok"]
