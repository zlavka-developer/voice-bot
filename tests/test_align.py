from __future__ import annotations

import numpy as np

from bot.align import acoustic_check, align_words, ctc_align, heard_letters, last_sound_score, letter_check, letters_only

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
    # the least clear word is named, so that the log shows what the model cannot say
    assert acoustic_check([("это", 0.0, 0.2, 0.0), ("«нэнд»,", 0.3, 0.7, -9.1), ("абзац", 0.8, 1.2, -3.0)])["word"] == "нэнд"
    assert acoustic_check(clean)["word"] == ""
    # "ор", "эй", "пи": one letter in doubt does not make a short word garbled; a missing one does
    assert acoustic_check([("гейт:", 0.0, 0.3, 0.0), ("ор", 0.4, 0.5, -6.3), ("би.", 0.6, 0.8, -0.1)])["worst"] == -3.15
    assert acoustic_check([("гейт:", 0.0, 0.3, 0.0), ("ор", 0.4, 0.5, -13.0), ("би.", 0.6, 0.8, -0.1)])["worst"] < -4.0


# --------------------------------------------------------------------------- what is heard, by sound


def spoken(text: str, vocab: dict[str, int], frames_per_letter: int = 2) -> np.ndarray:
    """Log-probabilities of a clip in which ``text`` is said clearly (words separated by "|")."""
    blank, rows = vocab["<pad>"], []
    for index, word in enumerate(text.split()):
        if index:
            rows += [vocab["|"]] * frames_per_letter
        for ch in word:
            rows += [vocab[ch]] * frames_per_letter + [blank]
    log_probs = np.full((len(rows), len(vocab)), -20.0)
    log_probs[np.arange(len(rows)), rows] = -0.01
    return log_probs


RU = {ch: i for i, ch in enumerate(["<pad>", "|", *"абвгдежзийклмнопрстуфхцчшщъыьэюя"])}


def test_letters_are_heard_as_they_sound() -> None:
    assert heard_letters(spoken("все результаты сдвинуты", RU), RU) == "все результаты сдвинуты"
    assert heard_letters(spoken("масса", RU), RU) == "масса"          # a double letter is two sounds, not one
    assert heard_letters(np.full((5, len(RU)), -20.0), RU) == ""


def test_clean_take_passes_the_letter_check() -> None:
    text = "Все результаты сдвинуты в одну сторону."
    result = letter_check(text, "все результаты сдвинуты в одну сторону", RU)
    assert result == {"ratio": 1.0, "first": True, "last": True, "extra": 0, "ok": True}
    # the sounds matter, not the spelling: a slip of a letter or two is how the model hears people too
    assert letter_check(text, "все результаты здвинуты в адну сторону", RU)["ok"]
    assert letter_check("строго пояснила продавщица", "строго пояснила продавщиться", RU)["ok"]


def test_word_said_twice_is_noticed() -> None:
    text = "Все результаты сдвинуты в одну сторону."
    repeated = letter_check(text, "все все результаты сдвинуты в одну сторону", RU)
    assert repeated["extra"] == 3 and not repeated["ok"]
    assert not letter_check(text, "все результаты результаты сдвинуты в одну сторону", RU)["ok"]
    assert not letter_check(text, "все результаты сдвинуты в одну сторону и еще", RU)["ok"]      # something added at the end


def test_missing_or_cut_off_words_are_noticed() -> None:
    text = "Абсолютные погрешности складываются: ноль и один."
    assert not letter_check(text, "абсолютные погрешности складываются ноль", RU)["last"]       # the end is missing
    assert not letter_check(text, "погрешности складываются ноль и один", RU)["first"]          # the beginning is
    assert not letter_check(text, "совсем другие слова здесь", RU)["ok"]
    assert not letter_check(text, "", RU)["ok"]


def test_terms_and_digits_are_compared_by_sound() -> None:
    # A recogniser writes "NAND это NND, а потом нот" and "0,0,0,1": the bot said it right both times.
    assert letter_check("нэнд — это энд, а потом нот.", "нэнд это энд а потом нот", RU)["ok"]
    assert letter_check("ноль ноль ноль, ноль один ноль", "ноль ноль ноль ноль один ноль", RU)["ok"]
    assert letter_check("", "что угодно", RU)["ok"]                    # nothing to say: nothing to check


def test_last_sound_is_scored_on_its_own() -> None:
    whole = spoken("по порядку", RU)
    assert last_sound_score(whole, RU, "по порядку.", RU["<pad>"]) > -0.1
    # the clip stops before the final "у": the word as a whole still scores well, its last sound does not
    cut_short = whole[:-3]
    words = align_words(cut_short, RU, "по порядку.", 1.0, blank=RU["<pad>"])
    assert words is not None and words[-1][3] > -4.0
    assert last_sound_score(cut_short, RU, "по порядку.", RU["<pad>"]) < -8.0
    assert last_sound_score(whole, RU, "...", RU["<pad>"]) == 0.0          # nothing to say: nothing to miss
