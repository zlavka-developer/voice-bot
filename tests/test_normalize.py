from __future__ import annotations

import re

import pytest

from bot import english
from bot.normalize import normalize, number_to_words, spell_letters, transliterate


@pytest.mark.parametrize(
    ("raw", "spoken"),
    [
        ("15", "пятнадцать"),
        ("2024", "две тысячи двадцать четыре"),
        ("0", "ноль"),
        ("3,5", "три целых пять десятых"),
        ("3.5", "три целых пять десятых"),
        ("007", "ноль ноль семь"),                                  # codes are read digit by digit
    ],
)
def test_numbers(raw: str, spoken: str) -> None:
    assert number_to_words(raw) == spoken


def test_long_digit_strings_are_read_digit_by_digit() -> None:
    assert number_to_words("89161234567890").split()[:3] == ["восемь", "девять", "один"]


def test_letters_and_transliteration() -> None:
    assert spell_letters("USB") == "ю эс би"
    assert spell_letters("M") == "эм"
    assert transliterate("Zelibor") == "зелибор"
    assert transliterate("check") == "чек"
    assert transliterate("yandex") == "яндекс"


@pytest.mark.parametrize(
    ("word", "said"),
    [
        ("iPhone", "айф+он"),                       # settled Russian pronunciations come first
        ("Telegram", "телегр+ам"),
        ("YouTube", "ют+уб"),
        ("make", "мейк"),                           # then the English pronouncing dictionary
        ("phone", "фон"),
        ("people", "п+ипл"),
        ("computer", "комп+ютер"),
        ("station", "ст+ейшн"),
        ("message", "м+эсидж"),
        ("girl", "гёрл"),
        ("about", "аб+аут"),
        ("show", "шоу"),
        ("think", "синк"),
        ("york", "йорк"),
        ("qwertov", None),                          # not an English word
    ],
)
def test_english_words_are_written_by_sound(word: str, said: str | None) -> None:
    assert english.say(word) == said


def test_every_known_word_has_one_stress_at_most() -> None:
    for word, said in english.KNOWN.items():
        assert re.fullmatch(r"[а-яё+ -]+", said), word
        for part in said.replace("-", " ").split():
            vowels = sum(ch in "аеёиоуыэюя" for ch in part)
            assert part.count("+") <= 1 and not part.endswith("+"), (word, part)
            if "+" in part:
                assert vowels >= 2 and part[part.index("+") + 1] in "аеёиоуыэюя", (word, part)


@pytest.mark.parametrize(
    ("raw", "spoken"),
    [
        ("Седьмая глава Edexcel M1.", "Седьмая глава +эдэксэл эм один."),
        ("Скидка 15% на USB-кабель", "Скидка пятнадцать процентов на ю эс би-кабель"),
        ("Дом № 7", "Дом номер семь"),
        ("2 + 2 = 4", "два плюс два равно четыре"),
        ("Цена $100", "Цена сто долларов"),
        ("Tom & Jerry", "том и дж+ери"),
        ("Я купила новый iPhone и открыла Telegram.", "Я купила новый айф+он и открыла телегр+ам."),
        ("iPhone 15 Pro Max", "айф+он пятнадцать про макс"),
        ("Wi-Fi и Coca-Cola", "вай-фай и кока-к+ола"),
        ("Это McDonald's, а не KFC.", "Это макд+ональдс, а не кей эф си."),
        ("PowerPoint, iWatch, HDMI", "пауэрп+оинт, айвач, эйч ди эм ай"),
        ("IT и AI, но it's OK", "ай ти и эй ай, но итс ок+ей"),
        ("Black Friday: New collection", "блэк фр+айдей: нью кол+экшн"),
        ("MP3, 4K, 5G", "эм пи три, четыре кей, пять джи"),
        ("HTML и CSS", "эйч ти эм эл и си эс эс"),
        ("В 9 классе 30 учеников.", "В девять классе тридцать учеников."),
    ],
)
def test_normalize(raw: str, spoken: str) -> None:
    assert normalize(raw) == spoken


def test_result_has_no_digits_or_latin() -> None:
    out = normalize("Windows 11, версия 23H2: 4.5 GB RAM, Wi-Fi 6E и 100% заряд — код A1B2.")
    assert not re.search(r"[A-Za-z0-9%№&$]", out), out


def test_stress_hints_and_plain_russian_pass_through() -> None:
    assert normalize("Он закрыл з+амок, а не зам+ок.") == "Он закрыл з+амок, а не зам+ок."
    assert normalize("Привет!  Как   дела?") == "Привет! Как дела?"
    assert normalize("") == ""
