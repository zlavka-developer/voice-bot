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
        ("007", "ноль-ноль-семь"),                                  # codes are read digit by digit
    ],
)
def test_numbers(raw: str, spoken: str) -> None:
    assert number_to_words(raw) == spoken


def test_long_digit_strings_are_read_digit_by_digit() -> None:
    assert number_to_words("89161234567890").split("-")[:3] == ["восемь", "девять", "один"]


@pytest.mark.parametrize(
    ("raw", "spoken"),
    [
        # rows of a table are dictated digit by digit; with hyphens the voice does not drop a repeated word
        ("0 0 — 0, 0 1 — 0, 1 1 — 1.", "ноль-ноль — ноль, ноль-один — ноль, один-один — один."),
        ("И 1 2 3 4 5.", "И один-два-три-четыре-пять."),
        ("000, 001, 010 и так до 111.", "ноль-ноль-ноль, ноль-ноль-один, ноль-один-ноль и так до один-один-один."),
        ("Всего 111 вариантов и 10 строк.", "Всего сто одиннадцать вариантов и десять строк."),
        ("0,5 и 1,25, а ещё 3 4 раза", "ноль целых пять десятых и одна целая двадцать пять сотых, а ещё три-четыре раза"),
        ("В 9 классе 30 учеников.", "В девять классе тридцать учеников."),
    ],
)
def test_rows_of_digits(raw: str, spoken: str) -> None:
    assert normalize(raw) == spoken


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
        # words of logic are words even in capitals, not letters to spell out
        ("NAND — это AND, а потом NOT.", "нэнд — это энд, а потом нот."),
        ("NOR — это OR, а потом NOT; XOR — исключающее ИЛИ.", "нор — это ор, а потом нот; ксор — исключающее ИЛИ."),
        ("Первый гейт: P = A OR B.", "Первый гейт: пи равно эй ор би."),
        ("USB и TV", "ю эс би и ти ви"),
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


@pytest.mark.parametrize(
    ("raw", "spoken"),
    [
        ("каждая ±0,05 см.", "каждая плюс-минус ноль целых пять сотых сантиметра."),
        ("Удлинение = 6,2 ± 0,1 см.", "Удлинение равно шесть целых две десятых плюс-минус ноль целых одна десятая сантиметра."),
        ("g = 4π²L/T²", "джи равно четыре пи в квадрате эл делить на ти в квадрате"),
        ("Ребро 2 см (это 5%). Объём L³.", "Ребро два сантиметра (это пять процентов). Объём эл в кубе."),
        ("3 × 5% = 15%", "три умножить на пять процентов равно пятнадцать процентов"),
        ("√L — это L в степени ½.", "корень из эл — это эл в степени одна вторая."),
        ("0,005 / 0,5 = 1%", "ноль целых пять тысячных делить на ноль целых пять десятых равно один процент"),
        ("Δx ≈ 2,5%", "дельта экс примерно две целых пять десятых процента"),
        ("9,26 − 6,86 = 2,4", "девять целых двадцать шесть сотых минус шесть целых восемьдесят шесть сотых равно две целых четыре десятых"),
        ("Получаем 9,75 м/с²", "Получаем девять целых семьдесят пять сотых метра в секунду в квадрате"),
        ("Период 1,80 с, потом 21 с и 22 с.", "Период одна целая восемь десятых секунды, потом двадцать одна секунда и двадцать две секунды."),
        ("Скорость 60 км/ч, мороз −5 °C.", "Скорость шестьдесят километров в час, мороз минус пять градусов Цельсия."),
        ("R = 10 Ом, U = 5 В", "ар равно десять ом, ю равно пять вольт"),
        ("x^2 + y^2", "экс в квадрате плюс уай в квадрате"),
    ],
)
def test_formulas_units_and_symbols(raw: str, spoken: str) -> None:
    assert normalize(raw) == spoken


@pytest.mark.parametrize(
    "text",
    ["Я пришёл с другом в 5 часов.", "В 2024 г. всё изменилось.", "и/или", "туда-сюда", "ПП-16", "мм, вкусно"],
)
def test_ordinary_text_keeps_its_letters(text: str) -> None:
    said = normalize(text)
    assert "секунд" not in said and "метр" not in said and "грамм" not in said and "минус" not in said


def test_unit_agreement() -> None:
    from bot.units import UNITS, plural

    metre = UNITS["м"][0]
    assert [plural(n, metre) for n in ("1", "2", "5", "11", "21", "22", "25", "111", "2,5", "0,1")] == [
        "метр", "метра", "метров", "метров", "метр", "метра", "метров", "метров", "метра", "метра"]
