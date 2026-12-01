"""Formulas, units and maths symbols said in words, with Russian number agreement.

The voice model has only seen plain Russian words; "±0,05 см", "4π²L/T²" or "9,8 м/с²" make
it stumble, repeat syllables or mumble. Here they become "плюс-минус ноль целых пять сотых
сантиметра", "четыре пи в квадрате эл делить на ти в квадрате", "девять целых восемь
десятых метра в секунду в квадрате".

Units are only recognised right after a number, so "с" (with), "м" or "В" (in) in ordinary
text stay as they are.
"""

from __future__ import annotations

import re
from typing import Callable

# abbreviation -> (one, two-four, five and more), feminine?
UNITS: dict[str, tuple[tuple[str, str, str], bool]] = {
    "мм": (("миллиметр", "миллиметра", "миллиметров"), False),
    "см": (("сантиметр", "сантиметра", "сантиметров"), False),
    "дм": (("дециметр", "дециметра", "дециметров"), False),
    "км": (("километр", "километра", "километров"), False),
    "м": (("метр", "метра", "метров"), False),
    "мкм": (("микрометр", "микрометра", "микрометров"), False),
    "нм": (("нанометр", "нанометра", "нанометров"), False),
    "мг": (("миллиграмм", "миллиграмма", "миллиграммов"), False),
    "кг": (("килограмм", "килограмма", "килограммов"), False),
    "г": (("грамм", "грамма", "граммов"), False),
    "т": (("тонна", "тонны", "тонн"), True),
    "мс": (("миллисекунда", "миллисекунды", "миллисекунд"), True),
    "с": (("секунда", "секунды", "секунд"), True),
    "сек": (("секунда", "секунды", "секунд"), True),
    "мин": (("минута", "минуты", "минут"), True),
    "ч": (("час", "часа", "часов"), False),
    "мл": (("миллилитр", "миллилитра", "миллилитров"), False),
    "л": (("литр", "литра", "литров"), False),
    "Н": (("ньютон", "ньютона", "ньютонов"), False),
    "кН": (("килоньютон", "килоньютона", "килоньютонов"), False),
    "Дж": (("джоуль", "джоуля", "джоулей"), False),
    "кДж": (("килоджоуль", "килоджоуля", "килоджоулей"), False),
    "Вт": (("ватт", "ватта", "ватт"), False),
    "кВт": (("киловатт", "киловатта", "киловатт"), False),
    "В": (("вольт", "вольта", "вольт"), False),
    "мА": (("миллиампер", "миллиампера", "миллиампер"), False),
    "Ом": (("ом", "ома", "ом"), False),
    "Па": (("паскаль", "паскаля", "паскалей"), False),
    "кПа": (("килопаскаль", "килопаскаля", "килопаскалей"), False),
    "Гц": (("герц", "герца", "герц"), False),
    "кГц": (("килогерц", "килогерца", "килогерц"), False),
    "°C": (("градус Цельсия", "градуса Цельсия", "градусов Цельсия"), False),
    "°С": (("градус Цельсия", "градуса Цельсия", "градусов Цельсия"), False),
    "°": (("градус", "градуса", "градусов"), False),
    "%": (("процент", "процента", "процентов"), False),
}
# "м/с²" and the like: the first unit agrees with the number, the rest is fixed
PER = {"с": "в секунду", "ч": "в час", "мин": "в минуту", "с²": "в секунду в квадрате", "с2": "в секунду в квадрате"}

_NUM = r"\d+(?:[.,]\d+)?"
_unit_alt = "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True))
_per_alt = "|".join(re.escape(u) for u in sorted(PER, key=len, reverse=True))
UNIT_AFTER_NUMBER = re.compile(
    rf"(?P<num>{_NUM})\s*(?P<unit>{_unit_alt})(?:/(?P<per>{_per_alt}))?(?P<sq>[²³])?(?![A-Za-zА-Яа-яЁё0-9])"
)

SUPERSCRIPT = {"²": " в квадрате", "³": " в кубе"}
GREEK = {
    "π": "пи", "Δ": "дельта", "δ": "дельта", "λ": "лямбда", "α": "альфа", "β": "бета", "γ": "гамма",
    "θ": "тэта", "ω": "омега", "μ": "мю", "σ": "сигма", "ρ": "ро", "Ω": "ом", "φ": "фи", "ε": "эпсилон",
    "η": "эта", "τ": "тау", "ν": "ню",
}
FRACTIONS = {"½": "одна вторая", "⅓": "одна третья", "⅔": "две третьих", "¼": "одна четвёртая", "¾": "три четвёртых"}

SYMBOLS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\s*±\s*"), " плюс-минус "),
    (re.compile(r"\s*\+/?-\s*(?=\d)"), " плюс-минус "),
    (re.compile(r"\s*[×✕]\s*"), " умножить на "),
    (re.compile(r"(?<=[\dA-Za-zπ²³)])\s*[·∙]\s*(?=[\dA-Za-zπ(])"), " умножить на "),
    (re.compile(r"\s*÷\s*"), " разделить на "),
    (re.compile(r"(?<=[\dA-Za-zπ²³)])\s*/\s*(?=[\dA-Za-zπ(√])"), " делить на "),
    (re.compile(r"\s*≈\s*"), " примерно "),
    (re.compile(r"\s*≠\s*"), " не равно "),
    (re.compile(r"\s*≤\s*"), " меньше или равно "),
    (re.compile(r"\s*≥\s*"), " больше или равно "),
    (re.compile(r"(?<=\d)\s*<\s*(?=\d)"), " меньше "),
    (re.compile(r"(?<=\d)\s*>\s*(?=\d)"), " больше "),
    (re.compile(r"(?<=[\dA-Za-zπ²³)])\s+[−–-]\s+(?=[\dA-Za-zπ(])"), " минус "),
    (re.compile(r"(?<=[\dA-Za-zπ²³)])\s*−\s*(?=[\dA-Za-zπ(])"), " минус "),
    (re.compile(r"(?<![\w])[−](?=\d)"), "минус "),
    (re.compile(r"\^\s*2(?!\d)"), " в квадрате"),
    (re.compile(r"\^\s*3(?!\d)"), " в кубе"),
    (re.compile(r"\^\s*(\d+)"), r" в степени \1"),
    (re.compile(r"√\s*"), " корень из "),
]


def plural(number_text: str, forms: tuple[str, str, str]) -> str:
    """The noun form that goes with a number written in digits: 1 метр, 2 метра, 5 метров,
    11 метров, 2,5 метра."""
    if re.search(r"[.,]\d", number_text):
        return forms[1]                                  # decimals: "две целых пять десятых метра"
    n = int(re.sub(r"\D", "", number_text) or 0)
    if 11 <= n % 100 <= 14:
        return forms[2]
    if n % 10 == 1:
        return forms[0]
    if 2 <= n % 10 <= 4:
        return forms[1]
    return forms[2]


def feminine(words: str) -> str:
    """'двадцать один' -> 'двадцать одна', 'два' -> 'две' (for feminine nouns)."""
    return re.sub(r"(один|два)$", lambda m: "одна" if m.group(1) == "один" else "две", words)


def expand(text: str, number_to_words: Callable[[str], str]) -> str:
    """Say units, symbols, Greek letters, powers and fractions in words."""
    def unit(match: re.Match[str]) -> str:
        number, abbr = match.group("num"), match.group("unit")
        if abbr == "г" and re.fullmatch(r"1\d{3}|20\d{2}", number):
            return match.group(0)                        # "2024 г." is a year, not grams
        forms, is_feminine = UNITS[abbr]
        words = number_to_words(number)
        if is_feminine and not re.search(r"[.,]\d", number):
            words = feminine(words)
        said = f"{words} {plural(number, forms)}"
        if match.group("per"):
            said += " " + PER[match.group("per")]
        if match.group("sq"):
            said += SUPERSCRIPT[match.group("sq")]
        return f" {said} "

    text = re.sub(r"(?<![\w\d])[−-](?=\d)", "минус ", text)     # "−5 °C", "-3"
    text = UNIT_AFTER_NUMBER.sub(unit, text)
    for char, said in FRACTIONS.items():
        text = text.replace(char, f" {said} ")
    for pattern, replacement in SYMBOLS:
        text = pattern.sub(replacement, text)
    for char, said in SUPERSCRIPT.items():
        text = text.replace(char, said + " ")
    for char, said in GREEK.items():
        text = re.sub(rf"(?<=\d){char}", f" {said}", text)  # "4π" -> "4 пи"
        text = text.replace(char, f" {said} ")
    return text
