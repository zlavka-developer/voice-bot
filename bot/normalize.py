"""Turn a text into plain Russian words the voice model can read.

The model is Russian-only and was trained on spelled-out text, so before speaking:

* numbers become words ("15" -> "пятнадцать", "3,5" -> "три целых пять десятых");
* a few symbols become words ("%" -> "процентов", "№" -> "номер", "&" -> "и");
* Latin letters are written the way they sound: abbreviations by letter names ("M1" ->
  "эм один", "USB" -> "ю эс би"), English words by their real pronunciation with the stress
  marked ("iPhone" -> "айф+он", "make" -> "мейк"; see ``english.py``), anything else by a
  rough letter-by-letter transliteration ("Zelibor" -> "зелибор").

Pure Python (only ``num2words``), so it is easy to unit-test. Stress hints written by the
author ("з+амок") pass through untouched.
"""

from __future__ import annotations

import re

from . import english, units

LETTER_NAMES = {
    "a": "эй", "b": "би", "c": "си", "d": "ди", "e": "и", "f": "эф", "g": "джи", "h": "эйч", "i": "ай",
    "j": "джей", "k": "кей", "l": "эл", "m": "эм", "n": "эн", "o": "оу", "p": "пи", "q": "кью", "r": "ар",
    "s": "эс", "t": "ти", "u": "ю", "v": "ви", "w": "дабл ю", "x": "экс", "y": "уай", "z": "зед",
}
# Longest combinations first.
_DIGRAPHS = [
    ("shch", "щ"), ("tch", "ч"), ("sch", "ск"), ("tion", "шн"), ("ch", "ч"), ("sh", "ш"), ("zh", "ж"),
    ("th", "т"), ("ph", "ф"), ("kh", "х"), ("ck", "к"), ("qu", "кв"), ("ee", "и"), ("oo", "у"),
    ("ea", "и"), ("ou", "ау"), ("ai", "эй"), ("ay", "эй"), ("ey", "эй"), ("ow", "оу"), ("ya", "я"),
    ("yu", "ю"), ("yo", "ё"), ("ts", "ц"),
]
_SINGLE = {
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "х", "i": "и", "j": "дж",
    "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "к", "r": "р", "s": "с", "t": "т",
    "u": "у", "v": "в", "w": "в", "x": "кс", "y": "и", "z": "з",
}
_SYMBOLS = [
    (re.compile(r"№\s*"), " номер "),
    (re.compile(r"\s*%"), " процентов"),               # what is left after units.expand (a bare "%")
    (re.compile(r"\s*&\s*"), " и "),
    (re.compile(r"(?<=\d)\s*\+\s*(?=\d)"), " плюс "),
    (re.compile(r"\s+\+\s+"), " плюс "),
    (re.compile(r"\s*=\s*"), " равно "),
    (re.compile(r"\$\s*(\d[\d\s.,]*)"), r"\1 долларов"),
    (re.compile(r"€\s*(\d[\d\s.,]*)"), r"\1 евро"),
    (re.compile(r"(\d)\s*₽"), r"\1 рублей"),
]
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_LATIN_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-'’][A-Za-z0-9]+)*|\d+[A-Za-z][A-Za-z0-9]*")
_RUNS = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|\d+")
_DIGIT_ROW = re.compile(r"(?<!\d)(?<!\d[,.])\d(?: \d)+(?!\d|[,.]\d)")     # single digits with spaces between them
_BINARY = re.compile(r"(?<![\d,.])[01]{2,}(?!\d|[,.]\d)")           # "010", "111"
_LEADING_ZERO = re.compile(r"(?<![\d,.])0[01]+(?!\d|[,.]\d)")
_ABBREVIATIONS = {"it"}                                    # "IT" is "ай ти", "it" is "ит"
_CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")


def digits_to_words(digits: str) -> str:
    """Digits read one by one, as people dictate them: "001" -> "ноль-ноль-один".

    The hyphens matter. Given "ноль ноль один" the voice model says one "ноль" (it drops a word
    repeated right after itself: all of 3 takes; with hyphens none of 3)."""
    from num2words import num2words

    return "-".join(num2words(int(d), lang="ru") for d in digits if d.isdigit())


def number_to_words(number: str) -> str:
    """"15" -> "пятнадцать"; "3,5" -> "три целых пять десятых"; long digit strings digit by digit."""
    from num2words import num2words

    number = number.replace(",", ".")
    whole, _, frac = number.partition(".")
    if len(whole) > 12 or (len(whole) > 1 and whole.startswith("0")):     # phone numbers, codes, "007"
        return digits_to_words(whole + frac)
    if frac:
        return num2words(float(number), lang="ru")
    return num2words(int(whole), lang="ru")


def spell_letters(letters: str) -> str:
    return " ".join(LETTER_NAMES[ch] for ch in letters.lower() if ch in LETTER_NAMES)


def transliterate(word: str) -> str:
    """Rough Latin -> Cyrillic by sound ("Edexcel" -> "эдексел")."""
    w = word.lower()
    out: list[str] = []
    i = 0
    while i < len(w):
        for latin, cyr in _DIGRAPHS:
            if w.startswith(latin, i):
                out.append(cyr)
                i += len(latin)
                break
        else:
            ch = w[i]
            nxt = w[i + 1 : i + 2]
            if ch == "c" and nxt in ("e", "i", "y"):
                out.append("с")
            elif ch == "e" and i == 0:
                out.append("э")
            elif ch == "e" and i == len(w) - 1 and len(w) > 3:
                pass                                           # silent final "e": "make", "phone"
            elif ch == "y" and i == 0 and nxt in ("a", "e", "o", "u"):
                out.append("й")
            else:
                out.append(_SINGLE.get(ch, ""))
            i += 1
    text = "".join(out)
    return re.sub(r"(.)\1+", r"\1", text)                      # "кссел" -> "ксел"


def _read_word(run: str) -> str:
    """One run of Latin letters (possibly with an apostrophe inside) -> Russian letters."""
    low = run.lower()
    bare = low.replace("'", "")
    letters = run.replace("'", "")
    if run == "a":
        return "э"                                             # the article, not the letter
    known = english.KNOWN.get(low) or english.KNOWN.get(bare)
    if known and not (letters.isupper() and bare in _ABBREVIATIONS):
        return known
    no_vowels = not re.search(r"[aeiouy]", bare)
    if len(letters) == 1 or no_vowels or (letters.isupper() and len(letters) <= 3):
        return spell_letters(letters)                          # "M", "USB", "TV", "html"
    said = english.say(low) or english.say(bare)
    if said:
        return said
    if letters.isupper() and len(letters) <= 5:
        return spell_letters(letters)                          # "HDMI"
    parts = _CAMEL.findall(letters)
    if len(parts) > 1:                                         # "PowerPoint", "iWatch"
        out = ""
        for part in parts:
            glue = "" if not out or (len(out) <= 2 and out in LETTER_NAMES.values()) else " "
            out += glue + (LETTER_NAMES[part] if len(part) == 1 and part.islower() else _read_word(part))
        return out
    return transliterate(letters)


def _latin_token(match: re.Match[str]) -> str:
    token = match.group(0).replace("’", "'")
    if "-" in token and token.lower() in english.KNOWN:        # "Wi-Fi", "Coca-Cola"
        return english.KNOWN[token.lower()]
    parts = [number_to_words(run) if run.isdigit() else _read_word(run) for run in _RUNS.findall(token)]
    return " ".join(p for p in parts if p)


def normalize(text: str) -> str:
    """Text ready for accentuation and speaking: no digits, no Latin letters, no special symbols."""
    text = units.expand(text, number_to_words)
    for pattern, replacement in _SYMBOLS:
        text = pattern.sub(replacement, text)
    text = re.sub(r"(?<=\d)(?=[A-Za-z])", " ", text)       # "4L" -> "4 L": a number times a letter
    text = _LATIN_TOKEN.sub(_latin_token, text)
    text = _DIGIT_ROW.sub(lambda m: digits_to_words(m.group(0)), text)      # "0 0 1": a row of a table
    if _LEADING_ZERO.search(text):                             # "000, 001 ... 111": binary, so "111" is not a hundred
        text = _BINARY.sub(lambda m: digits_to_words(m.group(0)), text)
    text = _NUMBER.sub(lambda m: number_to_words(m.group(0)), text)
    text = " ".join(text.split())
    return re.sub(r"\s+([,.;:!?)…])", r"\1", text).replace("( ", "(")
