"""English words written the way they sound, in Russian letters: "iPhone" -> "айф+он".

The voice model reads only Russian, so an English word has to be turned into Russian letters
first. Three sources, in this order:

* ``KNOWN`` — names and words that have a settled Russian pronunciation, which often differs
  from the English one ("Telegram" is "телеграм", not "тэлегрэм");
* the CMU Pronouncing Dictionary (126 thousand words, ``data/cmudict.txt.gz``): the real
  English sounds, mapped to the closest Russian letters, with the stress the dictionary gives;
* nothing: the caller falls back to a letter-by-letter transliteration.

"+" stands before the stressed vowel, as everywhere in the bot.
"""

from __future__ import annotations

import gzip
import re
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).parent / "data" / "cmudict.txt.gz"

KNOWN = {
    # phones, computers, programs
    "iphone": "айф+он", "ipad": "айп+ад", "imac": "айм+ак", "ipod": "айп+од", "icloud": "айкл+ауд",
    "itunes": "айть+юнс", "ios": "ай ос", "macos": "мак ос", "mac": "мак", "macbook": "макб+ук",
    "airpods": "эйрп+одс", "apple": "эпл", "android": "андр+оид", "samsung": "самс+унг",
    "xiaomi": "сяом+и", "huawei": "хуав+эй", "honor": "х+онор", "realme": "р+еалми", "nokia": "н+окиа",
    "sony": "с+они", "lenovo": "лен+ово", "asus": "+асус", "acer": "+эйсер", "intel": "инт+ел",
    "nvidia": "энв+идиа", "amd": "эй эм ди", "google": "гугл", "gmail": "джим+ейл", "chrome": "хром",
    "safari": "саф+ари", "firefox": "файрф+окс", "opera": "+опера", "microsoft": "майкрос+офт",
    "windows": "в+индоус", "linux": "л+инукс", "ubuntu": "уб+унту", "office": "+офис", "word": "ворд",
    "excel": "экс+ель", "powerpoint": "пауэрп+оинт", "outlook": "аутл+ук", "photoshop": "фотош+оп",
    "figma": "ф+игма", "canva": "к+анва", "notion": "н+оушн", "python": "п+айтон", "java": "дж+ава",
    "javascript": "джаваскр+ипт", "github": "гитх+аб", "docker": "д+окер", "bluetooth": "блют+уз",
    "wifi": "вайф+ай", "wi-fi": "вай-фай", "internet": "интерн+ет", "online": "онл+айн",
    "offline": "офл+айн", "email": "им+ейл", "e-mail": "им+ейл", "mail": "мейл", "web": "веб",
    "site": "сайт", "blog": "блог", "chat": "чат", "bot": "бот", "app": "эп", "apps": "эпс",
    "smart": "смарт", "pro": "про", "max": "макс", "mini": "м+ини", "plus": "плюс", "ultra": "+ультра",
    "lite": "лайт", "premium": "пр+емиум", "chatgpt": "чат джи пи ти", "gpt": "джи пи ти",
    "openai": "+опен эй ай", "claude": "клод", "siri": "с+ири", "alexa": "ал+екса",
    # networks, services, shops
    "telegram": "телегр+ам", "whatsapp": "вотс+ап", "viber": "в+айбер", "instagram": "инстагр+ам",
    "facebook": "фейсб+ук", "twitter": "тв+иттер", "tiktok": "тикт+ок", "youtube": "ют+уб",
    "discord": "диск+орд", "zoom": "зум", "skype": "скайп", "spotify": "спотиф+ай",
    "netflix": "н+етфликс", "twitch": "твич", "pinterest": "п+интерест", "linkedin": "линкед+ин",
    "snapchat": "сн+эпчат", "reddit": "р+еддит", "wikipedia": "википед+ия", "amazon": "амаз+он",
    "ebay": "иб+ей", "aliexpress": "алиэкспр+есс", "yandex": "+яндекс", "ozon": "оз+он",
    "wildberries": "вайлдб+ерриз", "avito": "ав+ито", "sber": "сбер", "tinkoff": "тиньк+офф",
    "paypal": "пейп+ал", "visa": "в+иза", "mastercard": "мастерк+ард", "bitcoin": "битк+оин",
    "uber": "+убер", "booking": "б+укинг", "airbnb": "эйрбиэнб+и",
    # games, brands
    "playstation": "плейст+ейшн", "xbox": "+иксбокс", "nintendo": "нинт+ендо", "steam": "стим",
    "minecraft": "майнкр+афт", "roblox": "робл+окс", "fortnite": "фортн+айт", "dota": "д+ота",
    "lego": "л+его", "disney": "д+исней", "marvel": "м+арвел", "nike": "найк", "adidas": "адид+ас",
    "puma": "п+ума", "zara": "з+ара", "gucci": "г+уччи", "chanel": "шан+ель", "dior": "ди+ор",
    "ikea": "ик+ея", "bmw": "бэ эм вэ", "mercedes": "мерсед+ес", "audi": "+ауди", "toyota": "той+ота",
    "tesla": "т+есла", "volkswagen": "фольксв+аген", "hyundai": "хёнд+э", "kia": "к+иа",
    "mcdonalds": "макд+ональдс", "kfc": "кей эф си", "starbucks": "ст+арбакс", "pepsi": "п+епси",
    "coca-cola": "кока-к+ола", "cola": "к+ола", "nestle": "нестл+е",
    # everyday English that Russian speakers say their own way
    "nasa": "н+аса", "nato": "н+ато", "unesco": "юн+еско", "fifa": "ф+ифа", "uefa": "у+эфа",
    "ok": "ок+ей", "okay": "ок+ей", "hello": "хэлл+оу", "hi": "хай", "bye": "бай", "yes": "йес",
    "no": "ноу", "wow": "вау", "cool": "кул", "super": "с+упер", "top": "топ", "vip": "вип",
    "new": "нью", "news": "ньюс", "the": "зе", "and": "энд", "of": "оф", "for": "фо", "to": "ту",
    "in": "ин", "on": "он", "is": "из", "it": "ит", "you": "ю", "my": "май", "we": "ви",
    # words of logic and code: in capitals they are still words ("NOT" is "нот", not "эн оу ти")
    "or": "ор", "not": "нот", "nor": "нор", "xor": "ксор", "nand": "нэнд", "xnor": "экс-нор",
    "if": "иф", "end": "энд",
    "love": "лав", "like": "лайк", "story": "ст+ори", "stories": "ст+орис", "live": "лайв",
    "video": "в+идео", "audio": "+аудио", "photo": "ф+ото", "film": "филм", "music": "мь+юзик",
    "sale": "сейл", "black": "блэк", "friday": "фр+айдей", "weekend": "уик+енд", "sorry": "с+орри",
    "please": "плиз", "thanks": "сэнкс", "baby": "б+эйби", "boss": "босс", "fitness": "ф+итнес",
    # physics in English (school exams)
    "resolution": "резол+юшн", "vernier": "в+ерньер", "error": "+эррор", "errors": "+эррорс",
    # study: exams, subjects
    "edexcel": "+эдэксэл", "ielts": "айлтс", "toefl": "тойфл", "gcse": "джи си эс и",
    "igcse": "ай джи си эс и", "level": "л+евел", "maths": "мэтс", "math": "мэт",
}

_CONSONANTS = {
    "B": "б", "CH": "ч", "D": "д", "DH": "з", "F": "ф", "G": "г", "HH": "х", "JH": "дж", "K": "к",
    "L": "л", "M": "м", "N": "н", "NG": "нг", "P": "п", "R": "р", "S": "с", "SH": "ш", "T": "т",
    "TH": "с", "V": "в", "W": "в", "Z": "з", "ZH": "ж",
}
_VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
_RU_VOWELS = "аеёиоуыэюя"
_HUSHING = ("ч", "ш", "ж", "щ", "ц")
# Unstressed "uh": English writes it with any vowel letter and Russian follows the spelling.
_SCHWA_BY_LETTER = {"a": "а", "e": "е", "i": "и", "o": "о", "u": "а", "y": "и"}


@lru_cache(maxsize=1)
def _dictionary() -> dict[str, str]:
    try:
        with gzip.open(DATA, "rt", encoding="ascii") as fh:
            return dict(line.rstrip("\n").split("\t", 1) for line in fh if "\t" in line)
    except OSError:
        return {}


def _spelling_hints(word: str, vowel_count: int) -> list[str] | None:
    """The vowel letter behind every vowel sound, when the spelling has as many vowel groups as
    the pronunciation has vowels ("telegram": e, e, a)."""
    groups = re.findall(r"[aeiouy]+", word)
    if len(groups) == vowel_count + 1 and re.search(r"[^aeiouy]e$", word):
        groups = groups[:-1]                                   # silent final "e": make, phone
    if len(groups) != vowel_count:
        return None
    return [next((ch for ch in group if ch != "y"), "y") for group in groups]


def phones_to_russian(phones: list[str], word: str = "") -> str:
    """ARPAbet sounds -> Russian letters, "+" before the vowel with the primary stress."""
    sounds = [(p.rstrip("012"), p[-1] if p[-1] in "012" else "") for p in phones]
    vowel_count = sum(base in _VOWELS for base, _ in sounds)
    hints = _spelling_hints(word, vowel_count) if word else None
    out: list[str] = []
    vowel_index = 0
    iotated = False                                            # a "y" sound waits for its vowel

    def last() -> str:
        return out[-1][-1] if out and out[-1] else ""

    for i, (base, stress) in enumerate(sounds):
        nxt = sounds[i + 1][0] if i + 1 < len(sounds) else ""
        final = i == len(sounds) - 1
        if base == "Y":
            if nxt in _VOWELS:
                iotated = True
            else:
                out.append("й")
            continue
        if base not in _VOWELS:
            if base == "NG" and nxt in ("K", "G"):
                out.append("н")
            else:
                out.append(_CONSONANTS.get(base, ""))
            continue

        hint = hints[vowel_index] if hints else ""
        vowel_index += 1
        after_consonant = bool(last()) and last() not in _RU_VOWELS + "+"
        stressed = stress == "1"
        if base == "AH" and not stressed:
            rest = [b for b, _ in sounds[i + 1 :]]
            syllabic_l = rest == ["L"] and word.endswith("le") and after_consonant      # apple, google
            shun = rest == ["N"] and bool(out) and out[-1] in ("ш", "ж")                # station, vision
            if (syllabic_l or shun) and not iotated:
                continue
            if rest == ["JH"] and word.endswith("age") and not iotated:                 # message, language
                out.append("и")
                continue
        if iotated:
            iotated = False
            if base in ("UW", "UH"):
                letters = "ю"
            elif base in ("AA", "AH", "AE"):
                letters = "я"
            elif base == "EH":
                letters = "ье" if after_consonant else "е"
            elif base == "ER":
                letters = "ьюр" if after_consonant else "юр"        # accuracy, figure
            else:
                letters = "й" + _plain_vowel(base, stressed, final, False, hint)
        else:
            letters = _plain_vowel(base, stressed, final, after_consonant, hint, last())
        if stressed and vowel_count > 1:
            cut = next((k for k, ch in enumerate(letters) if ch in _RU_VOWELS), 0)
            letters = letters[:cut] + "+" + letters[cut:]
        out.append(letters)
    text = "".join(out)
    return re.sub(r"([а-яё])\1+", r"\1", text)                 # "кссел" -> "ксел"


def _plain_vowel(base: str, stressed: bool, final: bool, after_consonant: bool, hint: str, before: str = "") -> str:
    if base == "AA":
        return "о" if hint == "o" else "а"
    if base == "AE":
        return "э"
    if base == "AH":
        if stressed:
            return "а"
        letter = _SCHWA_BY_LETTER.get(hint, "е")
        return "э" if letter == "е" and not after_consonant else letter
    if base == "AO":
        return "о"
    if base == "AW":
        return "ау"
    if base == "AY":
        return "ай"
    if base == "EH":
        return "е" if after_consonant and (not stressed or before in _HUSHING) else "э"
    if base == "ER":
        if not after_consonant:
            return "эр"
        return "ёр" if stressed else "ер"
    if base == "EY":
        return "ей" if after_consonant else "эй"
    if base in ("IH", "IY"):
        return "и"
    if base == "OW":
        return "оу" if final and stressed else "о"
    if base == "OY":
        return "ой"
    return "у"                                                 # UH, UW


def say(word: str) -> str | None:
    """Russian spelling of an English word's sound, or None when the word is not known."""
    low = word.lower()
    if low in KNOWN:
        return KNOWN[low]
    phones = _dictionary().get(low)
    if phones is None and low.endswith("'s"):
        phones = _dictionary().get(low[:-2])
        if phones:
            phones += " S"
    return phones_to_russian(phones.split(), low) if phones else None
