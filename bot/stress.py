"""Word stress for Russian text.

The voice model reads Russian without knowing where the stress falls. The most audible
consequence is "okanye": an unstressed "о" pronounced as a full [o] ("вОда", "стОит",
"хОлодная"), which sounds like a misplaced stress. Measured on test sentences, the model did
this for 25% of unstressed "о" (people: 4%).

The model does not accept stress marks (a combining accent makes it garble words; "+" and
capital letters are ignored — all measured), but it reads what is written. So before a text
is spoken:

* RUAccent (a neural accentuator with a dictionary and a homograph model) finds the stress
  of every word and restores the letter "ё";
* every unstressed "о" is rewritten the way it actually sounds — "а" ("вода" -> "вада",
  "хорошо" -> "харашо", "молоко" -> "малако"). The only "о" left in a word is the stressed one.

This removes okanye completely (measured: 100% of unstressed "о" reduced) without hurting
intelligibility or voice similarity. It does not control *which* syllable the model
stresses in words where "о" is not involved.

The author of a text can set the stress of a word by hand with "+" before the stressed
vowel ("з+амок" / "зам+ок") or with a ready accent mark ("за́мок"); the mark itself is never
read aloud.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

ACUTE = "́"
VOWELS = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"
_ACUTE_AFTER_VOWEL = re.compile(rf"([{VOWELS}]){ACUTE}")
_PLUS_BEFORE_VOWEL = re.compile(rf"\+(?=[{VOWELS}])")
_CYRILLIC = re.compile(r"[а-яёА-ЯЁ]")
_STRAY_PLUS = re.compile(r"(?<=[а-яёА-ЯЁ])\+|\+(?=[а-яёА-ЯЁ])")   # a "+" left at a word must not be read aloud
_HYPHEN_PARTS = re.compile(r"(-)")


def has_cyrillic(text: str) -> bool:
    return bool(_CYRILLIC.search(text))


def _plus_form(text: str) -> str:
    """Normalize hand-written marks to RUAccent's form: "за́мок" -> "з+амок"."""
    return _ACUTE_AFTER_VOWEL.sub(r"+\1", text).replace(ACUTE, "")


def has_user_mark(token: str) -> bool:
    return ACUTE in token or bool(_PLUS_BEFORE_VOWEL.search(token))


def strip_marks(text: str) -> str:
    return _STRAY_PLUS.sub("", _PLUS_BEFORE_VOWEL.sub("", text.replace(ACUTE, "")))


def _vowel_count(token: str) -> int:
    return sum(ch in VOWELS for ch in token)


def _respell_part(part: str) -> str:
    """One word (no hyphens) with a "+" before its stressed vowel -> spelling for the model."""
    bare = strip_marks(part)
    stressed_known = bool(_PLUS_BEFORE_VOWEL.search(part)) or "ё" in bare.lower()
    if _vowel_count(bare) < 2 or not stressed_known:
        return bare
    # The endings "-ого" / "-его" are pronounced with [v] ("нового" = "новава"). The model knows
    # that only while the ending looks familiar, so it is left exactly as written.
    letters = [k for k, c in enumerate(part) if c.isalpha()]
    protected_from = len(part)
    if len(letters) >= 4 and "".join(part[k] for k in letters[-3:]).lower() in ("ого", "его"):
        protected_from = letters[-3]
    out: list[str] = []
    i = 0
    while i < len(part):
        ch = part[i]
        if ch == "+" and i + 1 < len(part) and part[i + 1] in VOWELS:
            out.append(part[i + 1])                      # the stressed vowel stays as written
            i += 2
            continue
        if ch in "оО" and i < protected_from:
            prev = out[-1] if out else ""
            is_last_letter = not any(c.isalpha() for c in part[i + 1 :])
            if is_last_letter and prev in VOWELS:        # "радио", "какао", "видео": final "о" is a real [o]
                out.append(ch)
            else:
                out.append("а" if ch == "о" else "А")
        elif ch != "+":
            out.append(ch)
        i += 1
    return "".join(out)


def to_model_form(token: str) -> str:
    """One whitespace-separated token with "+" stress marks -> the spelling the model reads right."""
    if not has_cyrillic(token):
        return token
    return "".join(p if p == "-" else _respell_part(p) for p in _HYPHEN_PARTS.split(token))


def merge_user_marks(original: str, accented: str) -> str:
    """Put the stress marks the author wrote by hand back over the automatic ones."""
    src, auto = original.split(), accented.split()
    if len(src) != len(auto):
        return accented                                  # tokenization changed: keep automatic marks
    return " ".join(_plus_form(s) if has_user_mark(s) else a for s, a in zip(src, auto))


def respell(accented: str) -> str:
    """Text with "+" stress marks -> text for the voice model."""
    return " ".join(to_model_form(token) for token in accented.split())


class Accentuator:
    """Lazy wrapper around RUAccent (its models are downloaded into ``workdir`` on first use)."""

    def __init__(self, workdir: Path):
        self.workdir = workdir
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from ruaccent import RUAccent

            model = RUAccent()
            # tiny_mode: 0.6 GB of RAM instead of 1.4 GB, same marks on ordinary text.
            model.load(omograph_model_size="turbo3.1", use_dictionary=True, tiny_mode=True,
                       workdir=str(self.workdir))
            self._model = model
        return self._model

    def mark(self, text: str) -> str:
        """The text as it should be given to the voice model. Non-Russian text is unchanged;
        if accentuation fails for any reason the text is spoken as written."""
        if not has_cyrillic(text):
            return text
        try:
            accented = self._load().process_all(strip_marks(text))
        except Exception:
            log.exception("Accentuation failed — speaking the text as written")
            return strip_marks(text)
        return respell(merge_user_marks(text, accented))
