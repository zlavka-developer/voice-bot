"""Word stress for Russian text.

The voice model (ESpeech, an F5-TTS model trained on Russian) was trained on text in which
every stress is marked with a "+" before the stressed vowel ("прив+ет, к+ак дел+а"), produced
by RUAccent — a neural accentuator with a dictionary and a homograph model that also
restores the letter "ё". Given the same marks at inference time the model puts the stress
where it is marked, so here the text is run through the same RUAccent, set up as it was for
training.

The author of a text can always decide a word by hand: a "+" before the stressed vowel
("з+амок" / "зам+ок") or a ready accent mark ("за́мок") is kept, RUAccent's guess is not.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from . import filecache

log = logging.getLogger(__name__)

ACUTE = "\u0301"
VOWELS = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"
_ACUTE_AFTER_VOWEL = re.compile(rf"([{VOWELS}]){ACUTE}")
_PLUS_BEFORE_VOWEL = re.compile(rf"\+(?=[{VOWELS}])")
_CYRILLIC = re.compile(r"[а-яёА-ЯЁ]")


def has_cyrillic(text: str) -> bool:
    return bool(_CYRILLIC.search(text))


def plus_form(text: str) -> str:
    """Hand-written accent marks in RUAccent's form: "за́мок" -> "з+амок"."""
    return _ACUTE_AFTER_VOWEL.sub(r"+\1", text).replace(ACUTE, "")


def has_user_mark(token: str) -> bool:
    return ACUTE in token or bool(_PLUS_BEFORE_VOWEL.search(token))


def strip_marks(text: str) -> str:
    """Remove stress marks ("з+амок", "за́мок"); "2+2" is left alone."""
    return _PLUS_BEFORE_VOWEL.sub("", text.replace(ACUTE, ""))


def merge_user_marks(original: str, accented: str) -> str:
    """Put the stress marks the author wrote by hand back over the automatic ones."""
    src, auto = original.split(), accented.split()
    if len(src) != len(auto):
        return accented                                  # tokenization changed: keep automatic marks
    return " ".join(plus_form(s) if has_user_mark(s) else a for s, a in zip(src, auto))


class Accentuator:
    """Lazy wrapper around RUAccent (its models are downloaded into ``workdir`` on first use)."""

    def __init__(self, workdir: Path):
        self.workdir = workdir
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from ruaccent import RUAccent

            model = RUAccent()
            # tiny_mode: 0.6 GB of RAM instead of 1.4 GB; measured stress accuracy is the same.
            model.load(omograph_model_size="turbo3.1", use_dictionary=True, tiny_mode=True,
                       workdir=str(self.workdir))
            filecache.drop([self.workdir])      # loaded: the files' copy in the kernel's cache is not needed
            self._model = model
        return self._model

    def mark(self, text: str) -> str:
        """Text with a "+" before every stressed vowel and "ё" restored.

        If accentuation fails for any reason the text is returned with only the author's own
        marks — the model then guesses the stress, which is worse but never fatal."""
        if not has_cyrillic(text):
            return text
        try:
            accented = self._load().process_all(strip_marks(text))
        except Exception:
            log.exception("Accentuation failed — speaking the text without automatic stress")
            return plus_form(text)
        return merge_user_marks(text, accented)
