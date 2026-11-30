"""Prepare Russian text for the voice model: restore the letter "ё".

Texts are usually typed without "ё", and the model then reads "все" for "всё", "еще" for
"ещё", "берет" for "берёт" — wrong words, not just wrong sounds. RUAccent (a dictionary plus
a homograph model) restores the "ё" before the text is spoken.

What this module deliberately does NOT do any more: respelling unstressed "о" as "а" to fix
"okanye" ("вода" -> "вада"). It was measured to backfire: the model pronounces such a
respelled vowel as a full, stressed [a], so the stress jumps to the wrong syllable
("проводе" -> "провАде", "столе" -> "стАле") and non-words are mangled ("стоят" -> "стаит").
The voice model has no way to accept stress marks either (a combining accent garbles the
word; "+", capitals and other notations are ignored), so the stress position is the model's.

"+" stress hints that a user may type ("з+амок") are removed so they are never read aloud.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

ACUTE = "́"
VOWELS = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"
_PLUS_BEFORE_VOWEL = re.compile(rf"\+(?=[{VOWELS}])")
_STRAY_PLUS = re.compile(r"(?<=[а-яёА-ЯЁ])\+|\+(?=[а-яёА-ЯЁ])")   # a "+" touching a word must not be read aloud
_CYRILLIC = re.compile(r"[а-яёА-ЯЁ]")


def has_cyrillic(text: str) -> bool:
    return bool(_CYRILLIC.search(text))


def strip_marks(text: str) -> str:
    """Remove stress hints ("з+амок", "за́мок") so they are not read aloud; "2+2" is left alone."""
    return _STRAY_PLUS.sub("", _PLUS_BEFORE_VOWEL.sub("", text.replace(ACUTE, "")))


class Accentuator:
    """Lazy wrapper around RUAccent (its models are downloaded into ``workdir`` on first use)."""

    def __init__(self, workdir: Path):
        self.workdir = workdir
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from ruaccent import RUAccent

            model = RUAccent()
            # tiny_mode: 0.6 GB of RAM instead of 1.4 GB; "ё" restoration is the same.
            model.load(omograph_model_size="turbo3.1", use_dictionary=True, tiny_mode=True,
                       workdir=str(self.workdir))
            self._model = model
        return self._model

    def mark(self, text: str) -> str:
        """The text as it should be given to the voice model. Non-Russian text is unchanged;
        if RUAccent fails for any reason the text is spoken as written (minus stress hints)."""
        clean = strip_marks(text)
        if not has_cyrillic(clean):
            return text if not has_cyrillic(text) else clean
        try:
            restored = self._load().process_yo(clean)
        except Exception:
            log.exception("Restoring ё failed — speaking the text as written")
            return clean
        return strip_marks(restored)
