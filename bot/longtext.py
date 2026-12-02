"""Texts longer than one Telegram message.

Telegram does not let a message be longer than 4096 characters: the apps cut a longer text
into several messages and send them one after another. The bot puts the pieces together
again, and voices a very long text in parts, because a bot cannot send a file over 50 MB.

Pure functions, so they are unit-tested without Telegram.
"""

from __future__ import annotations

import re

TELEGRAM_LIMIT = 4096        # characters in one message, counted as Telegram does (UTF-16 units)
# Telegram Desktop cuts at the last paragraph or sentence end in the second half of the limit,
# the phone apps at the last space before it: a piece of a longer text is never shorter than this.
LONG_MESSAGE = TELEGRAM_LIMIT // 2

_PARAGRAPH = re.compile(r"\n\s*")
_SENTENCE = re.compile(r"(?<=[.!?…])[\"»”)]*\s+")
_SPACE = re.compile(r"\s+")


def telegram_length(text: str) -> int:
    """Length of the text as Telegram counts it."""
    return len(text.encode("utf-16-le")) // 2


def may_continue(text: str) -> bool:
    """True when the message is long enough to be a piece of a text that Telegram has cut."""
    return telegram_length(text) >= LONG_MESSAGE


def join_pieces(pieces: list[str]) -> str:
    """The text as it was before Telegram cut it into ``pieces``.

    Telegram trims the spaces at the cut, so the pieces are joined with one. Only a piece of
    exactly 4096 characters with letters on both sides of the cut was cut inside a word (a
    text with no space to cut at) and is joined as it is."""
    text = ""
    for piece in pieces:
        stripped = piece.strip()
        if not stripped:
            continue
        if not text:
            text, full = stripped, telegram_length(piece) == TELEGRAM_LIMIT
            continue
        inside_word = full and text[-1].isalnum() and stripped[0].isalnum() and not stripped[0].isupper()
        text += ("" if inside_word else " ") + stripped
        full = telegram_length(piece) == TELEGRAM_LIMIT
    return text


def _cut_near(text: str, target: int, slack: int) -> int:
    """Where to cut ``text`` near ``target``: at the end of a paragraph if there is one within
    ``slack`` characters, else of a sentence, else at a space."""
    lo, hi = max(1, target - slack), min(len(text) - 1, target + slack)
    for boundary in (_PARAGRAPH, _SENTENCE, _SPACE):
        ends = [m.end() for m in boundary.finditer(text, lo, hi)]
        if ends:
            return min(ends, key=lambda end: abs(end - target))
    return target


def split_parts(text: str, limit: int) -> list[str]:
    """Cut a very long text into parts of about equal size, none much longer than ``limit``,
    at paragraph or sentence ends. A text within the limit is one part."""
    rest = text.strip()
    parts: list[str] = []
    while len(rest) > limit:
        count = -(-len(rest) // limit)
        cut = _cut_near(rest, len(rest) // count, max(1, limit // 10))
        head, rest = rest[:cut].strip(), rest[cut:].strip()
        if head:
            parts.append(head)
    if rest:
        parts.append(rest)
    return parts
