"""Premium (custom) emoji in the bot's messages and on its buttons.

Telegram shows custom emoji sent by a bot when the bot's owner has Telegram Premium (or the
bot has a username bought on Fragment). Otherwise people get the ordinary emoji written inside
the tag.

``PremiumEmojiGuard`` watches what Telegram does with them. When it refuses a message, the
same message is sent again without custom emoji; when it quietly replaces them with ordinary
ones, the bot notices that in the reply. Either way it then uses ordinary emoji (also on
buttons, which would otherwise lose their icons) and tries custom ones again an hour later,
in case the owner has subscribed to Premium in the meantime.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any

from aiogram import Bot
from aiogram.client.session.middlewares.base import BaseRequestMiddleware, NextRequestMiddlewareType
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import TelegramMethod
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, Message

log = logging.getLogger(__name__)

_TAG = re.compile(r'<tg-emoji emoji-id="\d+">(.*?)</tg-emoji>', re.DOTALL)
_FALLBACKS: dict[str, str] = {}

# What the guard may send: everything, no icons on buttons, ordinary emoji only.
FULL, NO_BUTTON_ICONS, PLAIN = 0, 1, 2
RETRY_SECONDS = 3600.0


@dataclass(frozen=True)
class Icon:
    """A custom emoji and the ordinary emoji shown where custom ones are unavailable
    (the one the sticker itself is tagged with, as Telegram recommends)."""

    emoji_id: str
    fallback: str

    def __post_init__(self) -> None:
        _FALLBACKS[self.emoji_id] = self.fallback

    def __str__(self) -> str:
        return f'<tg-emoji emoji-id="{self.emoji_id}">{self.fallback}</tg-emoji>'

    def button(self, label: str, **kwargs: Any) -> InlineKeyboardButton:
        return InlineKeyboardButton(text=label, icon_custom_emoji_id=self.emoji_id, **kwargs)


def known_ids() -> list[str]:
    return sorted(_FALLBACKS)


def plain(text: str) -> str:
    """The same text with ordinary emoji (for places without HTML, e.g. pop-up alerts)."""
    return _TAG.sub(r"\1", text)


def _plain_button(button: InlineKeyboardButton) -> InlineKeyboardButton:
    if not button.icon_custom_emoji_id:
        return button
    fallback = _FALLBACKS.get(button.icon_custom_emoji_id, "")
    return button.model_copy(
        update={"icon_custom_emoji_id": None, "text": f"{fallback} {button.text}".strip()}
    )


def plain_keyboard(markup: InlineKeyboardMarkup) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[[_plain_button(button) for button in row] for row in markup.inline_keyboard]
    )


def _tagged_fields(method: TelegramMethod[Any]) -> list[str]:
    return [
        name for name in ("text", "caption")
        if isinstance(getattr(method, name, None), str) and "<tg-emoji" in getattr(method, name)
    ]


def _has_button_icons(method: TelegramMethod[Any]) -> bool:
    markup = getattr(method, "reply_markup", None)
    return isinstance(markup, InlineKeyboardMarkup) and any(
        button.icon_custom_emoji_id for row in markup.inline_keyboard for button in row
    )


def render(method: TelegramMethod[Any], level: int) -> TelegramMethod[Any]:
    """A copy of the request with as much custom emoji as ``level`` allows."""
    update: dict[str, Any] = {}
    if level >= NO_BUTTON_ICONS and _has_button_icons(method):
        update["reply_markup"] = plain_keyboard(method.reply_markup)  # type: ignore[attr-defined]
    if level >= PLAIN:
        update.update({name: plain(getattr(method, name)) for name in _tagged_fields(method)})
    return method.model_copy(update=update) if update else method


def _shown_as_ordinary(result: Any) -> bool:
    """True when Telegram accepted the message but left no custom emoji in it."""
    if not isinstance(result, Message):
        return False
    entities = (result.entities or []) + (result.caption_entities or [])
    return not any(entity.type == "custom_emoji" for entity in entities)


class PremiumEmojiGuard(BaseRequestMiddleware):
    """Sends custom emoji while Telegram shows them and ordinary ones while it does not."""

    def __init__(self, enabled: bool = True, retry_seconds: float = RETRY_SECONDS) -> None:
        self.enabled = enabled
        self.retry_seconds = retry_seconds
        self.level = FULL
        self._lowered_at = 0.0

    def _current_level(self) -> int:
        if not self.enabled:
            return PLAIN
        if self.level != FULL and time.monotonic() - self._lowered_at >= self.retry_seconds:
            self.level = FULL      # the owner may have subscribed to Premium since: try again
        return self.level

    def _lower(self, level: int, reason: str) -> None:
        log.info(
            "Custom emoji: %s; using %s for the next %.0f min",
            reason,
            "ordinary emoji" if level == PLAIN else "buttons without custom icons",
            self.retry_seconds / 60,
        )
        self.level, self._lowered_at = level, time.monotonic()

    async def __call__(
        self,
        make_request: NextRequestMiddlewareType[Any],
        bot: Bot,
        method: TelegramMethod[Any],
    ) -> Any:
        has_text, has_icons = bool(_tagged_fields(method)), _has_button_icons(method)
        if not (has_text or has_icons):
            return await make_request(bot, method)

        # Each next attempt removes something the previous one still had.
        start = self._current_level()
        levels = [start]
        if start < NO_BUTTON_ICONS and has_icons:
            levels.append(NO_BUTTON_ICONS)
        if start < PLAIN and has_text:
            levels.append(PLAIN)

        first_error: TelegramBadRequest | None = None
        for level in levels:
            try:
                result = await make_request(bot, render(method, level))
            except TelegramBadRequest as exc:
                if "not modified" in str(exc).lower():   # nothing to do with emoji
                    raise
                first_error = first_error or exc
                continue
            if level > start:
                # It went through only without custom emoji, so they were the reason.
                self._lower(level, f"Telegram refused them ({first_error})")
            elif level < PLAIN and has_text and _shown_as_ordinary(result):
                self._lower(PLAIN, "Telegram shows ordinary emoji instead (the bot's owner has no Telegram Premium)")
            return result
        assert first_error is not None
        raise first_error
