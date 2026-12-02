"""Premium (custom) emoji: markup, buttons, and the fallback when Telegram refuses them."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from aiogram.methods import AnswerCallbackQuery, EditMessageText, SendDocument, SendMessage

from bot import texts
from bot.config import Settings
from bot.premium import FULL, NO_BUTTON_ICONS, PLAIN, Icon, plain, plain_keyboard

from .test_flow import USER_ID, FakeEngine, Harness, clone

TAG = "<tg-emoji"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(telegram_token="42:TEST", data_dir=tmp_path / "data")


@pytest.fixture
def h(settings: Settings, tts_wav: Path) -> Harness:
    return Harness(settings, FakeEngine(tts_wav))


def guard(h: Harness) -> Any:
    return h.tg.middleware._middlewares[-1]


def icons(message: Any) -> list[str | None]:
    return [b.icon_custom_emoji_id for row in message.reply_markup.inline_keyboard for b in row]


def labels(message: Any) -> list[str]:
    return [b.text for row in message.reply_markup.inline_keyboard for b in row]


def refuse_custom_emoji(method: Any) -> str | None:
    text = (getattr(method, "text", None) or "") + (getattr(method, "caption", None) or "")
    return "Bad Request: custom emoji are not allowed" if TAG in text else None


def refuse_button_icons(method: Any) -> str | None:
    markup = getattr(method, "reply_markup", None)
    return "Bad Request: BUTTON_ICON_INVALID" if markup and any(icons(method)) else None


def test_markup_and_plain_form() -> None:
    icon = Icon("123", "🎙")
    assert str(icon) == '<tg-emoji emoji-id="123">🎙</tg-emoji>'
    assert plain(f"{icon} Голос сохранён. {icon}") == "🎙 Голос сохранён. 🎙"
    button = icon.button("Запись", callback_data="x")
    assert (button.text, button.icon_custom_emoji_id) == ("Запись", "123")
    [[ordinary]] = plain_keyboard(type("M", (), {"inline_keyboard": [[button]]})()).inline_keyboard
    assert (ordinary.text, ordinary.icon_custom_emoji_id, ordinary.callback_data) == ("🎙 Запись", None, "x")


def test_every_message_has_a_readable_plain_form() -> None:
    start = texts.start(4000, 60)
    assert start.count(TAG) == start.count("</tg-emoji>") >= 6
    assert TAG not in plain(start) and plain(start).startswith("🤖 <b>Привет!")
    for value in vars(texts).values():
        if isinstance(value, str):
            assert TAG not in plain(value)


async def test_messages_buttons_and_result_carry_custom_emoji(h: Harness, video_with_audio: Path) -> None:
    await h.send_text("/start")
    assert h.tg.of(SendMessage)[-1].text.startswith(f'<tg-emoji emoji-id="{texts.ROBOT.emoji_id}">🤖</tg-emoji>')

    await h.send_video(video_with_audio)
    prompt = h.tg.of(SendMessage)[-1]
    assert icons(prompt) == [texts.CHECK.emoji_id, texts.CROSS.emoji_id]
    assert labels(prompt) == ["Это мой голос / есть согласие", "Отмена"]

    await h.press("consent:yes")
    await h.send_text("Привет.")
    [sent] = h.tg.of(SendDocument)
    assert sent.caption == f'<tg-emoji emoji-id="{texts.SPEAKER.emoji_id}">🔊</tg-emoji> Озвучка готова'
    assert guard(h).level == FULL


async def test_refused_custom_emoji_are_resent_as_ordinary_ones(h: Harness, video_with_audio: Path) -> None:
    h.tg.rejects = refuse_custom_emoji
    await h.send_text("/start")
    [message] = h.tg.of(SendMessage)                       # delivered on the second attempt
    assert TAG not in message.text and message.text.startswith("🤖 <b>Привет!")
    assert guard(h).level == PLAIN

    h.tg.rejects = lambda method: "must not be retried" if TAG in str(method) else None
    await h.send_video(video_with_audio)                   # from now on nothing custom is even tried
    prompt = h.tg.of(SendMessage)[-1]
    assert prompt.text.startswith("🎙 Образец готов")
    assert icons(prompt) == [None, None]
    assert labels(prompt) == ["✅ Это мой голос / есть согласие", "❌ Отмена"]
    await h.press("consent:yes")
    await h.send_text("Привет.")
    assert h.tg.of(SendDocument)[-1].caption == "🔊 Озвучка готова"


async def test_refused_button_icons_keep_custom_emoji_in_the_text(h: Harness, video_with_audio: Path) -> None:
    h.tg.rejects = refuse_button_icons
    await h.send_video(video_with_audio)
    prompt = h.tg.of(SendMessage)[-1]
    assert TAG in prompt.text
    assert icons(prompt) == [None, None]
    assert labels(prompt) == ["✅ Это мой голос / есть согласие", "❌ Отмена"]
    assert guard(h).level == NO_BUTTON_ICONS


async def test_unrelated_refusal_does_not_switch_custom_emoji_off(h: Harness) -> None:
    h.tg.rejects = lambda method: "Bad Request: chat not found" if isinstance(method, SendMessage) else None
    await h.send_text("/start")                            # fails with and without custom emoji
    assert h.tg.of(SendMessage) == []
    assert guard(h).level == FULL

    h.tg.rejects = lambda method: "Bad Request: message is not modified" if isinstance(method, EditMessageText) else None
    await h.press("consent:no")                            # the edit fails, the bot answers with a new message
    assert TAG in h.tg.of(SendMessage)[-1].text
    assert guard(h).level == FULL


async def test_owner_without_premium_gets_ordinary_emoji_on_buttons_too(h: Harness, video_with_audio: Path) -> None:
    h.tg.owner_has_premium = False                         # Telegram accepts the tags but shows 🤖
    await h.send_text("/start")
    assert TAG in h.tg.of(SendMessage)[-1].text            # the first message is how the bot finds out
    assert guard(h).level == PLAIN

    await h.send_video(video_with_audio)
    prompt = h.tg.of(SendMessage)[-1]
    assert TAG not in prompt.text and icons(prompt) == [None, None]
    assert labels(prompt) == ["✅ Это мой голос / есть согласие", "❌ Отмена"]


async def test_custom_emoji_are_tried_again_later(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    import bot.premium

    clock = [1000.0]
    monkeypatch.setattr(bot.premium.time, "monotonic", lambda: clock[0])
    h.tg.owner_has_premium = False
    await h.send_text("/start")
    await h.send_text("/voice")
    assert TAG not in h.tg.of(SendMessage)[-1].text

    h.tg.owner_has_premium = True                          # the owner subscribes to Premium
    clock[0] += 600
    await h.send_text("/voice")
    assert TAG not in h.tg.of(SendMessage)[-1].text        # not yet: one try an hour
    clock[0] += 3600
    await h.send_text("/voice")
    assert TAG in h.tg.of(SendMessage)[-1].text
    assert guard(h).level == FULL


async def test_premium_emoji_can_be_switched_off(settings: Settings, tts_wav: Path, video_with_audio: Path) -> None:
    h = Harness(replace(settings, premium_emoji=False), FakeEngine(tts_wav))
    await h.send_text("/start")
    await h.send_video(video_with_audio)
    await h.press("consent:yes")
    await h.send_text("Привет.")
    sent = h.tg.of(SendMessage) + h.tg.of(EditMessageText)
    assert sent and all(TAG not in m.text for m in sent)
    prompt, status = [m for m in h.tg.of(SendMessage) if m.reply_markup]
    assert icons(prompt) == [None, None]
    assert labels(prompt) == ["✅ Это мой голос / есть согласие", "❌ Отмена"]
    assert icons(status) == [None] and labels(status) == ["❌ Остановить"]
    assert h.tg.of(SendDocument)[-1].caption == "🔊 Озвучка готова"


async def test_popup_alerts_are_plain_text(h: Harness, video_with_audio: Path) -> None:
    await clone(h, video_with_audio)
    await h.send_video(video_with_audio)
    h.dp["bot_state"].busy.add(USER_ID)
    await h.press("consent:yes")
    alert = h.tg.of(AnswerCallbackQuery)[-1]
    assert alert.show_alert and alert.text.startswith("🕔 Подождите")
