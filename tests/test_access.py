"""Access control: the owner lets people in (and out) from inside Telegram."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from aiogram.methods import AnswerCallbackQuery, EditMessageText, GetFile, SendMessage

from bot.access import AccessStore
from bot.config import Settings

from .test_flow import FakeEngine, Harness

OWNER = 111
GUEST = 222
OTHER = 333


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(telegram_token="42:TEST", data_dir=tmp_path / "data", allowed_user_ids=frozenset({OWNER}))


@pytest.fixture
def h(settings: Settings, tts_wav: Path) -> Harness:
    return Harness(settings, FakeEngine(tts_wav))


def sent_to(h: Harness, chat_id: int) -> list[SendMessage]:
    return [c for c in h.tg.of(SendMessage) if c.chat_id == chat_id]


def buttons(message: SendMessage | EditMessageText) -> list[str]:
    if message.reply_markup is None:
        return []
    return [b.callback_data for row in message.reply_markup.inline_keyboard for b in row]


# --------------------------------------------------------------------------- store


def test_store_rules(tmp_path: Path) -> None:
    store = AccessStore(tmp_path / "access.json", owners=frozenset({OWNER}))
    assert store.is_allowed(OWNER) and store.is_admin(OWNER)
    assert not store.is_allowed(GUEST) and not store.is_admin(GUEST)
    assert store.request(GUEST, "Гость", "guest") is True
    assert store.request(GUEST, "Гость", "guest") is False        # asked already
    assert store.add(GUEST) is True and store.is_allowed(GUEST)
    assert store.users[GUEST]["name"] == "Гость"                    # details kept from the request
    assert store.add(GUEST) is False
    assert store.remove(OWNER) is False and store.is_allowed(OWNER)  # the owner cannot be removed
    assert store.remove(GUEST) is True and not store.is_allowed(GUEST)
    store.deny(GUEST)
    assert store.is_blocked(GUEST)
    assert store.add(GUEST) is True and not store.is_blocked(GUEST)  # the owner can change their mind


def test_store_survives_restart_and_bad_file(tmp_path: Path) -> None:
    path = tmp_path / "data" / "access.json"
    store = AccessStore(path, owners=frozenset({OWNER}))
    store.add(GUEST, "Гость")
    store.deny(OTHER)
    again = AccessStore(path, owners=frozenset({OWNER}))
    assert again.is_allowed(GUEST) and again.is_blocked(OTHER)
    path.write_text("{ not json")
    broken = AccessStore(path, owners=frozenset({OWNER}))
    assert broken.is_allowed(OWNER) and not broken.is_allowed(GUEST)


def test_no_owner_means_open_bot(tmp_path: Path) -> None:
    store = AccessStore(tmp_path / "a.json", owners=frozenset())
    assert store.open_to_everyone and store.is_allowed(GUEST) and not store.is_admin(GUEST)


def test_separate_admins(tmp_path: Path) -> None:
    store = AccessStore(tmp_path / "a.json", owners=frozenset({OWNER, OTHER}), admins=frozenset({OWNER}))
    assert store.is_allowed(OTHER) and not store.is_admin(OTHER) and store.is_admin(OWNER)


# --------------------------------------------------------------------------- in Telegram


async def test_stranger_request_goes_to_owner(h: Harness, video_with_audio: Path) -> None:
    await h.send_text("Привет", user_id=GUEST)
    assert "приватный" in sent_to(h, GUEST)[-1].text and "заявку" in sent_to(h, GUEST)[-1].text
    [request] = sent_to(h, OWNER)
    assert "Test" in request.text and "@tester" in request.text and str(GUEST) in request.text
    assert buttons(request) == [f"access:allow:{GUEST}", f"access:deny:{GUEST}"]

    await h.send_text("Ну пожалуйста", user_id=GUEST)             # asking again does not spam the owner
    assert "уже у владельца" in sent_to(h, GUEST)[-1].text
    assert len(sent_to(h, OWNER)) == 1

    await h.send_video(video_with_audio, user_id=GUEST)           # and nothing is processed meanwhile
    assert h.tg.of(GetFile) == []


async def test_owner_allows_with_one_tap(h: Harness) -> None:
    await h.send_text("Привет", user_id=GUEST)
    await h.press(f"access:allow:{GUEST}", user_id=OWNER)
    assert "Доступ открыт" in h.tg.of(EditMessageText)[-1].text
    assert "открыл вам доступ" in sent_to(h, GUEST)[-1].text

    await h.send_text("/start", user_id=GUEST)
    assert "Привет! Я клонирую голос" in sent_to(h, GUEST)[-1].text


async def test_owner_denies_and_stranger_is_ignored(h: Harness) -> None:
    await h.send_text("Привет", user_id=GUEST)
    await h.press(f"access:deny:{GUEST}", user_id=OWNER)
    assert "Отклонено" in h.tg.of(EditMessageText)[-1].text
    before = len(h.tg.calls)
    await h.send_text("Эй!", user_id=GUEST)
    await h.send_text("/start", user_id=GUEST)
    assert len(h.tg.calls) == before                              # silence: no replies, no new requests

    await h.send_text(f"/add {GUEST}", user_id=OWNER)             # the owner changed their mind
    await h.send_text("/start", user_id=GUEST)
    assert "Привет! Я клонирую голос" in sent_to(h, GUEST)[-1].text


async def test_users_list_and_remove(h: Harness) -> None:
    await h.send_text("Привет", user_id=GUEST)
    await h.press(f"access:allow:{GUEST}", user_id=OWNER)
    await h.send_text("/users", user_id=OWNER)
    listing = sent_to(h, OWNER)[-1]
    assert "Владелец" in listing.text and str(OWNER) in listing.text and str(GUEST) in listing.text
    assert buttons(listing) == [f"access:remove:{GUEST}"]

    await h.press(f"access:remove:{GUEST}", user_id=OWNER)
    updated = h.tg.of(EditMessageText)[-1]
    assert "Пока никого не добавлено" in updated.text and buttons(updated) == []
    assert "закрыл вам доступ" in sent_to(h, GUEST)[-1].text
    await h.send_text("/start", user_id=GUEST)
    assert "приватный" in sent_to(h, GUEST)[-1].text              # back to asking for access


async def test_add_and_remove_by_id(h: Harness) -> None:
    await h.send_text("/add", user_id=OWNER)
    assert "/add 123456789" in sent_to(h, OWNER)[-1].text
    await h.send_text(f"/add {OTHER}", user_id=OWNER)
    assert "Доступ открыт" in sent_to(h, OWNER)[-1].text
    await h.send_text(f"/add {OTHER}", user_id=OWNER)
    assert "уже есть доступ" in sent_to(h, OWNER)[-1].text
    await h.send_text("/start", user_id=OTHER)
    assert "Привет! Я клонирую голос" in sent_to(h, OTHER)[-1].text
    await h.send_text(f"/remove {OTHER}", user_id=OWNER)
    assert "Доступ закрыт" in sent_to(h, OWNER)[-1].text
    await h.send_text(f"/remove {OWNER}", user_id=OWNER)
    assert "владельца удалить нельзя" in sent_to(h, OWNER)[-1].text
    await h.send_text("/start", user_id=OWNER)
    assert "Привет! Я клонирую голос" in sent_to(h, OWNER)[-1].text


async def test_guests_cannot_manage_access(h: Harness) -> None:
    await h.send_text(f"/add {GUEST}", user_id=OWNER)
    await h.send_text("Привет", user_id=OTHER)                    # OTHER asks for access
    await h.press(f"access:allow:{OTHER}", user_id=GUEST)         # an ordinary user taps the button
    assert h.tg.of(AnswerCallbackQuery)[-1].show_alert is True
    await h.send_text(f"/add {OTHER}", user_id=GUEST)
    assert "только владельцу" in sent_to(h, GUEST)[-1].text
    await h.send_text("/users", user_id=GUEST)
    assert "только владельцу" in sent_to(h, GUEST)[-1].text
    await h.send_text("/start", user_id=OTHER)
    assert "уже у владельца" in sent_to(h, OTHER)[-1].text        # still not allowed


async def test_access_survives_restart(settings: Settings, tts_wav: Path) -> None:
    first = Harness(settings, FakeEngine(tts_wav))
    await first.send_text(f"/add {GUEST}", user_id=OWNER)
    second = Harness(settings, FakeEngine(tts_wav))               # new process, same data directory
    await second.send_text("/start", user_id=GUEST)
    assert "Привет! Я клонирую голос" in sent_to(second, GUEST)[-1].text


async def test_open_bot_has_no_requests(settings: Settings, tts_wav: Path) -> None:
    h = Harness(replace(settings, allowed_user_ids=frozenset()), FakeEngine(tts_wav))
    await h.send_text("/start", user_id=GUEST)
    assert "Привет! Я клонирую голос" in sent_to(h, GUEST)[-1].text
    await h.send_text("/users", user_id=GUEST)
    assert "открыт для всех" in sent_to(h, GUEST)[-1].text
