"""The mini app's server: who may call it, and what choosing a voice does."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from pathlib import Path
from urllib.parse import urlencode

import pytest
from aiogram.methods import SendMessage
from aiohttp.test_utils import TestClient, TestServer

from bot import webapp
from bot.config import Settings

from .test_flow import OTHER_USER_ID, USER_ID, FakeEngine, Harness

TOKEN = "42:TEST"


def signed(user_id: int, token: str = TOKEN, age: int = 0) -> str:
    """initData the way Telegram builds it for a mini app."""
    fields = {"auth_date": str(int(time.time()) - age), "query_id": "AAE", "user": json.dumps({"id": user_id, "first_name": "Тест"})}
    check = "\n".join(f"{k}={v}" for k, v in sorted(fields.items()))
    secret = hmac.new(b"WebAppData", token.encode(), hashlib.sha256).digest()
    fields["hash"] = hmac.new(secret, check.encode(), hashlib.sha256).hexdigest()
    return urlencode(fields)


def test_only_data_signed_by_telegram_is_trusted() -> None:
    assert webapp.verify_init_data(signed(USER_ID), TOKEN)["id"] == USER_ID
    assert webapp.verify_init_data(signed(USER_ID, token="43:OTHER"), TOKEN) is None       # another bot's signature
    assert webapp.verify_init_data(signed(USER_ID, age=2 * 24 * 3600), TOKEN) is None      # stale
    tampered = signed(USER_ID).replace(f"%22id%22%3A+{USER_ID}", f"%22id%22%3A+{OTHER_USER_ID}")
    assert tampered != signed(USER_ID) and webapp.verify_init_data(tampered, TOKEN) is None
    for junk in ("", "hash=abc", "user=%7B%7D", "a&b&&", "hash=" + "0" * 64 + "&user=%7B%22id%22%3A1%7D"):
        assert webapp.verify_init_data(junk, TOKEN) is None


@pytest.fixture
async def site(voice_catalog: Path, tmp_path: Path, tts_wav: Path):
    settings = Settings(telegram_token=TOKEN, data_dir=tmp_path / "data", allowed_user_ids=frozenset({USER_ID}))
    h = Harness(settings, FakeEngine(tts_wav))
    app = webapp.create_app(h.bot, h.engine, h.dp["access"], TOKEN)
    async with TestClient(TestServer(app)) as client:
        yield client, h


async def test_page_voices_and_samples_are_served(site) -> None:
    client, _ = site
    page = await client.get("/")
    assert page.status == 200 and "telegram-web-app.js" in await page.text()
    assert (await (await client.get("/health")).text()) == "ok"
    voices = await (await client.get("/api/voices")).json()
    assert voices == [
        {"id": "maxim", "name": "Максим", "about": "низкий и спокойный", "preview": "preview/maxim.mp3"},
        {"id": "artem", "name": "Артём", "about": "мягкий и тёплый", "preview": "preview/artem.mp3"},
    ]
    sample = await client.get("/preview/maxim.mp3")
    assert sample.status == 200 and (await sample.read()).startswith(b"ID3 fake sample of maxim")
    for missing in ("/preview/ghost.mp3", "/preview/..%2Fvoices.json.mp3", "/voices.json", "/preview/maxim.wav"):
        assert (await client.get(missing)).status == 404


async def test_choosing_a_voice_sets_it_and_tells_the_chat(site) -> None:
    client, h = site
    state = await (await client.post("/api/state", json={"initData": signed(USER_ID)})).json()
    assert state == {"selected": None, "has_own": False}

    answer = await client.post("/api/select", json={"initData": signed(USER_ID), "voice": "artem"})
    assert answer.status == 200 and (await answer.json()) == {"selected": "artem", "has_own": False}
    assert h.engine.selected == {USER_ID: "artem"}
    [message] = h.tg.of(SendMessage)
    assert message.chat_id == USER_ID and "Артём" in message.text

    assert (await client.post("/api/select", json={"initData": signed(USER_ID), "voice": "ghost"})).status == 404
    assert (await client.post("/api/select", json={"initData": signed(USER_ID), "voice": "own"})).status == 409
    h.engine.voices[USER_ID] = 1                                             # now there is a cloned voice
    answer = await client.post("/api/select", json={"initData": signed(USER_ID), "voice": "own"})
    assert (await answer.json()) == {"selected": "own", "has_own": True} and h.engine.selected == {}


async def test_strangers_and_forgeries_are_refused(site) -> None:
    client, h = site
    cases = [
        ({"initData": signed(OTHER_USER_ID), "voice": "maxim"}, 403),           # a real Telegram user without access
        ({"initData": signed(USER_ID, token="43:OTHER"), "voice": "maxim"}, 401),
        ({"initData": "", "voice": "maxim"}, 401),
        ({"voice": "maxim"}, 401),
    ]
    for body, status in cases:
        assert (await client.post("/api/select", json=body)).status == status
        assert (await client.post("/api/state", json=body)).status == status
    assert (await client.post("/api/select", data=b"not json", headers={"Content-Type": "application/json"})).status == 400
    assert h.engine.selected == {} and not h.tg.of(SendMessage)
