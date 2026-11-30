"""End-to-end tests: real handlers + real ffmpeg, with Telegram and ElevenLabs faked.

Telegram is replaced by an in-process aiogram session that records every API call;
ElevenLabs is a small aiohttp server on localhost that mimics the endpoints the bot uses.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, AsyncGenerator

import pytest
from aiohttp import web
from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.methods import (
    AnswerCallbackQuery,
    DeleteMessage,
    EditMessageText,
    GetFile,
    SendAudio,
    SendChatAction,
    SendMessage,
    SendVoice,
)
from aiogram.types import File, Message, Update

from bot.__main__ import build_dispatcher
from bot.config import Settings
from bot.elevenlabs import ElevenLabsClient

USER_ID = 111
OTHER_USER_ID = 222


# --------------------------------------------------------------------------- fake Telegram


class FakeTelegram(BaseSession):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[Any] = []
        self.files: dict[str, bytes] = {}
        self._ids = itertools.count(5000)

    async def close(self) -> None:
        pass

    def _message(self, bot: Bot, chat_id: int, **extra: Any) -> Message:
        data = {
            "message_id": next(self._ids),
            "date": 1_764_000_000,
            "chat": {"id": chat_id, "type": "private"},
            **extra,
        }
        return Message.model_validate(data, context={"bot": bot})

    async def make_request(self, bot: Bot, method: Any, timeout: int | None = None) -> Any:
        self.calls.append(method)
        if isinstance(method, GetFile):
            return File(file_id=method.file_id, file_unique_id="u", file_path=f"files/{method.file_id}")
        if isinstance(method, SendMessage):
            return self._message(bot, method.chat_id, text=method.text)
        if isinstance(method, EditMessageText):
            return self._message(bot, method.chat_id, text=method.text)
        if isinstance(method, (SendAudio, SendVoice)):
            return self._message(bot, method.chat_id)
        if isinstance(method, (DeleteMessage, AnswerCallbackQuery, SendChatAction)):
            return True
        raise AssertionError(f"Unexpected Telegram call: {type(method).__name__}")

    async def stream_content(
        self,
        url: str,
        headers: dict[str, Any] | None = None,
        timeout: int = 30,
        chunk_size: int = 65536,
        raise_for_status: bool = True,
    ) -> AsyncGenerator[bytes, None]:
        yield self.files[url.rsplit("/", 1)[-1]]

    # helpers for assertions
    def texts(self) -> list[str]:
        return [c.text for c in self.calls if isinstance(c, (SendMessage, EditMessageText))]

    def last_text(self) -> str:
        return self.texts()[-1]

    def of(self, kind: type) -> list[Any]:
        return [c for c in self.calls if isinstance(c, kind)]


# --------------------------------------------------------------------------- fake ElevenLabs


class FakeElevenLabs:
    API_KEY = "test-key"

    def __init__(self, tts_audio: bytes) -> None:
        self.tts_audio = tts_audio
        self.voices: dict[str, str] = {}  # voice_id -> name
        self.ids = itertools.count(1)
        self.requests: list[dict[str, Any]] = []
        self.fail_next: dict[str, tuple[int, dict[str, Any]]] = {}  # op -> (status, body)
        app = web.Application()
        app.router.add_post("/v1/voices/add", self.add)
        app.router.add_get("/v2/voices", self.search)
        app.router.add_delete("/v1/voices/{voice_id}", self.delete)
        app.router.add_post("/v1/text-to-speech/{voice_id}", self.tts)
        self.app = app

    def _check(self, request: web.Request, op: str) -> web.Response | None:
        assert request.headers.get("xi-api-key") == self.API_KEY
        if op in self.fail_next:
            status, body = self.fail_next.pop(op)
            return web.json_response(body, status=status)
        return None

    async def add(self, request: web.Request) -> web.Response:
        if (err := self._check(request, "add")) is not None:
            return err
        form = await request.post()
        upload = form["files"]
        audio = upload.file.read()
        self.requests.append(
            {
                "op": "add",
                "name": form["name"],
                "remove_background_noise": form["remove_background_noise"],
                "filename": upload.filename,
                "content_type": upload.content_type,
                "size": len(audio),
                "head": audio[:3],
            }
        )
        voice_id = f"voice{next(self.ids)}"
        self.voices[voice_id] = str(form["name"])
        return web.json_response({"voice_id": voice_id, "requires_verification": False})

    async def search(self, request: web.Request) -> web.Response:
        if (err := self._check(request, "search")) is not None:
            return err
        q = request.query
        self.requests.append({"op": "search", **q})
        found = [
            {"voice_id": vid, "name": name, "category": "cloned"}
            for vid, name in self.voices.items()
            if q.get("search", "") in name  # fuzzy, like the real API: "tg-1" matches "tg-11"
        ]
        return web.json_response(
            {"voices": found, "has_more": False, "total_count": len(found), "next_page_token": None}
        )

    async def delete(self, request: web.Request) -> web.Response:
        if (err := self._check(request, "delete")) is not None:
            return err
        voice_id = request.match_info["voice_id"]
        self.requests.append({"op": "delete", "voice_id": voice_id})
        if self.voices.pop(voice_id, None) is None:
            return web.json_response({"detail": {"status": "voice_not_found", "message": "nope"}}, status=404)
        return web.json_response({"status": "ok"})

    async def tts(self, request: web.Request) -> web.Response:
        if (err := self._check(request, "tts")) is not None:
            return err
        voice_id = request.match_info["voice_id"]
        body = await request.json()
        self.requests.append({"op": "tts", "voice_id": voice_id, "query": dict(request.query), **body})
        if voice_id not in self.voices:
            return web.json_response(
                {"detail": {"status": "voice_not_found", "message": "A voice with that ID does not exist."}},
                status=404,
            )
        return web.Response(body=self.tts_audio, content_type="audio/mpeg")

    def ops(self, op: str) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["op"] == op]


# --------------------------------------------------------------------------- harness


class Harness:
    def __init__(self, settings: Settings, fake_el: FakeElevenLabs) -> None:
        self.tg = FakeTelegram()
        self.el = fake_el
        self.bot = Bot("42:TEST", session=self.tg)
        self.client = ElevenLabsClient(settings.elevenlabs_api_key, settings.elevenlabs_base_url)
        self.dp = build_dispatcher(settings, self.client)
        self.update_ids = itertools.count(1)
        self.msg_ids = itertools.count(1)

    async def feed(self, payload: dict[str, Any]) -> None:
        update = Update.model_validate(
            {"update_id": next(self.update_ids), **payload}, context={"bot": self.bot}
        )
        await self.dp.feed_update(self.bot, update)

    def _msg(self, user_id: int, **content: Any) -> dict[str, Any]:
        return {
            "message_id": next(self.msg_ids),
            "date": 1_764_000_000,
            "chat": {"id": user_id, "type": "private"},
            "from": {"id": user_id, "is_bot": False, "first_name": "Test", "username": "tester"},
            **content,
        }

    async def send_text(self, text: str, user_id: int = USER_ID) -> None:
        entities = (
            [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
            if text.startswith("/")
            else None
        )
        msg = self._msg(user_id, text=text)
        if entities:
            msg["entities"] = entities
        await self.feed({"message": msg})

    async def send_video(self, path: Path, user_id: int = USER_ID, file_size: int | None = None) -> None:
        file_id = f"vid{next(self.msg_ids)}"
        self.tg.files[file_id] = path.read_bytes()
        video = {
            "file_id": file_id,
            "file_unique_id": file_id,
            "width": 160,
            "height": 120,
            "duration": 8,
            "file_name": path.name,
            "mime_type": "video/mp4",
            "file_size": file_size or path.stat().st_size,
        }
        await self.feed({"message": self._msg(user_id, video=video)})

    async def send_voice(self, path: Path, user_id: int = USER_ID) -> None:
        file_id = f"voice{next(self.msg_ids)}"
        self.tg.files[file_id] = path.read_bytes()
        voice = {"file_id": file_id, "file_unique_id": file_id, "duration": 2, "file_size": path.stat().st_size}
        await self.feed({"message": self._msg(user_id, voice=voice)})

    async def press(self, data: str, user_id: int = USER_ID, inaccessible: bool = False) -> None:
        message = self._msg(user_id, text="prompt")
        if inaccessible:  # Telegram sends date=0 for messages older than 48 h
            message = {"chat": message["chat"], "message_id": message["message_id"], "date": 0}
        await self.feed(
            {
                "callback_query": {
                    "id": str(next(self.update_ids)),
                    "from": {"id": user_id, "is_bot": False, "first_name": "Test", "username": "tester"},
                    "chat_instance": "ci",
                    "data": data,
                    "message": message,
                }
            }
        )

    async def close(self) -> None:
        await self.client.close()


@pytest.fixture
async def el_server(tts_mp3: bytes) -> AsyncGenerator[tuple[FakeElevenLabs, str], None]:
    fake = FakeElevenLabs(tts_mp3)
    runner = web.AppRunner(fake.app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    yield fake, f"http://127.0.0.1:{port}"
    await runner.cleanup()


@pytest.fixture
def base_settings(el_server: tuple[FakeElevenLabs, str]) -> Settings:
    return Settings(
        telegram_token="42:TEST",
        elevenlabs_api_key=FakeElevenLabs.API_KEY,
        elevenlabs_base_url=el_server[1],
    )


@pytest.fixture
async def h(base_settings: Settings, el_server: tuple[FakeElevenLabs, str]) -> AsyncGenerator[Harness, None]:
    harness = Harness(base_settings, el_server[0])
    yield harness
    await harness.close()


async def clone(h: Harness, video: Path, user_id: int = USER_ID) -> None:
    await h.send_video(video, user_id=user_id)
    await h.press("consent:yes", user_id=user_id)


# --------------------------------------------------------------------------- tests


async def test_start_explains_usage(h: Harness) -> None:
    await h.send_text("/start")
    assert "4000" in h.tg.last_text()
    assert "видео" in h.tg.last_text()


async def test_text_before_voice_asks_for_sample(h: Harness) -> None:
    await h.send_text("Привет")
    assert "Сначала пришлите видео" in h.tg.last_text()
    assert h.el.ops("tts") == []


async def test_full_flow_video_then_text(h: Harness, video_with_audio: Path, tts_mp3: bytes) -> None:
    await h.send_video(video_with_audio)
    prompt = h.tg.of(SendMessage)[-1]
    assert "Образец готов: 8 сек" in prompt.text
    buttons = [b.callback_data for row in prompt.reply_markup.inline_keyboard for b in row]
    assert buttons == ["consent:yes", "consent:no"]
    assert h.el.ops("add") == []  # nothing is cloned before consent

    await h.press("consent:yes")
    [add] = h.el.ops("add")
    assert add["name"] == f"tg-{USER_ID}"
    assert add["content_type"] == "audio/mpeg"
    assert add["remove_background_noise"] == "false"
    assert add["size"] > 10_000
    assert "Голос клонирован" in h.tg.last_text()

    text = "Привет! Это проверка клонированного голоса. " * 90
    text = text[:4000]
    await h.send_text(text)
    [tts] = h.el.ops("tts")
    assert tts["voice_id"] == "voice1"
    assert tts["text"] == text.strip()
    assert tts["model_id"] == "eleven_multilingual_v2"
    assert tts["query"] == {"output_format": "mp3_44100_128"}
    assert tts["voice_settings"]["similarity_boost"] == 0.85
    [audio] = h.tg.of(SendAudio)
    assert audio.audio.data == tts_mp3
    assert audio.title.startswith("Привет! Это проверка")
    assert h.tg.of(DeleteMessage)  # progress message removed


async def test_voice_is_found_again_after_restart(
    base_settings: Settings, el_server: tuple[FakeElevenLabs, str], video_with_audio: Path
) -> None:
    first = Harness(base_settings, el_server[0])
    await clone(first, video_with_audio)
    await first.close()

    second = Harness(base_settings, el_server[0])  # fresh process: empty cache
    await second.send_text("Снова привет")
    assert second.tg.of(SendAudio)
    assert el_server[0].ops("tts")[-1]["voice_id"] == "voice1"
    await second.close()


async def test_text_over_limit_is_rejected(h: Harness, video_with_audio: Path) -> None:
    await clone(h, video_with_audio)
    await h.send_text("а" * 4001)
    assert "4001 символов" in h.tg.last_text()
    assert h.el.ops("tts") == []


async def test_new_video_replaces_old_voice(h: Harness, video_with_audio: Path) -> None:
    await clone(h, video_with_audio)
    await clone(h, video_with_audio)
    assert [d["voice_id"] for d in h.el.ops("delete")] == ["voice1"]
    assert h.el.voices == {"voice2": f"tg-{USER_ID}"}
    await h.send_text("Текст")
    assert h.el.ops("tts")[-1]["voice_id"] == "voice2"


async def test_similar_user_ids_do_not_collide(
    base_settings: Settings, el_server: tuple[FakeElevenLabs, str], video_with_audio: Path
) -> None:
    h = Harness(base_settings, el_server[0])
    await clone(h, video_with_audio, user_id=1111)  # "tg-111" is a substring of "tg-1111"
    await h.send_text("Привет", user_id=111)
    assert "Сначала пришлите видео" in h.tg.last_text()
    await h.close()


async def test_cancel_consent_does_not_clone(h: Harness, video_with_audio: Path) -> None:
    await h.send_video(video_with_audio)
    await h.press("consent:no")
    assert "Отменено" in h.tg.last_text()
    await h.press("consent:yes")
    assert "устарел" in h.tg.last_text()
    assert h.el.ops("add") == []


async def test_consent_on_old_message_still_works(h: Harness, video_with_audio: Path) -> None:
    await h.send_video(video_with_audio)
    await h.press("consent:yes", inaccessible=True)
    assert h.tg.of(EditMessageText)[-1].text.startswith("✅")
    assert h.el.ops("add")


async def test_too_short_sample(h: Harness, short_voice: Path) -> None:
    await h.send_voice(short_voice)
    assert "мало для клонирования" in h.tg.last_text()


async def test_video_without_sound(h: Harness, video_without_audio: Path) -> None:
    await h.send_video(video_without_audio)
    assert "нет звуковой дорожки" in h.tg.last_text()


async def test_file_over_20mb_is_rejected_before_download(h: Harness, video_with_audio: Path) -> None:
    await h.send_video(video_with_audio, file_size=25 * 1024 * 1024)
    assert "20 МБ" in h.tg.last_text()
    assert h.tg.of(GetFile) == []


async def test_plan_without_cloning_is_explained(h: Harness, video_with_audio: Path) -> None:
    await h.send_video(video_with_audio)
    h.el.fail_next["add"] = (
        401,
        {"detail": {"status": "can_not_use_instant_voice_cloning", "message": "Upgrade your plan"}},
    )
    await h.press("consent:yes")
    assert "Starter" in h.tg.last_text()


async def test_quota_exceeded_is_explained(h: Harness, video_with_audio: Path) -> None:
    await clone(h, video_with_audio)
    h.el.fail_next["tts"] = (
        401, {"detail": {"status": "quota_exceeded", "message": "This request exceeds your quota"}}
    )
    await h.send_text("Привет")
    assert "закончились символы" in h.tg.last_text()


async def test_voice_deleted_on_elevenlabs_side(h: Harness, video_with_audio: Path) -> None:
    await clone(h, video_with_audio)
    h.el.voices.clear()  # someone deleted it in the ElevenLabs dashboard
    await h.send_text("Привет")
    assert "не найден" in h.tg.last_text()
    await h.send_text("Привет")
    assert "Сначала пришлите видео" in h.tg.last_text()


async def test_delete_command(h: Harness, video_with_audio: Path) -> None:
    await clone(h, video_with_audio)
    await h.send_text("/voice")
    assert "Голос сохранён" in h.tg.last_text()
    await h.send_text("/delete")
    assert "удалён" in h.tg.last_text()
    assert h.el.voices == {}
    await h.send_text("Привет")
    assert "Сначала пришлите видео" in h.tg.last_text()


async def test_allowlist_blocks_strangers(
    base_settings: Settings, el_server: tuple[FakeElevenLabs, str], video_with_audio: Path
) -> None:
    h = Harness(replace(base_settings, allowed_user_ids=frozenset({USER_ID})), el_server[0])
    await h.send_text("Привет", user_id=OTHER_USER_ID)
    assert "приватный" in h.tg.last_text() and str(OTHER_USER_ID) in h.tg.last_text()
    await h.send_video(video_with_audio, user_id=OTHER_USER_ID)
    assert h.tg.of(GetFile) == []
    await h.send_text("/start", user_id=USER_ID)
    assert "Привет! Я клонирую голос" in h.tg.last_text()
    await h.close()


async def test_send_as_voice_message(
    base_settings: Settings, el_server: tuple[FakeElevenLabs, str], video_with_audio: Path
) -> None:
    h = Harness(replace(base_settings, send_as="voice"), el_server[0])
    await clone(h, video_with_audio)
    await h.send_text("Голосовое сообщение")
    [voice] = h.tg.of(SendVoice)
    assert voice.voice.data[:4] == b"OggS"
    await h.close()


def test_error_parsing_variants() -> None:
    from bot.elevenlabs import _parse_error

    e = _parse_error(400, json.dumps({"detail": {"status": "voice_limit_reached", "message": "Too many"}}).encode())
    assert (e.code, e.message) == ("voice_limit_reached", "Too many")
    e = _parse_error(422, json.dumps({"detail": [{"loc": ["body", "text"], "msg": "field required"}]}).encode())
    assert e.message == "field required"
    e = _parse_error(502, b"<html>Bad gateway</html>")
    assert e.http_status == 502 and "Bad gateway" in e.message


async def test_works_without_elevenlabs_key(
    base_settings: Settings, el_server: tuple[FakeElevenLabs, str], video_with_audio: Path
) -> None:
    h = Harness(replace(base_settings, elevenlabs_api_key=""), el_server[0])
    await h.send_text("/start")
    assert "Привет! Я клонирую голос" in h.tg.last_text()
    await h.send_video(video_with_audio)
    await h.press("consent:yes")
    assert "не добавил ключ ElevenLabs" in h.tg.last_text()
    await h.send_text("Привет")
    assert "не добавил ключ ElevenLabs" in h.tg.last_text()
    assert el_server[0].requests == []
    await h.close()
