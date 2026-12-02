"""End-to-end tests of the bot logic: real handlers + real ffmpeg, Telegram faked.

The voice engine is replaced by ``FakeEngine`` here so these tests run in seconds;
``test_real_engine.py`` runs the same flow with the real models.
"""

from __future__ import annotations

import asyncio
import itertools
import re
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, AsyncGenerator

import pytest
from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import (
    AnswerCallbackQuery,
    DeleteMessage,
    EditMessageText,
    GetFile,
    SendAudio,
    SendChatAction,
    SendDocument,
    SendMessage,
    SendVoice,
)
from aiogram.types import File, Message, Update

from bot import presets
from bot.__main__ import build_bot, build_dispatcher
from bot.audio import probe_duration
from bot.config import Settings
from bot.engine import EngineError
from bot.premium import plain

USER_ID = 111
OTHER_USER_ID = 222


# --------------------------------------------------------------------------- fake Telegram


class FakeTelegram(BaseSession):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[Any] = []
        self.files: dict[str, bytes] = {}
        self.rejects: Any = None  # callable(method) -> error text, to imitate a Telegram refusal
        self.owner_has_premium = True  # False: custom emoji quietly become ordinary ones
        self._ids = itertools.count(5000)

    async def close(self) -> None:
        pass

    def _shown(self, text: str | None, field: str = "text") -> dict[str, Any]:
        """The text as Telegram returns it: tags become ``custom_emoji`` entities."""
        if text is None:
            return {}
        ids = re.findall(r'<tg-emoji emoji-id="(\d+)">', text) if self.owner_has_premium else []
        entities = [{"type": "custom_emoji", "offset": i, "length": 2, "custom_emoji_id": e} for i, e in enumerate(ids)]
        return {field: plain(text), ("entities" if field == "text" else "caption_entities"): entities}

    def _message(self, bot: Bot, chat_id: int, **extra: Any) -> Message:
        data = {
            "message_id": next(self._ids),
            "date": 1_764_000_000,
            "chat": {"id": chat_id, "type": "private"},
            **extra,
        }
        return Message.model_validate(data, context={"bot": bot})

    async def make_request(self, bot: Bot, method: Any, timeout: int | None = None) -> Any:
        if self.rejects and (reason := self.rejects(method)):
            raise TelegramBadRequest(method=method, message=reason)
        self.calls.append(method)
        if isinstance(method, GetFile):
            return File(file_id=method.file_id, file_unique_id="u", file_path=f"files/{method.file_id}")
        if isinstance(method, (SendMessage, EditMessageText)):
            return self._message(bot, method.chat_id, **self._shown(method.text))
        if isinstance(method, (SendDocument, SendAudio, SendVoice)):
            return self._message(bot, method.chat_id, **self._shown(method.caption, "caption"))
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

    def texts(self) -> list[str]:
        """Texts as people without Telegram Premium see them (ordinary emoji)."""
        return [plain(c.text) for c in self.calls if isinstance(c, (SendMessage, EditMessageText))]

    def last_text(self) -> str:
        return self.texts()[-1]

    def of(self, kind: type) -> list[Any]:
        return [c for c in self.calls if isinstance(c, kind)]


# --------------------------------------------------------------------------- fake engine


class FakeEngine:
    """Same interface as VoiceEngine; 'speaks' each sentence as a 1.5 s tone."""

    def __init__(self, chunk_wav: Path) -> None:
        self.chunk_wav = chunk_wav
        self.voices: dict[int, int] = {}  # user id -> sample size in bytes
        self.loaded = True
        self.queue_length = 0
        self.clone_calls: list[tuple[int, bytes]] = []
        self.synth_calls: list[tuple[int, str]] = []
        self.fail_next: Exception | None = None
        self.music_in_sample = False
        self.selected: dict[int, str] = {}  # user id -> ready-made voice

    def has_own_voice(self, user_id: int) -> bool:
        return user_id in self.voices

    def selected_preset(self, user_id: int) -> Any:
        return presets.get(self.selected.get(user_id, ""))

    def select_preset(self, user_id: int, preset_id: str) -> Any:
        preset = presets.get(preset_id)
        if preset is None:
            raise EngineError("Такого голоса нет.")
        self.selected[user_id] = preset.id
        return preset

    def select_own(self, user_id: int) -> bool:
        if user_id not in self.voices:
            return False
        self.selected.pop(user_id, None)
        return True

    def has_voice(self, user_id: int) -> bool:
        return user_id in self.voices or user_id in self.selected

    def estimate_seconds(self, text: str) -> float:
        return 3.0 + len(text) * 0.06

    def delete_voice(self, user_id: int) -> bool:
        had_choice = self.selected.pop(user_id, None) is not None
        return self.voices.pop(user_id, None) is not None or had_choice

    def _maybe_fail(self) -> None:
        if self.fail_next:
            exc, self.fail_next = self.fail_next, None
            raise exc

    async def clone(self, user_id: int, sample_wav: Path) -> dict:
        self._maybe_fail()
        data = sample_wav.read_bytes()
        self.clone_calls.append((user_id, data[:4]))
        self.voices[user_id] = len(data)
        self.selected.pop(user_id, None)
        return {"ref_seconds": 8.0, "ref_from": 0.0, "language": "ru", "ref_text": "пример",
                "cleaned": self.music_in_sample, "background_db": -6.0 if self.music_in_sample else -40.0}

    async def synthesize(self, user_id: int, text: str, workdir: Path, on_progress: Any = None) -> list[Path]:
        self._maybe_fail()
        self.synth_calls.append((user_id, text))
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        files = []
        for i, _ in enumerate(sentences):
            if on_progress:
                await on_progress(i, len(sentences))
            out = workdir / f"chunk{i:04d}.wav"
            shutil.copy(self.chunk_wav, out)
            files.append(out)
        if on_progress:
            await on_progress(len(sentences), len(sentences))
        return files


# --------------------------------------------------------------------------- harness


class Harness:
    def __init__(self, settings: Settings, engine: Any) -> None:
        self.tg = FakeTelegram()
        self.engine = engine
        self.bot = build_bot(settings, session=self.tg)
        self.dp = build_dispatcher(settings, engine)
        self.update_ids = itertools.count(1)
        self.msg_ids = itertools.count(1)

    async def feed(self, payload: dict[str, Any]) -> None:
        update = Update.model_validate({"update_id": next(self.update_ids), **payload}, context={"bot": self.bot})
        await self.dp.feed_update(self.bot, update)

    async def settle(self) -> None:
        """Wait for what the bot does in the background (a long text is voiced after a short wait
        for its next piece)."""
        while tasks := list(self.dp["bot_state"].tasks):
            await asyncio.gather(*tasks, return_exceptions=True)

    def _msg(self, user_id: int, **content: Any) -> dict[str, Any]:
        return {
            "message_id": next(self.msg_ids),
            "date": 1_764_000_000,
            "chat": {"id": user_id, "type": "private"},
            "from": {"id": user_id, "is_bot": False, "first_name": "Test", "username": "tester"},
            **content,
        }

    async def send_text(self, text: str, user_id: int = USER_ID, wait: bool = True) -> None:
        msg = self._msg(user_id, text=text)
        if text.startswith("/"):
            msg["entities"] = [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
        await self.feed({"message": msg})
        if wait:
            await self.settle()

    async def send_text_file(self, data: bytes, name: str = "text.txt", user_id: int = USER_ID) -> None:
        file_id = f"doc{next(self.msg_ids)}"
        self.tg.files[file_id] = data
        document = {"file_id": file_id, "file_unique_id": file_id, "file_name": name,
                    "mime_type": "text/plain", "file_size": len(data)}
        await self.feed({"message": self._msg(user_id, document=document)})

    async def send_video(self, path: Path, user_id: int = USER_ID, file_size: int | None = None) -> None:
        file_id = f"vid{next(self.msg_ids)}"
        self.tg.files[file_id] = path.read_bytes()
        video = {
            "file_id": file_id, "file_unique_id": file_id, "width": 160, "height": 120, "duration": 8,
            "file_name": path.name, "mime_type": "video/mp4", "file_size": file_size or path.stat().st_size,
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


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bot waits three seconds for the next piece of a long text; the tests do not."""
    import bot.handlers

    monkeypatch.setattr(bot.handlers, "JOIN_WINDOW", 0.02)


@pytest.fixture
def base_settings(tmp_path: Path) -> Settings:
    return Settings(telegram_token="42:TEST", data_dir=tmp_path / "data")


@pytest.fixture
def engine(tts_wav: Path) -> FakeEngine:
    return FakeEngine(tts_wav)


@pytest.fixture
def h(base_settings: Settings, engine: FakeEngine) -> Harness:
    return Harness(base_settings, engine)


async def clone(h: Harness, video: Path, user_id: int = USER_ID) -> None:
    await h.send_video(video, user_id=user_id)
    await h.press("consent:yes", user_id=user_id)


# --------------------------------------------------------------------------- tests


async def test_start_explains_usage(h: Harness) -> None:
    await h.send_text("/start")
    assert "текст любой длины" in h.tg.last_text()
    assert "видео" in h.tg.last_text()
    assert "ElevenLabs" not in h.tg.last_text()


async def test_text_before_voice_asks_for_sample(h: Harness, engine: FakeEngine) -> None:
    await h.send_text("Привет")
    assert "Сначала выберите готовый голос" in h.tg.last_text()
    assert engine.synth_calls == []


async def test_full_flow_video_then_text(h: Harness, engine: FakeEngine, video_with_audio: Path) -> None:
    await h.send_video(video_with_audio)
    prompt = h.tg.of(SendMessage)[-1]
    assert "Образец готов: 8 сек" in prompt.text
    buttons = [b.callback_data for row in prompt.reply_markup.inline_keyboard for b in row]
    assert buttons == ["consent:yes", "consent:no"]
    assert engine.clone_calls == []  # nothing is cloned before consent

    await h.press("consent:yes")
    assert engine.clone_calls == [(USER_ID, b"RIFF")]  # the engine gets a WAV sample
    assert engine.voices[USER_ID] > 8 * 24000  # ~8 s of 24 kHz 16-bit audio
    assert "Голос клонирован" in h.tg.last_text()

    text = ("Привет! Это проверка клонированного голоса. " * 90)[:4000]
    await h.send_text(text)
    assert engine.synth_calls == [(USER_ID, text.strip())]
    [sent] = h.tg.of(SendDocument)          # the result comes as a file by default
    assert sent.document.data[:3] in (b"ID3", b"\xff\xfb", b"\xff\xf3")
    assert sent.document.filename == "Привет Это проверка клонированного.mp3"
    assert sent.disable_content_type_detection is True
    assert "Озвучка готова" in sent.caption
    assert h.tg.of(DeleteMessage)  # progress message removed


async def test_progress_is_shown_for_long_texts(
    h: Harness, engine: FakeEngine, video_with_audio: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import bot.handlers

    monkeypatch.setattr(bot.handlers, "PROGRESS_EDIT_INTERVAL", 0.0)
    await clone(h, video_with_audio)
    await h.send_text("Раз. Два. Три. Четыре.")
    progress = [t for t in h.tg.texts() if "фрагментов" in t]
    assert [t.rsplit(" ", 2)[-2] for t in progress] == ["0/4", "1/4", "2/4", "3/4"]


async def test_output_audio_has_all_chunks(h: Harness, video_with_audio: Path, tmp_path: Path) -> None:
    await clone(h, video_with_audio)
    await h.send_text("Первое предложение. Второе предложение. Третье!")
    out = tmp_path / "got.mp3"
    out.write_bytes(h.tg.of(SendDocument)[-1].document.data)
    assert 4.0 < await probe_duration(out) < 5.0  # 3 chunks x 1.5 s


async def test_text_over_limit_is_rejected_when_a_limit_is_set(
    base_settings: Settings, engine: FakeEngine, video_with_audio: Path
) -> None:
    h = Harness(replace(base_settings, max_text_chars=4000), engine)
    await h.send_text("/start")
    assert "текст до 4000 символов" in h.tg.last_text()
    await clone(h, video_with_audio)
    await h.send_text("а" * 4001)
    assert "4001 символов" in h.tg.last_text()
    assert engine.synth_calls == []


# --------------------------------------------------------------------------- texts of any length

SENTENCE = "Это предложение нужно только для того, чтобы текст получился длинным. "


def long_text(chars: int) -> str:
    return (SENTENCE * (chars // len(SENTENCE) + 1))[:chars].rsplit(" ", 1)[0] + " конец."


def as_telegram_cuts(text: str) -> list[str]:
    """The messages a phone app turns a long text into: cut at the last space before 4096
    characters, spaces at the cut trimmed."""
    pieces = []
    while len(text) > 4096:
        cut = text.rfind(" ", 0, 4096)
        pieces.append(text[:cut])
        text = text[cut:].strip()
    return pieces + [text]


async def test_text_cut_by_telegram_is_voiced_as_one(h: Harness, engine: FakeEngine, video_with_audio: Path) -> None:
    await clone(h, video_with_audio)
    text = long_text(10_000)
    pieces = as_telegram_cuts(text)
    assert len(pieces) == 3 and all(len(p) <= 4096 for p in pieces)
    for piece in pieces:
        await h.send_text(piece, wait=False)          # they arrive one right after another
    assert engine.synth_calls == []                   # nothing starts until the last piece is in
    await h.settle()
    assert engine.synth_calls == [(USER_ID, text)]    # one text, exactly as it was written
    [sent] = h.tg.of(SendDocument)                    # ...and one file
    assert "Озвучка готова" in sent.caption and "часть" not in sent.caption
    assert not [t for t in h.tg.texts() if "Подождите" in t]      # the later pieces were not turned away
    assert f"Озвучиваю {len(text)} символов" in " ".join(h.tg.texts())


async def test_pieces_are_joined_in_the_order_they_were_sent(
    h: Harness, engine: FakeEngine, video_with_audio: Path
) -> None:
    await clone(h, video_with_audio)
    a, b = "Первая часть. " + "а" * 2100, "Вторая часть. " + "б" * 2100
    first, second = h._msg(USER_ID, text=a), h._msg(USER_ID, text=b)
    await h.feed({"message": second})                 # the bot got to the second message first
    await h.feed({"message": first})
    await h.settle()
    assert engine.synth_calls == [(USER_ID, f"{a} {b}")]


async def test_short_message_right_after_a_long_one_is_its_end(
    h: Harness, engine: FakeEngine, video_with_audio: Path
) -> None:
    await clone(h, video_with_audio)
    head = long_text(3000)
    await h.send_text(head, wait=False)
    await h.send_text("И ещё одно предложение.", wait=False)
    await h.settle()
    assert engine.synth_calls == [(USER_ID, head + " И ещё одно предложение.")]
    await h.send_text("А это уже новый текст.")       # later on, a short text is voiced on its own
    assert engine.synth_calls[-1] == (USER_ID, "А это уже новый текст.")


async def test_very_long_text_comes_in_several_files(
    h: Harness, engine: FakeEngine, video_with_audio: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import bot.handlers

    monkeypatch.setattr(bot.handlers, "PART_CHARS", 300)
    await clone(h, video_with_audio)
    text = long_text(800)
    await h.send_text(text)
    voiced = [t for _, t in engine.synth_calls]
    assert len(voiced) == 3 and " ".join(voiced) == text          # nothing lost, nothing said twice
    assert all(part.endswith(".") for part in voiced)             # cut at sentence ends
    files = h.tg.of(SendDocument)
    assert [f.caption.rsplit(": ", 1)[-1] for f in files] == ["часть 1 из 3", "часть 2 из 3", "часть 3 из 3"]
    assert files[1].document.filename.endswith(", часть 2 из 3.mp3")
    assert "Пришлю 3 файлами" in " ".join(h.tg.texts())


async def test_stop_button_ends_a_long_voiceover(
    h: Harness, engine: FakeEngine, video_with_audio: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import bot.handlers

    monkeypatch.setattr(bot.handlers, "PART_CHARS", 300)
    await clone(h, video_with_audio)
    status = [m for m in h.tg.of(SendMessage)]
    pressed = False

    original = engine.synthesize

    async def synthesize(user_id: int, text: str, workdir: Path, on_progress: Any = None) -> list[Path]:
        nonlocal pressed
        if len(engine.synth_calls) == 1 and not pressed:          # the first part is done: press "stop"
            pressed = True
            await h.press("stop")
        return await original(user_id, text, workdir, on_progress)

    monkeypatch.setattr(engine, "synthesize", synthesize)
    await h.send_text(long_text(800))
    assert len(engine.synth_calls) == 2                           # stopped at the start of the second part:
    assert len(h.tg.of(SendDocument)) == 1                        # the first one was delivered, no more
    assert "Остановил озвучку" in h.tg.last_text() and "1 из 3" in h.tg.last_text()
    button = [m for m in h.tg.of(SendMessage) if m not in status and m.reply_markup][0].reply_markup.inline_keyboard[0][0]
    assert (button.text, button.callback_data) == ("Остановить", "stop")
    await h.send_text("Привет.")                                  # the bot is free again
    assert len(h.tg.of(SendDocument)) == 2


async def test_stop_with_nothing_running_says_so(h: Harness) -> None:
    await h.press("stop")
    assert h.tg.of(AnswerCallbackQuery)[-1].text == "Сейчас ничего не озвучивается"


async def test_failure_in_a_later_part_keeps_the_parts_already_sent(
    h: Harness, engine: FakeEngine, video_with_audio: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import bot.handlers

    monkeypatch.setattr(bot.handlers, "PART_CHARS", 300)
    await clone(h, video_with_audio)
    original = engine.synthesize

    async def synthesize(user_id: int, text: str, workdir: Path, on_progress: Any = None) -> list[Path]:
        if len(engine.synth_calls) == 2:
            raise EngineError("Нейросеть аварийно завершилась.")
        return await original(user_id, text, workdir, on_progress)

    monkeypatch.setattr(engine, "synthesize", synthesize)
    await h.send_text(long_text(800))
    assert len(h.tg.of(SendDocument)) == 2
    assert "аварийно" in h.tg.last_text() and "2 из 3" in h.tg.last_text()


async def test_text_file_is_voiced(h: Harness, engine: FakeEngine, video_with_audio: Path) -> None:
    await clone(h, video_with_audio)
    text = long_text(6000)
    await h.send_text_file(text.encode("utf-8"))
    assert engine.synth_calls == [(USER_ID, text)]
    assert len(h.tg.of(SendDocument)) == 1
    await h.send_text_file("Привет из Блокнота.".encode("cp1251"), name="note.TXT")
    assert engine.synth_calls[-1] == (USER_ID, "Привет из Блокнота.")
    await h.send_text_file(b"  \n ")
    assert "нет текста" in h.tg.last_text()


async def test_new_video_replaces_voice(h: Harness, engine: FakeEngine, video_with_audio: Path) -> None:
    await clone(h, video_with_audio)
    await clone(h, video_with_audio)
    assert len(engine.clone_calls) == 2
    assert list(engine.voices) == [USER_ID]


async def test_cancel_consent_does_not_clone(h: Harness, engine: FakeEngine, video_with_audio: Path) -> None:
    await h.send_video(video_with_audio)
    await h.press("consent:no")
    assert "Отменено" in h.tg.last_text()
    await h.press("consent:yes")
    assert "устарел" in h.tg.last_text()
    assert engine.clone_calls == []


async def test_consent_on_old_message_still_works(h: Harness, engine: FakeEngine, video_with_audio: Path) -> None:
    await h.send_video(video_with_audio)
    await h.press("consent:yes", inaccessible=True)
    assert plain(h.tg.of(EditMessageText)[-1].text).startswith("✅")
    assert engine.clone_calls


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


async def test_engine_error_is_shown(h: Harness, engine: FakeEngine, video_with_audio: Path) -> None:
    await h.send_video(video_with_audio)
    engine.fail_next = EngineError("Не удалось скачать нейросеть")
    await h.press("consent:yes")
    assert "Не удалось скачать нейросеть" in h.tg.last_text()

    await clone(h, video_with_audio)
    engine.fail_next = EngineError("Нейросеть аварийно завершилась")
    await h.send_text("Привет")
    assert "аварийно" in h.tg.last_text()
    await h.send_text("Привет")  # the user is not stuck in "busy" afterwards
    assert h.tg.of(SendDocument)


async def test_queue_and_model_loading_are_announced(h: Harness, engine: FakeEngine, video_with_audio: Path) -> None:
    await clone(h, video_with_audio)
    engine.loaded, engine.queue_length = False, 2
    await h.send_text("Привет")
    status = [t for t in h.tg.texts() if t.startswith("🔊")][-1]
    assert "в очереди: 2" in status and "Загружаю нейросеть" in status


async def test_delete_command(h: Harness, video_with_audio: Path) -> None:
    await clone(h, video_with_audio)
    await h.send_text("/voice")
    assert "голосом, который вы клонировали" in h.tg.last_text()
    await h.send_text("/delete")
    assert "удалён" in h.tg.last_text()
    await h.send_text("Привет")
    assert "Сначала выберите готовый голос" in h.tg.last_text()


async def test_send_as_voice_message(base_settings: Settings, engine: FakeEngine, video_with_audio: Path) -> None:
    h = Harness(replace(base_settings, send_as="voice"), engine)
    await clone(h, video_with_audio)
    await h.send_text("Голосовое сообщение")
    [voice] = h.tg.of(SendVoice)
    assert voice.voice.data[:4] == b"OggS"


async def test_send_as_audio_with_player(base_settings: Settings, engine: FakeEngine, video_with_audio: Path) -> None:
    h = Harness(replace(base_settings, send_as="audio"), engine)
    await clone(h, video_with_audio)
    await h.send_text("Привет! Это проверка клонированного голоса.")
    [audio] = h.tg.of(SendAudio)
    assert audio.audio.data[:3] in (b"ID3", b"\xff\xfb", b"\xff\xf3")
    assert audio.title.startswith("Привет! Это проверка")
    assert not h.tg.of(SendDocument)


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("Привет! Это проверка клонированного голоса.", "Привет Это проверка клонированного.mp3"),
        ("Старый з+амок, а не зам+ок.", "Старый замок а не замок.mp3"),
        ("а/б: «тест»\nвторая строка", "аб тест вторая строка.mp3"),
        ("!!! ...", "Озвучка.mp3"),
        ("Сверхдлинноесловобезпробеловкотороенепомещаетсявимя", "Сверхдлинноесловобезпробеловкотороенепом.mp3"),
    ],
)
def test_file_is_named_after_the_text(text: str, name: str) -> None:
    from bot.handlers import _file_name

    assert _file_name(text) == name


async def test_user_is_told_when_music_was_removed(h: Harness, engine: FakeEngine, video_with_audio: Path) -> None:
    await clone(h, video_with_audio)
    assert "Голос клонирован" in h.tg.last_text() and "отделил" not in h.tg.last_text()
    engine.music_in_sample = True
    await clone(h, video_with_audio)
    assert "Голос клонирован" in h.tg.last_text() and "отделил от них голос" in h.tg.last_text()



async def test_file_too_big_for_telegram_is_sent_at_half_the_bitrate(
    h: Harness, video_with_audio: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import bot.handlers

    await clone(h, video_with_audio)
    text = "Первое предложение. Второе предложение. Третье! Четвёртое? Пятое. Шестое."
    await h.send_text(text)
    usual = len(h.tg.of(SendDocument)[-1].document.data)
    monkeypatch.setattr(bot.handlers, "MAX_UPLOAD_BYTES", usual - 1)
    await h.send_text(text)
    smaller = len(h.tg.of(SendDocument)[-1].document.data)
    assert smaller < 0.7 * usual
