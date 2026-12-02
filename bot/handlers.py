"""Telegram handlers: receive a voice sample, clone it, then voice any text with it."""

from __future__ import annotations

import asyncio
import io
import logging
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from aiogram import BaseMiddleware, Bot, F, Router
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    ErrorEvent,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    TelegramObject,
    WebAppInfo,
)
from aiogram.utils.chat_action import ChatActionSender

from . import longtext, presets, texts
from .access import AccessStore
from .audio import AudioError, encode_chunks, extract_voice_sample
from .config import Settings
from .engine import EngineError, VoiceEngine
from .premium import plain

log = logging.getLogger(__name__)

PENDING_TTL_SECONDS = 30 * 60
PROGRESS_EDIT_INTERVAL = 4.0  # seconds between progress message edits
JOIN_WINDOW = 3.0             # seconds to wait for the next piece of a text that Telegram has cut
# A very long text is voiced and sent in parts: a bot may not send a file over 50 MB, and this
# much text is about half an hour of speech (some 30 MB of mp3).
PART_CHARS = 25_000
MAX_TEXT_FILE_BYTES = 5 * 1024 * 1024
UPLOAD_TIMEOUT = 600          # seconds Telegram is given to take a large file
MAX_UPLOAD_BYTES = 48 * 1024 * 1024    # a bot may send files up to 50 MB
STOP = "stop"                 # callback data of the button under the progress message
MEDIA_EXTENSIONS = {
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".3gp",
    ".mp3", ".m4a", ".aac", ".wav", ".ogg", ".oga", ".opus", ".flac", ".wma", ".amr",
}


# --------------------------------------------------------------------------- state


@dataclass
class PendingSample:
    path: Path
    workdir: Path
    duration: float
    trimmed: bool
    created: float = field(default_factory=time.monotonic)

    def cleanup(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)


class BotState:
    """In-memory per-user state: samples awaiting consent and users with a job running."""

    def __init__(self) -> None:
        self.pending: dict[int, PendingSample] = {}
        self.busy: set[int] = set()
        self.preview_file_ids: dict[str, str] = {}      # voice sample already uploaded to Telegram
        self.incoming: dict[int, list[Message]] = {}    # pieces of a long text that are still arriving
        self.timers: dict[int, asyncio.Task[None]] = {}  # ...and the wait for the next piece
        self.stopping: set[int] = set()                 # users who pressed "stop" on their voiceover
        self.tasks: set[asyncio.Task[Any]] = set()      # keeps background tasks from being collected

    def spawn(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    def put_pending(self, user_id: int, sample: PendingSample) -> None:
        now = time.monotonic()
        for uid in [u for u, p in self.pending.items() if now - p.created > PENDING_TTL_SECONDS]:
            self.pending.pop(uid).cleanup()
        old = self.pending.pop(user_id, None)
        if old:
            old.cleanup()
        self.pending[user_id] = sample

    def pop_pending(self, user_id: int) -> PendingSample | None:
        sample = self.pending.pop(user_id, None)
        if sample and time.monotonic() - sample.created > PENDING_TTL_SECONDS:
            sample.cleanup()
            return None
        return sample


# --------------------------------------------------------------------------- access


def _request_keyboard(user_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[[
            texts.CHECK.button(texts.ACCESS_ALLOW, callback_data=f"access:allow:{user_id}"),
            texts.CROSS.button(texts.ACCESS_DENY, callback_data=f"access:deny:{user_id}"),
        ]]
    )


class AccessMiddleware(BaseMiddleware):
    """Lets allowed users through. A stranger is told the bot is private and the owner gets a
    one-tap request ("allow" / "deny"); refused users are ignored from then on."""

    def __init__(self, access: AccessStore):
        self.access = access

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        user = data.get("event_from_user")
        user_id = user.id if user else None
        if self.access.is_allowed(user_id):
            return await handler(event, data)
        log.info("Rejected user %s", user_id)
        if user is None:
            return None
        if isinstance(event, CallbackQuery):
            await event.answer("Нет доступа", show_alert=True)
            return None
        if self.access.is_blocked(user_id) or not isinstance(event, Message):
            return None
        is_new = self.access.request(user.id, user.full_name, user.username)
        await event.answer(texts.ACCESS_REQUESTED if is_new else texts.ACCESS_PENDING)
        if is_new:
            bot: Bot = data["bot"]
            for admin_id in self.access.admins:
                try:
                    await bot.send_message(
                        admin_id,
                        texts.admin_request(user.id, user.full_name, user.username or ""),
                        reply_markup=_request_keyboard(user.id),
                    )
                except TelegramAPIError as exc:   # e.g. the owner has never started the bot
                    log.warning("Could not notify admin %s about an access request: %s", admin_id, exc)
        return None


# --------------------------------------------------------------------------- helpers


def _consent_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [texts.CHECK.button(texts.CONSENT_YES, callback_data="consent:yes")],
            [texts.CROSS.button(texts.CONSENT_NO, callback_data="consent:no")],
        ]
    )


def _media_of(message: Message) -> tuple[str, int | None, str] | None:
    """Return (file_id, file_size, file_name) for any message that carries audio."""
    if message.video:
        v = message.video
        return v.file_id, v.file_size, v.file_name or "video.mp4"
    if message.video_note:
        v = message.video_note
        return v.file_id, v.file_size, "video_note.mp4"
    if message.voice:
        v = message.voice
        return v.file_id, v.file_size, "voice.ogg"
    if message.audio:
        a = message.audio
        return a.file_id, a.file_size, a.file_name or "audio.mp3"
    if message.document:
        d = message.document
        mime = (d.mime_type or "").lower()
        suffix = Path(d.file_name or "").suffix.lower()
        if mime.startswith(("audio/", "video/")) or suffix in MEDIA_EXTENSIONS:
            return d.file_id, d.file_size, d.file_name or "file"
    return None


async def _safe_edit(msg: Message, text: str) -> None:
    try:
        await msg.edit_text(text)
    except TelegramBadRequest:
        await msg.answer(text)


async def _safe_delete(msg: Message) -> None:
    try:
        await msg.delete()
    except TelegramBadRequest:
        pass


def _audio_title(text: str) -> str:
    first_line = " ".join(text.split())
    return first_line[:60] + ("…" if len(first_line) > 60 else "")


def _file_name(text: str, limit: int = 40, part: int = 1, parts: int = 1) -> str:
    """Name the file after the first words of the text: "Привет Это проверка.mp3"."""
    stem = ""
    for word in re.sub(r"[^\w\s-]", "", text[:400]).replace("_", " ").split():
        if stem and len(stem) + 1 + len(word) > limit:
            break
        stem = f"{stem} {word}".strip()[:limit]
    which = f", часть {part} из {parts}" if parts > 1 else ""
    return f"{stem or 'Озвучка'}{which}.mp3"


# --------------------------------------------------------------------------- commands


async def cmd_start(message: Message, settings: Settings, access: AccessStore) -> None:
    text = texts.start(settings.max_text_chars, settings.max_sample_seconds)
    if access.is_admin(message.from_user.id):
        text += texts.OWNER_HINT
    await message.answer(text)


async def cmd_voice(message: Message, engine: VoiceEngine) -> None:
    user_id = message.from_user.id
    preset = engine.selected_preset(user_id)
    await message.answer(texts.voice_status(engine.has_voice(user_id), preset.name if preset else ""))


# --------------------------------------------------------------------------- ready-made voices


def _voices_view(engine: VoiceEngine, settings: Settings, user_id: int) -> tuple[str, InlineKeyboardMarkup | None]:
    voices = presets.catalog()
    if not voices:
        return texts.VOICES_NONE, None
    current = engine.selected_preset(user_id)
    has_own = engine.has_own_voice(user_id)
    rows = [
        [
            texts.SPEAKER.button(voice.name, callback_data=f"voice:play:{voice.id}"),
            texts.CHECK.button(texts.VOICES_PICK, callback_data=f"voice:pick:{voice.id}"),
        ]
        for voice in voices
    ]
    if has_own:
        rows.append([texts.MIC.button(texts.VOICES_OWN, callback_data="voice:pick:own")])
    if settings.webapp_url:
        rows.append([InlineKeyboardButton(text=texts.VOICES_OPEN_APP, web_app=WebAppInfo(url=settings.webapp_url))])
    text = texts.voices_menu([(v.name, v.about) for v in voices], current.name if current else "", has_own)
    return text, InlineKeyboardMarkup(inline_keyboard=rows)


async def cmd_voices(message: Message, engine: VoiceEngine, settings: Settings) -> None:
    text, keyboard = _voices_view(engine, settings, message.from_user.id)
    await message.answer(text, reply_markup=keyboard)


async def on_voice_button(
    callback: CallbackQuery, bot: Bot, engine: VoiceEngine, settings: Settings, bot_state: BotState
) -> None:
    user_id = callback.from_user.id
    _, action, voice_id = (callback.data or "::").split(":", 2)
    if action == "play":
        preset = presets.get(voice_id)
        await callback.answer()
        if preset is None or not preset.preview.is_file():
            return
        cached = bot_state.preview_file_ids.get(preset.id)
        sent = await bot.send_audio(
            user_id,
            cached or FSInputFile(preset.preview, filename=f"{preset.name}.mp3"),
            caption=texts.preview_caption(preset.name, preset.about),
            title=preset.name,
            performer="Готовый голос",
            reply_markup=InlineKeyboardMarkup(
                inline_keyboard=[[texts.CHECK.button(texts.VOICES_PICK, callback_data=f"voice:pick:{preset.id}")]]
            ),
        )
        if sent.audio:
            bot_state.preview_file_ids[preset.id] = sent.audio.file_id
        return
    if action != "pick":
        await callback.answer()
        return
    if voice_id == "own":
        if not engine.select_own(user_id):
            await callback.answer(plain(texts.NO_OWN_VOICE), show_alert=True)
            return
        reply = texts.OWN_VOICE_SELECTED
    else:
        try:
            preset = engine.select_preset(user_id, voice_id)
        except EngineError as exc:
            await callback.answer(str(exc), show_alert=True)
            return
        reply = texts.preset_selected(preset.name)
    await callback.answer()
    await bot.send_message(user_id, reply)


async def cmd_delete(message: Message, engine: VoiceEngine, bot_state: BotState) -> None:
    pending = bot_state.pop_pending(message.from_user.id)
    if pending:
        pending.cleanup()
    await message.answer(texts.deleted(engine.delete_voice(message.from_user.id)))


# --------------------------------------------------------------------------- owner: who may use the bot


async def _tell(bot: Bot, user_id: int, text: str) -> None:
    try:
        await bot.send_message(user_id, text)
    except TelegramAPIError as exc:       # the person has not started the bot or blocked it
        log.info("Could not message user %s: %s", user_id, exc)


def _users_view(access: AccessStore) -> tuple[str, InlineKeyboardMarkup | None]:
    text = texts.admin_users(sorted(access.admins | access.owners), access.users, access.pending)
    rows = [
        [texts.TRASH.button(texts.remove_button(u.get("name", ""), uid), callback_data=f"access:remove:{uid}")]
        for uid, u in list(access.users.items())[:50]
    ]
    rows += [
        [
            texts.CHECK.button(f"{texts.ACCESS_ALLOW} {u.get('name') or uid}", callback_data=f"access:allow:{uid}"),
            texts.CROSS.button(texts.ACCESS_DENY, callback_data=f"access:deny:{uid}"),
        ]
        for uid, u in list(access.pending.items())[:20]
    ]
    return text, InlineKeyboardMarkup(inline_keyboard=rows) if rows else None


def _parse_user_id(command: CommandObject) -> int | None:
    arg = (command.args or "").strip().split()[0:1]
    return int(arg[0]) if arg and arg[0].isdigit() else None


async def cmd_users(message: Message, access: AccessStore) -> None:
    if not access.is_admin(message.from_user.id):
        await message.answer(texts.ADMIN_OPEN_BOT if access.open_to_everyone else texts.ADMIN_ONLY)
        return
    text, keyboard = _users_view(access)
    await message.answer(text, reply_markup=keyboard)


async def cmd_add(message: Message, command: CommandObject, bot: Bot, access: AccessStore) -> None:
    if not access.is_admin(message.from_user.id):
        await message.answer(texts.ADMIN_OPEN_BOT if access.open_to_everyone else texts.ADMIN_ONLY)
        return
    user_id = _parse_user_id(command)
    if user_id is None:
        await message.answer(texts.ADMIN_USAGE_ADD)
        return
    known = access.describe(user_id)
    if access.add(user_id):
        await message.answer(texts.admin_granted(user_id, known.get("name", ""), known.get("username", "")))
        await _tell(bot, user_id, texts.ACCESS_GRANTED_USER)
    else:
        await message.answer(texts.admin_already(user_id))


async def cmd_remove(message: Message, command: CommandObject, bot: Bot, access: AccessStore) -> None:
    if not access.is_admin(message.from_user.id):
        await message.answer(texts.ADMIN_OPEN_BOT if access.open_to_everyone else texts.ADMIN_ONLY)
        return
    user_id = _parse_user_id(command)
    if user_id is None:
        await message.answer(texts.ADMIN_USAGE_REMOVE)
        return
    existed = access.remove(user_id)
    await message.answer(texts.admin_removed(user_id, existed))
    if existed:
        await _tell(bot, user_id, texts.ACCESS_REMOVED_USER)


async def on_access_button(callback: CallbackQuery, bot: Bot, access: AccessStore) -> None:
    if not access.is_admin(callback.from_user.id):
        await callback.answer(texts.ADMIN_ONLY, show_alert=True)
        return
    try:
        _, action, raw_id = (callback.data or "").split(":")
        user_id = int(raw_id)
    except ValueError:
        await callback.answer()
        return
    known = access.describe(user_id)
    name, username = known.get("name", ""), known.get("username", "")
    await callback.answer()
    if action == "allow":
        added = access.add(user_id)
        reply = texts.admin_granted(user_id, name, username) if added else texts.admin_already(user_id)
        if added:
            await _tell(bot, user_id, texts.ACCESS_GRANTED_USER)
    elif action == "deny":
        access.deny(user_id)
        reply = texts.admin_denied(user_id, name, username)
    elif action == "remove":
        existed = access.remove(user_id)
        if existed:
            await _tell(bot, user_id, texts.ACCESS_REMOVED_USER)
        reply, keyboard = _users_view(access)
        if isinstance(callback.message, Message):
            try:
                await callback.message.edit_text(reply, reply_markup=keyboard)
                return
            except TelegramBadRequest:
                pass
        await bot.send_message(callback.from_user.id, reply, reply_markup=keyboard)
        return
    else:
        return
    await _show(callback, bot, reply)


# --------------------------------------------------------------------------- voice sample


async def on_media(message: Message, bot: Bot, settings: Settings, bot_state: BotState) -> None:
    user_id = message.from_user.id
    media = _media_of(message)
    if media is None:
        await message.answer(texts.UNSUPPORTED_DOC)
        return
    file_id, file_size, file_name = media

    if file_size and file_size > settings.max_download_bytes:
        await message.answer(texts.too_big(file_size / 1024 / 1024))
        return
    if user_id in bot_state.busy:
        await message.answer(texts.BUSY)
        return

    bot_state.busy.add(user_id)
    workdir = Path(tempfile.mkdtemp(prefix=f"voicebot-{user_id}-"))
    keep_workdir = False
    status = await message.reply(texts.DOWNLOADING)
    try:
        src = workdir / ("input" + (Path(file_name).suffix or ".bin"))
        try:
            await bot.download(file_id, destination=src, timeout=180)
        except TelegramBadRequest as exc:
            if "too big" in str(exc).lower():
                await _safe_edit(status, texts.too_big((file_size or 0) / 1024 / 1024 or 20.0))
                return
            raise

        sample = workdir / "sample.wav"
        try:
            duration = await extract_voice_sample(src, sample, settings.max_sample_seconds)
        except AudioError as exc:
            await _safe_edit(status, texts.error(exc))
            return
        src.unlink(missing_ok=True)

        if duration < settings.min_sample_seconds:
            await _safe_edit(status, texts.too_short(duration, settings.min_sample_seconds))
            return

        trimmed = duration >= settings.max_sample_seconds - 1
        bot_state.put_pending(user_id, PendingSample(sample, workdir, duration, trimmed))
        keep_workdir = True
        await _safe_delete(status)
        await message.reply(texts.confirm_sample(duration, trimmed), reply_markup=_consent_keyboard())
    finally:
        bot_state.busy.discard(user_id)
        if not keep_workdir:
            shutil.rmtree(workdir, ignore_errors=True)


async def _show(callback: CallbackQuery, bot: Bot, text: str) -> Message:
    """Edit the message with the buttons; if Telegram no longer lets us (older than
    48 h — an "inaccessible" message), send a new one instead."""
    if isinstance(callback.message, Message):
        try:
            return await callback.message.edit_text(text)
        except TelegramBadRequest:
            pass
    return await bot.send_message(callback.from_user.id, text)


async def on_consent_no(callback: CallbackQuery, bot: Bot, bot_state: BotState) -> None:
    pending = bot_state.pop_pending(callback.from_user.id)
    if pending:
        pending.cleanup()
    await callback.answer()
    await _show(callback, bot, texts.CANCELLED)


async def on_consent_yes(
    callback: CallbackQuery,
    bot: Bot,
    settings: Settings,
    engine: VoiceEngine,
    bot_state: BotState,
) -> None:
    user = callback.from_user
    if user.id in bot_state.busy:
        await callback.answer(plain(texts.BUSY), show_alert=True)   # alerts are plain text
        return

    pending = bot_state.pop_pending(user.id)
    await callback.answer()
    if pending is None:
        await _show(callback, bot, texts.SAMPLE_EXPIRED)
        return

    bot_state.busy.add(user.id)
    try:
        status = await _show(callback, bot, texts.cloning(engine.loaded, engine.queue_length))
        try:
            info = await engine.clone(user.id, pending.path)
        except EngineError as exc:
            reply = texts.error(exc)
        else:
            log.info(
                "Cloned voice for user %s (%.0f s sample, reference: %s s from %s s, background %s dB%s)",
                user.id, pending.duration, info.get("ref_seconds"), info.get("ref_from"), info.get("background_db"),
                f", removed; {info.get('ref_background_db')} dB where the sample was taken" if info.get("cleaned") else "",
            )
            reply = texts.cloned(settings.max_text_chars, cleaned=bool(info.get("cleaned")))
        await _safe_edit(status, reply)
    finally:
        pending.cleanup()
        bot_state.busy.discard(user.id)


# --------------------------------------------------------------------------- text to speech


async def on_unknown_command(message: Message) -> None:
    await message.answer(texts.UNKNOWN_COMMAND)


class Stopped(Exception):
    """The user pressed "stop" under the progress message."""


def _stop_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[texts.CROSS.button(texts.STOP_BUTTON, callback_data=STOP)]])


class _Progress:
    """Edits the status message with "3/12" style progress, at most every few seconds, and
    stops the voiceover between two fragments when the user has asked to."""

    def __init__(self, status: Message, length: int, state: BotState, user_id: int, part: int = 1, parts: int = 1):
        self.status = status
        self.length = length
        self.state, self.user_id = state, user_id
        self.part, self.parts = part, parts
        self.last_edit = 0.0
        self.last_text = ""

    async def __call__(self, done: int, total: int) -> None:
        if done < total and self.user_id in self.state.stopping:
            raise Stopped
        now = time.monotonic()
        if total <= 1 or done == total or now - self.last_edit < PROGRESS_EDIT_INTERVAL:
            return
        text = texts.progress(self.length, done, total, self.part, self.parts)
        if text == self.last_text:
            return
        self.last_edit, self.last_text = now, text
        try:
            await self.status.edit_text(text, reply_markup=_stop_keyboard())
        except TelegramBadRequest:
            pass


async def on_stop_button(callback: CallbackQuery, bot_state: BotState) -> None:
    user_id = callback.from_user.id
    if user_id not in bot_state.busy:
        await callback.answer(texts.NOTHING_TO_STOP)
        return
    bot_state.stopping.add(user_id)
    await callback.answer(texts.STOPPING_ALERT)
    if isinstance(callback.message, Message):
        try:
            await callback.message.edit_text(texts.STOPPING)
        except TelegramBadRequest:
            pass


async def on_text(
    message: Message,
    bot: Bot,
    settings: Settings,
    engine: VoiceEngine,
    bot_state: BotState,
) -> None:
    user_id = message.from_user.id
    pieces = bot_state.incoming.get(user_id)
    if pieces is None and not longtext.may_continue(message.text):
        await _voice_text(message, message.text.strip(), bot, settings, engine, bot_state)
        return
    # Telegram cuts a text over 4096 characters into several messages. Collect them and voice
    # the whole text once no more pieces arrive.
    if pieces is None:
        pieces = bot_state.incoming[user_id] = []
    pieces.append(message)
    timer = bot_state.timers.pop(user_id, None)
    if timer:
        timer.cancel()
    bot_state.timers[user_id] = bot_state.spawn(_voice_collected(user_id, bot, settings, engine, bot_state))


async def _voice_collected(
    user_id: int, bot: Bot, settings: Settings, engine: VoiceEngine, bot_state: BotState
) -> None:
    await asyncio.sleep(JOIN_WINDOW)
    bot_state.timers.pop(user_id, None)         # from here on a new piece starts a new text
    pieces = sorted(bot_state.incoming.pop(user_id, []), key=lambda m: m.message_id)
    if not pieces:
        return
    text = longtext.join_pieces([m.text for m in pieces])
    if len(pieces) > 1:
        log.info("Joined %d messages from user %s into one text of %d chars", len(pieces), user_id, len(text))
    try:
        await _voice_text(pieces[0], text, bot, settings, engine, bot_state)
    except Exception:  # noqa: BLE001 — a background task has no error handler of its own
        log.exception("Voicing a long text failed")
        try:
            await pieces[0].answer(texts.INTERNAL_ERROR)
        except TelegramAPIError:
            pass


async def _send_result(
    bot: Bot, message: Message, out: Path, text: str, settings: Settings, part: int, parts: int
) -> None:
    data = out.read_bytes()
    if settings.send_as == "voice":
        method: Any = message.reply_voice(BufferedInputFile(data, filename="voice.ogg"))
    elif settings.send_as == "audio":
        method = message.reply_audio(
            BufferedInputFile(data, filename="voice.mp3"),
            title=_audio_title(text) + (f" ({part}/{parts})" if parts > 1 else ""),
            performer="Клон голоса",
        )
    else:   # a plain file: easy to save, forward or drop into a video editor
        method = message.reply_document(
            BufferedInputFile(data, filename=_file_name(text, part=part, parts=parts)),
            caption=texts.result_caption(part, parts),
            disable_content_type_detection=True,   # otherwise Telegram turns mp3 into a player
        )
    await bot(method, request_timeout=UPLOAD_TIMEOUT)      # half an hour of speech is a 30 MB upload


async def _voice_text(
    message: Message,
    text: str,
    bot: Bot,
    settings: Settings,
    engine: VoiceEngine,
    bot_state: BotState,
) -> None:
    """Voice ``text`` and send the result in reply to ``message``: one file, or several for a
    very long text, each as soon as it is ready."""
    user_id = message.from_user.id
    if not text:
        await message.answer(texts.EMPTY_TEXT)
        return
    if settings.max_text_chars and len(text) > settings.max_text_chars:
        await message.answer(texts.text_too_long(len(text), settings.max_text_chars))
        return
    if not engine.has_voice(user_id):
        await message.answer(texts.NO_VOICE)
        return
    if user_id in bot_state.busy:
        await message.answer(texts.BUSY)
        return

    bot_state.busy.add(user_id)
    bot_state.stopping.discard(user_id)
    parts = longtext.split_parts(text, PART_CHARS)
    sent = 0
    try:
        status = await message.reply(
            texts.generating(len(text), engine.estimate_seconds(text), engine.loaded, engine.queue_length, len(parts)),
            reply_markup=_stop_keyboard(),
        )
        voice_message = settings.send_as == "voice"
        action = "record_voice" if voice_message else "upload_document"
        try:
            async with ChatActionSender(bot=bot, chat_id=message.chat.id, action=action, interval=4.5):
                for number, part in enumerate(parts, 1):
                    workdir = Path(tempfile.mkdtemp(prefix=f"voicebot-tts-{user_id}-"))
                    try:
                        progress = _Progress(status, len(text), bot_state, user_id, number, len(parts))
                        chunks = await engine.synthesize(user_id, part, workdir, progress)
                        out = workdir / ("result.ogg" if voice_message else "result.mp3")
                        await encode_chunks(chunks, out, voice_message)
                        if out.stat().st_size > MAX_UPLOAD_BYTES and not voice_message:
                            # A text full of pauses can run longer than expected: half the
                            # bitrate is still fine for speech and fits into what a bot may send.
                            await encode_chunks(chunks, out, voice_message, mp3_bitrate="64k")
                        await _send_result(bot, message, out, text, settings, number, len(parts))
                        sent += 1
                    finally:
                        shutil.rmtree(workdir, ignore_errors=True)
        except Stopped:
            await _safe_edit(status, texts.stopped(sent, len(parts)))
            log.info("User %s stopped the voiceover after %d of %d part(s)", user_id, sent, len(parts))
            return
        except (EngineError, AudioError) as exc:
            await _safe_edit(status, texts.error(exc) + texts.sent_so_far(sent, len(parts)))
            return
        await _safe_delete(status)
        log.info("Voiced %d chars for user %s in %d part(s)", len(text), user_id, len(parts))
    finally:
        bot_state.busy.discard(user_id)
        bot_state.stopping.discard(user_id)


def _is_text_file(message: Message) -> bool:
    document = message.document
    if document is None:
        return False
    return Path(document.file_name or "").suffix.lower() == ".txt" or (document.mime_type or "").lower() == "text/plain"


def _decode(data: bytes) -> str:
    """Text of a .txt file: UTF-8 as phones and Macs save it, or what Windows Notepad writes."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1251", errors="replace")


async def on_text_file(
    message: Message, bot: Bot, settings: Settings, engine: VoiceEngine, bot_state: BotState
) -> None:
    """A .txt file is a text to voice: the way to send one of any length in a single message."""
    document = message.document
    if document.file_size and document.file_size > MAX_TEXT_FILE_BYTES:
        await message.answer(texts.too_big_text_file(document.file_size / 1024 / 1024, MAX_TEXT_FILE_BYTES // 2**20))
        return
    buffer = io.BytesIO()
    await bot.download(document.file_id, destination=buffer, timeout=180)
    text = _decode(buffer.getvalue()).strip()
    if not text:
        await message.answer(texts.TEXT_FILE_EMPTY)
        return
    await _voice_text(message, text, bot, settings, engine, bot_state)


async def on_other(message: Message) -> None:
    await message.answer(texts.UNSUPPORTED)


# --------------------------------------------------------------------------- errors


async def on_error(event: ErrorEvent) -> None:
    exc = event.exception
    if isinstance(exc, (EngineError, AudioError)):
        reply = texts.error(exc)
    else:
        log.error("Unhandled error", exc_info=exc)
        reply = texts.INTERNAL_ERROR
    update = event.update
    target = update.message or (update.callback_query.message if update.callback_query else None)
    if isinstance(target, Message):
        try:
            await target.answer(reply)
        except Exception:  # noqa: BLE001 — never fail inside the error handler
            pass


# --------------------------------------------------------------------------- wiring


def create_router() -> Router:
    """Build a router with all handlers (order matters: first match wins)."""
    router = Router(name="voice-bot")
    router.message.register(cmd_start, CommandStart())
    router.message.register(cmd_start, Command("help"))
    router.message.register(cmd_voice, Command("voice"))
    router.message.register(cmd_voices, Command("voices"))
    router.callback_query.register(on_voice_button, F.data.startswith("voice:"))
    router.message.register(cmd_delete, Command("delete"))
    router.message.register(cmd_users, Command("users"))
    router.message.register(cmd_add, Command("add"))
    router.message.register(cmd_remove, Command("remove"))
    router.callback_query.register(on_access_button, F.data.startswith("access:"))
    router.message.register(on_text_file, F.func(_is_text_file))
    router.message.register(on_media, F.video | F.video_note | F.voice | F.audio | F.document)
    router.callback_query.register(on_stop_button, F.data == STOP)
    router.callback_query.register(on_consent_no, F.data == "consent:no")
    router.callback_query.register(on_consent_yes, F.data == "consent:yes")
    router.message.register(on_unknown_command, F.text.startswith("/"))
    router.message.register(on_text, F.text)
    router.message.register(on_other)
    router.errors.register(on_error)
    return router
