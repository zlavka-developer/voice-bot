"""Telegram handlers: receive a voice sample, clone it, then voice any text with it."""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import aiohttp
from aiogram import BaseMiddleware, Bot, F, Router
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandStart
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    ErrorEvent,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    TelegramObject,
)
from aiogram.utils.chat_action import ChatActionSender

from . import texts
from .audio import AudioError, extract_voice_sample, mp3_to_ogg_opus
from .config import Settings
from .elevenlabs import ElevenLabsClient, ElevenLabsError
from .voices import VoiceRegistry

log = logging.getLogger(__name__)

PENDING_TTL_SECONDS = 30 * 60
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


class AccessMiddleware(BaseMiddleware):
    def __init__(self, settings: Settings):
        self.settings = settings

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        user = data.get("event_from_user")
        user_id = user.id if user else None
        if self.settings.is_allowed(user_id):
            return await handler(event, data)
        log.info("Rejected user %s", user_id)
        if isinstance(event, Message):
            await event.answer(texts.no_access(user_id))
        elif isinstance(event, CallbackQuery):
            await event.answer("Нет доступа", show_alert=True)
        return None


# --------------------------------------------------------------------------- helpers


def _consent_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=texts.CONSENT_YES, callback_data="consent:yes")],
            [InlineKeyboardButton(text=texts.CONSENT_NO, callback_data="consent:no")],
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


# --------------------------------------------------------------------------- commands


async def cmd_start(message: Message, settings: Settings) -> None:
    await message.answer(texts.start(settings.max_text_chars, settings.max_sample_seconds))


async def cmd_voice(message: Message, registry: VoiceRegistry) -> None:
    voice_id = await registry.get(message.from_user.id)
    await message.answer(texts.voice_status(voice_id is not None))


async def cmd_delete(message: Message, registry: VoiceRegistry, bot_state: BotState) -> None:
    pending = bot_state.pop_pending(message.from_user.id)
    if pending:
        pending.cleanup()
    count = await registry.delete(message.from_user.id)
    await message.answer(texts.deleted(count))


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

        sample = workdir / "sample.mp3"
        try:
            duration = await extract_voice_sample(src, sample, settings.max_sample_seconds)
        except AudioError as exc:
            await _safe_edit(status, f"⚠️ {exc}")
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
    registry: VoiceRegistry,
    bot_state: BotState,
) -> None:
    user = callback.from_user
    if user.id in bot_state.busy:
        await callback.answer(texts.BUSY, show_alert=True)
        return

    pending = bot_state.pop_pending(user.id)
    await callback.answer()
    if pending is None:
        await _show(callback, bot, texts.SAMPLE_EXPIRED)
        return

    bot_state.busy.add(user.id)
    try:
        status = await _show(callback, bot, texts.CLONING)
        label = f"@{user.username}" if user.username else f"id {user.id}"
        try:
            await registry.replace(
                user.id,
                pending.path,
                label=label,
                remove_background_noise=settings.remove_background_noise,
            )
        except ElevenLabsError as exc:
            reply = texts.elevenlabs_error(exc)
        except (aiohttp.ClientError, asyncio.TimeoutError):
            log.exception("Network error while cloning")
            reply = texts.NETWORK_ERROR
        else:
            log.info("Cloned voice for user %s (%.0fs sample)", user.id, pending.duration)
            reply = texts.cloned(settings.max_text_chars)
        await _safe_edit(status, reply)
    finally:
        pending.cleanup()
        bot_state.busy.discard(user.id)


# --------------------------------------------------------------------------- text to speech


async def on_unknown_command(message: Message) -> None:
    await message.answer(texts.UNKNOWN_COMMAND)


async def on_text(
    message: Message,
    bot: Bot,
    settings: Settings,
    registry: VoiceRegistry,
    elevenlabs: ElevenLabsClient,
    bot_state: BotState,
) -> None:
    user_id = message.from_user.id
    text = message.text.strip()
    if not text:
        await message.answer(texts.EMPTY_TEXT)
        return
    if len(text) > settings.max_text_chars:
        await message.answer(texts.text_too_long(len(text), settings.max_text_chars))
        return
    if user_id in bot_state.busy:
        await message.answer(texts.BUSY)
        return

    bot_state.busy.add(user_id)
    try:
        voice_id = await registry.get(user_id)
        if voice_id is None:
            await message.answer(texts.NO_VOICE)
            return

        status = await message.reply(texts.generating(len(text)))
        action = "record_voice" if settings.send_as == "voice" else "upload_document"
        try:
            async with ChatActionSender(bot=bot, chat_id=message.chat.id, action=action):
                audio = await elevenlabs.text_to_speech(
                    voice_id,
                    text,
                    model_id=settings.model_id,
                    output_format=settings.output_format,
                    voice_settings=settings.voice_settings,
                )
                if settings.send_as == "voice":
                    ogg = await mp3_to_ogg_opus(audio)
                    await message.reply_voice(BufferedInputFile(ogg, filename="voice.ogg"))
                else:
                    await message.reply_audio(
                        BufferedInputFile(audio, filename="voice.mp3"),
                        title=_audio_title(text),
                        performer="Клон голоса",
                    )
        except ElevenLabsError as exc:
            if exc.http_status == 404 or (exc.code or "").lower() == "voice_not_found":
                registry.forget(user_id)
                await _safe_edit(status, texts.VOICE_GONE)
            else:
                await _safe_edit(status, texts.elevenlabs_error(exc))
            return
        except AudioError as exc:
            await _safe_edit(status, f"⚠️ {exc}")
            return
        except (aiohttp.ClientError, asyncio.TimeoutError):
            log.exception("Network error during TTS")
            await _safe_edit(status, texts.NETWORK_ERROR)
            return
        await _safe_delete(status)
        log.info("Voiced %d chars for user %s", len(text), user_id)
    finally:
        bot_state.busy.discard(user_id)


async def on_other(message: Message) -> None:
    await message.answer(texts.UNSUPPORTED)


# --------------------------------------------------------------------------- errors


async def on_error(event: ErrorEvent) -> None:
    exc = event.exception
    if isinstance(exc, ElevenLabsError):
        reply = texts.elevenlabs_error(exc)
    elif isinstance(exc, (aiohttp.ClientError, asyncio.TimeoutError)):
        log.warning("Network error: %r", exc)
        reply = texts.NETWORK_ERROR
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
    router.message.register(cmd_delete, Command("delete"))
    router.message.register(on_media, F.video | F.video_note | F.voice | F.audio | F.document)
    router.callback_query.register(on_consent_no, F.data == "consent:no")
    router.callback_query.register(on_consent_yes, F.data == "consent:yes")
    router.message.register(on_unknown_command, F.text.startswith("/"))
    router.message.register(on_text, F.text)
    router.message.register(on_other)
    router.errors.register(on_error)
    return router
