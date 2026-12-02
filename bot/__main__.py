"""Entry point: ``python -m bot``."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import sys
from typing import Any

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.base import BaseSession
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramAPIError
from aiogram.types import BotCommand, BotCommandScopeChat, MenuButtonWebApp, WebAppInfo

from . import texts, webapp
from .access import AccessStore
from .config import ConfigError, Settings
from .engine import VoiceEngine, effective_cpus
from .pauses import PauseSettings
from .handlers import AccessMiddleware, BotState, create_router
from .premium import PremiumEmojiGuard, known_ids

log = logging.getLogger("bot")


def pause_settings(settings: Settings) -> PauseSettings | None:
    comma, sentence, paragraph = (
        settings.pause_comma_ms / 1000, settings.pause_sentence_ms / 1000, settings.pause_paragraph_ms / 1000
    )
    if comma == sentence == paragraph == 0:
        return None
    return PauseSettings(comma=comma, sentence=sentence, ellipsis=sentence * 1.4, paragraph=max(paragraph, sentence))


def build_engine(settings: Settings) -> VoiceEngine:
    return VoiceEngine(
        voices_dir=settings.voices_dir,
        models_dir=settings.models_dir,
        threads=settings.threads,
        batch_size=settings.batch_size,
        idle_unload_seconds=settings.idle_unload_minutes * 60,
        steps=settings.steps,
        precision=settings.precision,
        speed=settings.speed,
        pauses=pause_settings(settings),
    )


def build_bot(settings: Settings, session: BaseSession | None = None) -> Bot:
    bot = Bot(settings.telegram_token, session=session, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    bot.session.middleware(PremiumEmojiGuard(enabled=settings.premium_emoji))
    return bot


async def check_custom_emoji(bot: Bot) -> None:
    """Log whether Telegram knows the custom emoji used in the texts (a wrong ID shows as its
    ordinary emoji, which is easy to miss)."""
    wanted = known_ids()
    try:
        found = {s.custom_emoji_id for s in await bot.get_custom_emoji_stickers(custom_emoji_ids=wanted)}
    except TelegramAPIError as exc:
        log.warning("Could not check the custom emoji: %s", exc)
        return
    missing = [emoji_id for emoji_id in wanted if emoji_id not in found]
    log.info("Custom emoji: %d of %d found%s", len(wanted) - len(missing), len(wanted),
             f", unknown IDs: {missing}" if missing else "")


def build_dispatcher(settings: Settings, engine: Any) -> Dispatcher:
    access = AccessStore(
        settings.data_dir / "access.json", owners=settings.allowed_user_ids, admins=settings.admin_user_ids
    )
    dp = Dispatcher(settings=settings, engine=engine, bot_state=BotState(), access=access)
    middleware = AccessMiddleware(access)
    dp.message.outer_middleware(middleware)
    dp.callback_query.outer_middleware(middleware)
    dp.include_router(create_router())
    return dp


def describe_host() -> str:
    """CPU / memory summary for the logs (helps choosing settings for the server)."""
    def read(path: str) -> str:
        try:
            with open(path) as fh:
                return fh.read()
        except OSError:
            return ""

    cpuinfo = read("/proc/cpuinfo")
    model = next((l.split(":", 1)[1].strip() for l in cpuinfo.splitlines() if l.startswith("model name")), "?")
    flags = next((l.split(":", 1)[1].split() for l in cpuinfo.splitlines() if l.startswith("flags")), [])
    wanted = ["avx2", "avx512f", "avx512_vnni", "avx512_bf16", "amx_bf16", "amx_int8"]
    cores = effective_cpus()
    mem_total = next((int(l.split()[1]) // 1024 for l in read("/proc/meminfo").splitlines() if l.startswith("MemTotal")), 0)
    cg_mem = (read("/sys/fs/cgroup/memory.max") or read("/sys/fs/cgroup/memory/memory.limit_in_bytes")).strip()
    cg_cpu = read("/sys/fs/cgroup/cpu.max").strip()
    limit = f"{int(cg_mem) // 2**20} MB" if cg_mem.isdigit() else (cg_mem or "?")
    return (
        f"cpu='{model}' cores={cores} cpu.max='{cg_cpu or '?'}' ram={mem_total} MB "
        f"ram_limit={limit} flags={[f for f in wanted if f in flags]}"
    )


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        log.error("%s", exc)
        sys.exit(1)

    log.info("Host: %s", describe_host())
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            log.error("%s не найден. Установите ffmpeg (см. README).", tool)
            sys.exit(1)

    if not settings.allowed_user_ids:
        log.warning(
            "ALLOWED_USER_IDS не задан — ботом может пользоваться кто угодно "
            "(и нагружать ваш сервер)."
        )

    engine = build_engine(settings)
    engine.start()  # downloads the models on first run (~5 GB) in the background
    if os.getenv("BENCHMARK_ON_START", "").strip():   # diagnostic: log the generation speed of this server
        benchmark_task = asyncio.create_task(engine.benchmark())
        benchmark_task.add_done_callback(lambda t: t.cancelled() or t.exception())
    bot = build_bot(settings)
    dp = build_dispatcher(settings, engine)

    commands = [
        BotCommand(command="start", description="Как пользоваться"),
        BotCommand(command="voices", description="Готовые голоса: послушать и выбрать"),
        BotCommand(command="voice", description="Каким голосом я говорю"),
        BotCommand(command="delete", description="Удалить мой голос"),
    ]
    await bot.set_my_commands(commands)
    access: AccessStore = dp["access"]
    for admin_id in access.admins:      # the owner also sees the access-management command in the menu
        try:
            await bot.set_my_commands(
                commands + [BotCommand(command="users", description="Кто может пользоваться ботом")],
                scope=BotCommandScopeChat(chat_id=admin_id),
            )
        except Exception as exc:  # noqa: BLE001 — e.g. the owner has not opened the bot yet
            log.warning("Could not set the owner menu for %s: %s", admin_id, exc)
    if settings.premium_emoji:
        await check_custom_emoji(bot)
    # The mini app: a page with the ready-made voices, opened from the chat menu or /voices.
    web_runner = await webapp.start(webapp.create_app(bot, engine, access, settings.telegram_token), settings.port)
    if settings.webapp_url:
        try:
            await bot.set_chat_menu_button(
                menu_button=MenuButtonWebApp(text=texts.MENU_BUTTON, web_app=WebAppInfo(url=settings.webapp_url))
            )
            log.info("Mini app: %s", settings.webapp_url)
        except Exception as exc:  # noqa: BLE001 — the bot works without the menu button
            log.warning("Could not set the menu button: %s", exc)
    else:
        log.info("Mini app has no public address (WEBAPP_URL): voices are chosen in the chat only")
    me = await bot.get_me()
    limit = f"max {settings.max_text_chars} chars" if settings.max_text_chars else "texts of any length"
    log.info("Bot @%s started (ESpeech-TTS, data in %s, %s)", me.username, settings.data_dir, limit)
    try:
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    finally:
        await web_runner.cleanup()
        await engine.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
