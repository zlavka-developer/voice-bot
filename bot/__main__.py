"""Entry point: ``python -m bot``."""

from __future__ import annotations

import asyncio
import logging
import shutil
import sys
from typing import Any

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import BotCommand

from .config import ConfigError, Settings
from .engine import XttsEngine
from .handlers import AccessMiddleware, BotState, create_router

log = logging.getLogger("bot")


def build_engine(settings: Settings) -> XttsEngine:
    return XttsEngine(
        voices_dir=settings.voices_dir,
        model_dir=settings.model_dir,
        language=settings.language,
        threads=settings.threads,
        idle_unload_seconds=settings.idle_unload_minutes * 60,
        speed=settings.speed,
        temperature=settings.temperature,
    )


def build_dispatcher(settings: Settings, engine: Any) -> Dispatcher:
    dp = Dispatcher(settings=settings, engine=engine, bot_state=BotState())
    access = AccessMiddleware(settings)
    dp.message.outer_middleware(access)
    dp.callback_query.outer_middleware(access)
    dp.include_router(create_router())
    return dp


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
    engine.start()  # downloads the model on first run (~1.9 GB) in the background
    bot = Bot(settings.telegram_token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = build_dispatcher(settings, engine)

    await bot.set_my_commands(
        [
            BotCommand(command="start", description="Как пользоваться"),
            BotCommand(command="voice", description="Есть ли сохранённый голос"),
            BotCommand(command="delete", description="Удалить мой голос"),
        ]
    )
    me = await bot.get_me()
    log.info("Bot @%s started (XTTS-v2, data in %s, max %d chars)", me.username, settings.data_dir, settings.max_text_chars)
    try:
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    finally:
        await engine.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
