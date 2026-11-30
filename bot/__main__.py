"""Entry point: ``python -m bot``."""

from __future__ import annotations

import asyncio
import logging
import shutil
import sys

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import BotCommand

from .config import ConfigError, Settings
from .elevenlabs import ElevenLabsClient
from .handlers import AccessMiddleware, BotState, create_router
from .voices import VoiceRegistry

log = logging.getLogger("bot")


def build_dispatcher(settings: Settings, elevenlabs: ElevenLabsClient) -> Dispatcher:
    dp = Dispatcher(
        settings=settings,
        elevenlabs=elevenlabs,
        registry=VoiceRegistry(elevenlabs),
        bot_state=BotState(),
    )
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

    if not settings.elevenlabs_api_key:
        log.warning("ELEVENLABS_API_KEY не задан — бот работает, но клонировать и озвучивать не сможет.")
    if not settings.allowed_user_ids:
        log.warning(
            "ALLOWED_USER_IDS не задан — ботом может пользоваться кто угодно за счёт ваших "
            "кредитов ElevenLabs."
        )

    elevenlabs = ElevenLabsClient(settings.elevenlabs_api_key, settings.elevenlabs_base_url)
    bot = Bot(settings.telegram_token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = build_dispatcher(settings, elevenlabs)

    await bot.set_my_commands(
        [
            BotCommand(command="start", description="Как пользоваться"),
            BotCommand(command="voice", description="Есть ли сохранённый голос"),
            BotCommand(command="delete", description="Удалить мой голос"),
        ]
    )
    me = await bot.get_me()
    log.info("Bot @%s started (model=%s, max %d chars)", me.username, settings.model_id, settings.max_text_chars)
    try:
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    finally:
        await elevenlabs.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
