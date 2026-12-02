"""The mini app: a page inside Telegram where the ready-made voices can be heard and chosen.

A small web server next to the bot serves the page, the voice samples and two calls for the
page. Telegram signs who opened the page (``initData``); the server checks that signature
with the bot token, so nobody can choose a voice for somebody else, and only people who may
use the bot can choose at all. The voiceover itself stays in the chat.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl

from aiogram import Bot
from aiogram.exceptions import TelegramAPIError
from aiohttp import web

from . import presets, texts
from .access import AccessStore

log = logging.getLogger(__name__)

PAGE = Path(__file__).parent / "static" / "voices.html"
MAX_AGE_SECONDS = 24 * 3600


def verify_init_data(init_data: str, token: str, max_age: int = MAX_AGE_SECONDS, now: float | None = None) -> dict | None:
    """The Telegram user who opened the page, or None when the signature is wrong or too old.

    https://core.telegram.org/bots/webapps#validating-data-received-via-the-mini-app
    """
    try:
        fields = dict(parse_qsl(init_data, keep_blank_values=True, strict_parsing=True))
    except ValueError:
        return None
    received = fields.pop("hash", "")
    if not received or "user" not in fields:
        return None
    check = "\n".join(f"{key}={value}" for key, value in sorted(fields.items()))
    secret = hmac.new(b"WebAppData", token.encode(), hashlib.sha256).digest()
    expected = hmac.new(secret, check.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, received):
        return None
    try:
        if (now or time.time()) - int(fields.get("auth_date", "0")) > max_age:
            return None
        user = json.loads(fields["user"])
        return user if isinstance(user.get("id"), int) else None
    except (ValueError, AttributeError):
        return None


def create_app(bot: Bot, engine: Any, access: AccessStore, token: str) -> web.Application:
    async def who(request: web.Request) -> tuple[dict, dict]:
        """(the verified user, the request body); refuses everybody else."""
        try:
            body = await request.json()
        except ValueError:
            raise web.HTTPBadRequest(text="bad request") from None
        user = verify_init_data(str(body.get("initData", "")), token) if isinstance(body, dict) else None
        if user is None:
            raise web.HTTPUnauthorized(text="open this page from the bot")
        if not access.is_allowed(user["id"]):
            raise web.HTTPForbidden(text="no access")
        return user, body

    def state(user_id: int) -> dict:
        preset = engine.selected_preset(user_id)
        has_own = engine.has_own_voice(user_id)
        return {"selected": preset.id if preset else ("own" if has_own else None), "has_own": has_own}

    async def page(_: web.Request) -> web.StreamResponse:
        return web.FileResponse(PAGE, headers={"Cache-Control": "no-cache"})

    async def voices(_: web.Request) -> web.Response:
        return web.json_response(
            [{"id": v.id, "name": v.name, "about": v.about, "preview": f"preview/{v.id}.mp3"} for v in presets.catalog()]
        )

    async def preview(request: web.Request) -> web.StreamResponse:
        preset = presets.get(request.match_info["voice"])
        if preset is None or not preset.preview.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(preset.preview, headers={"Cache-Control": "public, max-age=86400"})

    async def get_state(request: web.Request) -> web.Response:
        user, _ = await who(request)
        return web.json_response(state(user["id"]))

    async def select(request: web.Request) -> web.Response:
        user, body = await who(request)
        voice = str(body.get("voice", ""))
        if voice == "own":
            if not engine.select_own(user["id"]):
                raise web.HTTPConflict(text="no voice of your own yet")
            message = texts.OWN_VOICE_SELECTED
        else:
            preset = presets.get(voice)
            if preset is None:
                raise web.HTTPNotFound(text="unknown voice")
            engine.select_preset(user["id"], preset.id)
            message = texts.preset_selected(preset.name)
        try:
            await bot.send_message(user["id"], message)        # the chat is where the work continues
        except TelegramAPIError as exc:
            log.warning("Could not confirm the voice choice to %s: %s", user["id"], exc)
        return web.json_response(state(user["id"]))

    async def health(_: web.Request) -> web.Response:
        return web.Response(text="ok")

    app = web.Application(client_max_size=64 * 1024)
    app.router.add_get("/", page)
    app.router.add_get("/health", health)
    app.router.add_get("/api/voices", voices)
    app.router.add_get("/preview/{voice}.mp3", preview)
    app.router.add_post("/api/state", get_state)
    app.router.add_post("/api/select", select)
    return app


async def start(app: web.Application, port: int) -> web.AppRunner:
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", port).start()
    log.info("Mini app is served on port %d", port)
    return runner
