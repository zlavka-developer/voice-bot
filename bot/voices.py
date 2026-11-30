"""Maps Telegram users to their cloned ElevenLabs voice.

No database is needed: every user's voice is stored in ElevenLabs under the name
``tg-<telegram user id>``, so the mapping survives bot restarts and redeploys.
An in-memory cache avoids a lookup on every message.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .elevenlabs import ElevenLabsClient, ElevenLabsError

log = logging.getLogger(__name__)


def voice_name(user_id: int) -> str:
    return f"tg-{user_id}"


class VoiceRegistry:
    def __init__(self, client: ElevenLabsClient):
        self._client = client
        self._cache: dict[int, str] = {}

    async def get(self, user_id: int) -> str | None:
        if user_id in self._cache:
            return self._cache[user_id]
        ids = await self._client.find_voice_ids_by_name(voice_name(user_id))
        if ids:
            self._cache[user_id] = ids[0]
            return ids[0]
        return None

    def forget(self, user_id: int) -> None:
        self._cache.pop(user_id, None)

    async def replace(
        self, user_id: int, sample: Path, *, label: str, remove_background_noise: bool
    ) -> str:
        """Clone a new voice from ``sample`` and delete the user's previous one(s)."""
        name = voice_name(user_id)
        old_ids = await self._client.find_voice_ids_by_name(name)
        # Create first, delete after: if cloning fails the user keeps the old voice.
        new_id = await self._client.create_voice(
            name,
            sample,
            description=f"Telegram voice-bot clone for {label}",
            remove_background_noise=remove_background_noise,
        )
        self._cache[user_id] = new_id
        for old_id in old_ids:
            if old_id == new_id:
                continue
            try:
                await self._client.delete_voice(old_id)
            except ElevenLabsError as exc:  # not fatal — just leaves an extra voice
                log.warning("Could not delete old voice %s: %s", old_id, exc)
        return new_id

    async def delete(self, user_id: int) -> int:
        """Delete all of the user's voices. Returns how many were deleted."""
        ids = await self._client.find_voice_ids_by_name(voice_name(user_id))
        for voice_id in ids:
            await self._client.delete_voice(voice_id)
        self.forget(user_id)
        return len(ids)
