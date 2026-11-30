"""Minimal async client for the parts of the ElevenLabs API this bot needs."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import aiohttp

log = logging.getLogger(__name__)


class ElevenLabsError(Exception):
    def __init__(self, http_status: int, code: str | None, message: str):
        super().__init__(f"[{http_status}] {code or '-'}: {message}")
        self.http_status = http_status
        self.code = code
        self.message = message


def _parse_error(http_status: int, body: bytes) -> ElevenLabsError:
    text = body.decode(errors="replace")
    code: str | None = None
    message = text.strip()[:500] or f"HTTP {http_status}"
    try:
        data: Any = json.loads(text)
    except ValueError:
        return ElevenLabsError(http_status, code, message)

    detail = data.get("detail", data) if isinstance(data, dict) else data
    if isinstance(detail, dict):
        code = detail.get("status") or detail.get("code") or detail.get("type")
        message = str(detail.get("message") or detail.get("msg") or message)
    elif isinstance(detail, list) and detail:  # FastAPI-style validation errors
        first = detail[0]
        message = str(first.get("msg", first)) if isinstance(first, dict) else str(first)
    elif isinstance(detail, str):
        message = detail
    return ElevenLabsError(http_status, code, message)


class ElevenLabsClient:
    def __init__(self, api_key: str, base_url: str = "https://api.elevenlabs.io"):
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._session: aiohttp.ClientSession | None = None

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={"xi-api-key": self._api_key},
                # Long texts can take a while to synthesise.
                timeout=aiohttp.ClientTimeout(total=600, sock_connect=30),
            )
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

    async def _request(self, method: str, path: str, **kwargs: Any) -> bytes:
        if not self._api_key:
            raise ElevenLabsError(401, "missing_api_key", "ELEVENLABS_API_KEY is not set")
        session = self._get_session()
        async with session.request(method, f"{self._base_url}{path}", **kwargs) as resp:
            body = await resp.read()
            if resp.status >= 400:
                err = _parse_error(resp.status, body)
                log.warning("ElevenLabs %s %s failed: %s", method, path, err)
                raise err
            return body

    async def create_voice(
        self,
        name: str,
        sample: Path,
        *,
        description: str | None = None,
        labels: dict[str, str] | None = None,
        remove_background_noise: bool = False,
    ) -> str:
        """Instant Voice Cloning (POST /v1/voices/add). Returns the new voice_id."""
        form = aiohttp.FormData()
        form.add_field("name", name)
        form.add_field("remove_background_noise", "true" if remove_background_noise else "false")
        if description:
            form.add_field("description", description)
        if labels:
            form.add_field("labels", json.dumps(labels))
        with sample.open("rb") as fh:
            form.add_field("files", fh, filename=sample.name, content_type="audio/mpeg")
            body = await self._request("POST", "/v1/voices/add", data=form)
        return json.loads(body)["voice_id"]

    async def delete_voice(self, voice_id: str) -> None:
        await self._request("DELETE", f"/v1/voices/{voice_id}")

    async def find_voice_ids_by_name(self, name: str) -> list[str]:
        """Return ids of the account's own voices whose name equals ``name`` exactly."""
        ids: list[str] = []
        params: dict[str, str] = {"search": name, "voice_type": "personal", "page_size": "100"}
        while True:
            body = await self._request("GET", "/v2/voices", params=params)
            data = json.loads(body)
            ids += [v["voice_id"] for v in data.get("voices", []) if v.get("name") == name]
            token = data.get("next_page_token")
            if not data.get("has_more") or not token:
                return ids
            params["next_page_token"] = token

    async def text_to_speech(
        self,
        voice_id: str,
        text: str,
        *,
        model_id: str,
        output_format: str = "mp3_44100_128",
        voice_settings: dict[str, Any] | None = None,
    ) -> bytes:
        payload: dict[str, Any] = {"text": text, "model_id": model_id}
        if voice_settings:
            payload["voice_settings"] = voice_settings
        return await self._request(
            "POST",
            f"/v1/text-to-speech/{voice_id}",
            params={"output_format": output_format},
            json=payload,
            headers={"Accept": "audio/mpeg"},
        )
