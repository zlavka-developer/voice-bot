"""Bot configuration loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv


class ConfigError(RuntimeError):
    pass


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on", "да"}


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} должно быть целым числом, получено: {raw!r}") from exc


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} должно быть числом, получено: {raw!r}") from exc


def _get_ids(name: str) -> frozenset[int]:
    raw = os.getenv(name, "")
    ids: set[int] = set()
    for part in raw.replace(";", ",").replace(" ", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            ids.add(int(part))
        except ValueError as exc:
            raise ConfigError(f"{name}: некорректный Telegram ID {part!r}") from exc
    return frozenset(ids)


@dataclass(frozen=True)
class Settings:
    telegram_token: str
    elevenlabs_api_key: str
    # Empty set = bot is open to everyone (every request spends YOUR ElevenLabs credits!).
    allowed_user_ids: frozenset[int] = field(default_factory=frozenset)
    max_text_chars: int = 4000
    model_id: str = "eleven_multilingual_v2"
    output_format: str = "mp3_44100_128"
    # How much of the uploaded audio is used as the cloning sample.
    max_sample_seconds: int = 180
    min_sample_seconds: int = 5
    remove_background_noise: bool = False
    # "audio" = mp3 file with a player, "voice" = Telegram voice message (ogg/opus).
    send_as: str = "audio"
    stability: float = 0.5
    similarity_boost: float = 0.85
    style: float = 0.0
    speed: float = 1.0
    elevenlabs_base_url: str = "https://api.elevenlabs.io"
    # Telegram Bot API lets bots download files up to 20 MB.
    max_download_bytes: int = 20 * 1024 * 1024

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        api_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
        if not token:
            raise ConfigError("Не задана переменная окружения TELEGRAM_BOT_TOKEN. См. .env.example")
        # ELEVENLABS_API_KEY may be empty: the bot still starts (so /start and access
        # control work) and tells users that cloning is not configured yet.

        send_as = os.getenv("SEND_AS", "audio").strip().lower() or "audio"
        if send_as not in {"audio", "voice"}:
            raise ConfigError("SEND_AS должно быть 'audio' или 'voice'")

        settings = cls(
            telegram_token=token,
            elevenlabs_api_key=api_key,
            allowed_user_ids=_get_ids("ALLOWED_USER_IDS"),
            max_text_chars=_get_int("MAX_TEXT_CHARS", 4000),
            model_id=os.getenv("ELEVENLABS_MODEL_ID", "").strip() or "eleven_multilingual_v2",
            output_format=os.getenv("ELEVENLABS_OUTPUT_FORMAT", "").strip() or "mp3_44100_128",
            max_sample_seconds=_get_int("MAX_SAMPLE_SECONDS", 180),
            min_sample_seconds=_get_int("MIN_SAMPLE_SECONDS", 5),
            remove_background_noise=_get_bool("REMOVE_BACKGROUND_NOISE", False),
            send_as=send_as,
            stability=_get_float("VOICE_STABILITY", 0.5),
            similarity_boost=_get_float("VOICE_SIMILARITY", 0.85),
            style=_get_float("VOICE_STYLE", 0.0),
            speed=_get_float("VOICE_SPEED", 1.0),
            elevenlabs_base_url=os.getenv("ELEVENLABS_BASE_URL", "").strip() or "https://api.elevenlabs.io",
        )
        if settings.max_text_chars < 1:
            raise ConfigError("MAX_TEXT_CHARS должно быть больше 0")
        if not settings.output_format.startswith("mp3_"):
            raise ConfigError("ELEVENLABS_OUTPUT_FORMAT должен быть mp3_* (например mp3_44100_128)")
        if settings.min_sample_seconds >= settings.max_sample_seconds:
            raise ConfigError("MIN_SAMPLE_SECONDS должно быть меньше MAX_SAMPLE_SECONDS")
        return settings

    def is_allowed(self, user_id: int | None) -> bool:
        if not self.allowed_user_ids:
            return True
        return user_id is not None and user_id in self.allowed_user_ids

    @property
    def voice_settings(self) -> dict[str, float | bool]:
        return {
            "stability": self.stability,
            "similarity_boost": self.similarity_boost,
            "style": self.style,
            "speed": self.speed,
            "use_speaker_boost": True,
        }
