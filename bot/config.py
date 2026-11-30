"""Bot configuration loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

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
    # Empty set = bot is open to everyone (and everyone shares your server's CPU).
    allowed_user_ids: frozenset[int] = field(default_factory=frozenset)
    # Who may let other people in from inside Telegram (default: everyone in allowed_user_ids).
    admin_user_ids: frozenset[int] = field(default_factory=frozenset)
    max_text_chars: int = 4000
    # Where cloned voices and the downloaded model are stored (mount a volume here).
    data_dir: Path = Path("data")
    # "auto" = Russian unless the text is Latin-only (then English); or a fixed code like "ru".
    language: str = "auto"
    # How much of the uploaded audio is used as the cloning sample.
    max_sample_seconds: int = 60
    min_sample_seconds: int = 5
    # "audio" = mp3 file with a player, "voice" = Telegram voice message (ogg/opus).
    send_as: str = "audio"
    speed: float = 1.0
    # Russian texts: restore "ё" and make unstressed "о" sound right (see bot/stress.py).
    fix_stress: bool = True
    # Minimum pauses at punctuation, in milliseconds (all three 0 = leave pacing to the model).
    pause_comma_ms: int = 240
    pause_sentence_ms: int = 500
    pause_paragraph_ms: int = 900
    temperature: float = 0.9
    # CPU threads for the neural network (0 = all CPUs available to the container).
    threads: int = 0
    # How many text chunks are generated at once (bigger = faster for long texts, more RAM).
    batch_size: int = 4
    # Unload the model after this many minutes without requests (0 = keep loaded).
    idle_unload_minutes: int = 10
    # Telegram Bot API lets bots download files up to 20 MB.
    max_download_bytes: int = 20 * 1024 * 1024

    @property
    def voices_dir(self) -> Path:
        return self.data_dir / "voices"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        if not token:
            raise ConfigError("Не задана переменная окружения TELEGRAM_BOT_TOKEN. См. .env.example")

        send_as = os.getenv("SEND_AS", "audio").strip().lower() or "audio"
        if send_as not in {"audio", "voice"}:
            raise ConfigError("SEND_AS должно быть 'audio' или 'voice'")

        settings = cls(
            telegram_token=token,
            allowed_user_ids=_get_ids("ALLOWED_USER_IDS"),
            admin_user_ids=_get_ids("ADMIN_USER_IDS"),
            max_text_chars=_get_int("MAX_TEXT_CHARS", 4000),
            data_dir=Path(os.getenv("DATA_DIR", "").strip() or "data"),
            language=os.getenv("TTS_LANGUAGE", "").strip().lower() or "auto",
            max_sample_seconds=_get_int("MAX_SAMPLE_SECONDS", 60),
            min_sample_seconds=_get_int("MIN_SAMPLE_SECONDS", 5),
            send_as=send_as,
            speed=_get_float("VOICE_SPEED", 1.0),
            fix_stress=_get_bool("FIX_STRESS", True),
            pause_comma_ms=_get_int("PAUSE_COMMA_MS", 240),
            pause_sentence_ms=_get_int("PAUSE_SENTENCE_MS", 500),
            pause_paragraph_ms=_get_int("PAUSE_PARAGRAPH_MS", 900),
            temperature=_get_float("VOICE_TEMPERATURE", 0.9),
            threads=_get_int("TORCH_THREADS", 0),
            batch_size=_get_int("TTS_BATCH_SIZE", 4),
            idle_unload_minutes=_get_int("IDLE_UNLOAD_MINUTES", 10),
        )
        if settings.max_text_chars < 1:
            raise ConfigError("MAX_TEXT_CHARS должно быть больше 0")
        if not 1 <= settings.batch_size <= 16:
            raise ConfigError("TTS_BATCH_SIZE должно быть от 1 до 16")
        for name in ("pause_comma_ms", "pause_sentence_ms", "pause_paragraph_ms"):
            if not 0 <= getattr(settings, name) <= 5000:
                raise ConfigError(f"{name.upper()} должно быть от 0 до 5000 (миллисекунды)")
        if not 0.5 <= settings.speed <= 2.0:
            raise ConfigError("VOICE_SPEED должно быть от 0.5 до 2.0")
        if settings.min_sample_seconds >= settings.max_sample_seconds:
            raise ConfigError("MIN_SAMPLE_SECONDS должно быть меньше MAX_SAMPLE_SECONDS")
        return settings
