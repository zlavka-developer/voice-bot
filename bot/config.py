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


def _webapp_url() -> str:
    """WEBAPP_URL, or the public domain Railway gave the service."""
    url = os.getenv("WEBAPP_URL", "").strip()
    domain = os.getenv("RAILWAY_PUBLIC_DOMAIN", "").strip()
    if not url and domain:
        url = f"https://{domain}"
    if url and not url.startswith("https://"):
        raise ConfigError("WEBAPP_URL должен начинаться с https:// (Telegram открывает мини-приложения только по https)")
    return url.rstrip("/")


@dataclass(frozen=True)
class Settings:
    telegram_token: str
    # Empty set = bot is open to everyone (and everyone shares your server's CPU).
    allowed_user_ids: frozenset[int] = field(default_factory=frozenset)
    # Who may let other people in from inside Telegram (default: everyone in allowed_user_ids).
    admin_user_ids: frozenset[int] = field(default_factory=frozenset)
    max_text_chars: int = 0             # 0 = no limit
    # Where cloned voices and the downloaded model are stored (mount a volume here).
    data_dir: Path = Path("data")
    # How much of the uploaded audio is used as the cloning sample.
    max_sample_seconds: int = 60
    min_sample_seconds: int = 5
    # "file" = mp3 sent as a document, "audio" = mp3 with a player,
    # "voice" = Telegram voice message (ogg/opus).
    send_as: str = "file"
    # Custom (premium) emoji in messages and on buttons; shown when the bot's owner has
    # Telegram Premium, ordinary emoji otherwise.
    premium_emoji: bool = True
    speed: float = 1.0
    # Minimum pauses at punctuation, in milliseconds (all three 0 = leave pacing to the model).
    pause_comma_ms: int = 240
    pause_sentence_ms: int = 500
    pause_paragraph_ms: int = 900
    # Sampling steps of the voice model: 8 is the fastest setting without audible loss; 16 is
    # twice as slow.
    steps: int = 8
    # "auto" = bfloat16 when the CPU computes it natively (Intel AMX / AVX512-BF16, ~2.5x
    # faster), otherwise float32. Can be forced to "bf16" or "fp32".
    precision: str = "auto"
    # CPU threads for the neural network (0 = all CPUs available to the container).
    threads: int = 0
    # How many text units are generated between progress updates.
    batch_size: int = 2
    # Unload the model after this many minutes without requests (0 = keep loaded).
    idle_unload_minutes: int = 10
    # Telegram Bot API lets bots download files up to 20 MB.
    max_download_bytes: int = 20 * 1024 * 1024
    # Public https address of the mini app (the page with the ready-made voices). Empty = the
    # voices are chosen with buttons in the chat only.
    webapp_url: str = ""
    # Port of the small web server that serves the mini app.
    port: int = 8080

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

        send_as = os.getenv("SEND_AS", "").strip().lower() or "file"
        if send_as not in {"file", "audio", "voice"}:
            raise ConfigError("SEND_AS должно быть 'file', 'audio' или 'voice'")

        settings = cls(
            telegram_token=token,
            allowed_user_ids=_get_ids("ALLOWED_USER_IDS"),
            admin_user_ids=_get_ids("ADMIN_USER_IDS"),
            max_text_chars=_get_int("MAX_TEXT_CHARS", 0),
            data_dir=Path(os.getenv("DATA_DIR", "").strip() or "data"),
            max_sample_seconds=_get_int("MAX_SAMPLE_SECONDS", 60),
            min_sample_seconds=_get_int("MIN_SAMPLE_SECONDS", 5),
            send_as=send_as,
            premium_emoji=_get_bool("PREMIUM_EMOJI", True),
            speed=_get_float("VOICE_SPEED", 1.0),
            pause_comma_ms=_get_int("PAUSE_COMMA_MS", 240),
            pause_sentence_ms=_get_int("PAUSE_SENTENCE_MS", 500),
            pause_paragraph_ms=_get_int("PAUSE_PARAGRAPH_MS", 900),
            steps=_get_int("TTS_STEPS", 8),
            precision=os.getenv("TTS_PRECISION", "").strip().lower() or "auto",
            threads=_get_int("TORCH_THREADS", 0),
            batch_size=_get_int("TTS_BATCH_SIZE", 2),
            idle_unload_minutes=_get_int("IDLE_UNLOAD_MINUTES", 10),
            webapp_url=_webapp_url(),
            port=_get_int("PORT", 8080),
        )
        if settings.max_text_chars < 0:
            raise ConfigError("MAX_TEXT_CHARS не может быть отрицательным (0 — без ограничения)")
        if not 4 <= settings.steps <= 64:
            raise ConfigError("TTS_STEPS должно быть от 4 до 64")
        if settings.precision not in {"auto", "bf16", "fp32"}:
            raise ConfigError("TTS_PRECISION должно быть auto, bf16 или fp32")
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
