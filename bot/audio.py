"""ffmpeg helpers: pull a clean voice sample out of a video/audio file, convert TTS output."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

log = logging.getLogger(__name__)


class AudioError(Exception):
    """Error with a message that can be shown to the user as-is."""


async def _run(*args: str, stdin: bytes | None = None) -> tuple[int, bytes, bytes]:
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate(stdin)
    return proc.returncode or 0, out, err


async def probe_duration(path: Path) -> float:
    code, out, err = await _run(
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    )
    if code != 0:
        raise AudioError("Не удалось прочитать файл. Попробуйте другой формат.")
    try:
        return float(out.decode().strip())
    except ValueError:
        raise AudioError("Не удалось определить длительность файла.") from None


async def extract_voice_sample(src: Path, dst: Path, max_seconds: int) -> float:
    """Extract the first audio track of ``src`` into a mono 44.1 kHz mp3 at ``dst``.

    Only the first ``max_seconds`` are kept (ElevenLabs instant cloning does not benefit
    from more than ~2-3 minutes). Returns the duration of the produced sample in seconds.
    """
    code, _, err = await _run(
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src),
        "-map", "0:a:0",          # first audio track; fails clearly if there is none
        "-vn", "-sn", "-dn",
        "-t", str(max_seconds),
        "-ac", "1", "-ar", "44100",
        "-af", "highpass=f=60,loudnorm=I=-16:TP=-1.5:LRA=11",
        "-c:a", "libmp3lame", "-b:a", "128k",
        str(dst),
    )
    if code != 0:
        stderr = err.decode(errors="replace")
        log.warning("ffmpeg failed for %s: %s", src.name, stderr.strip()[-500:])
        if "matches no streams" in stderr or "does not contain any stream" in stderr:
            raise AudioError("В этом файле нет звуковой дорожки — голос взять неоткуда.")
        raise AudioError("Не получилось извлечь звук из файла. Попробуйте другой файл или формат.")
    if not dst.exists() or dst.stat().st_size == 0:
        raise AudioError("После обработки звук оказался пустым. Попробуйте другой файл.")
    return await probe_duration(dst)


async def mp3_to_ogg_opus(mp3: bytes) -> bytes:
    """Convert mp3 bytes to OGG/Opus so Telegram shows it as a voice message."""
    code, out, err = await _run(
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "mp3", "-i", "pipe:0",
        "-c:a", "libopus", "-b:a", "64k", "-ac", "1", "-ar", "48000",
        "-f", "ogg", "pipe:1",
        stdin=mp3,
    )
    if code != 0 or not out:
        log.error("mp3->ogg conversion failed: %s", err.decode(errors="replace")[-500:])
        raise AudioError("Не удалось сконвертировать аудио в голосовое сообщение.")
    return out
