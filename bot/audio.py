"""ffmpeg helpers: pull a clean voice sample out of a video/audio file, encode the result."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

log = logging.getLogger(__name__)


class AudioError(Exception):
    """Error with a message that can be shown to the user as-is."""


async def _run(*args: str) -> tuple[int, bytes, bytes]:
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate()
    return proc.returncode or 0, out, err


async def probe_duration(path: Path) -> float:
    code, out, _ = await _run(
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
    """Extract the first audio track of ``src`` into a mono 24 kHz 16-bit WAV at ``dst``
    (24 kHz is what the cloning model works with).

    Only the first ``max_seconds`` are kept. Returns the duration of the sample in seconds.
    """
    code, _, err = await _run(
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src),
        "-map", "0:a:0",          # first audio track; fails clearly if there is none
        "-vn", "-sn", "-dn",
        "-t", str(max_seconds),
        "-ac", "1",
        "-af", "highpass=f=60,loudnorm=I=-16:TP=-1.5:LRA=11",
        "-ar", "24000",
        "-c:a", "pcm_s16le",
        str(dst),
    )
    if code != 0:
        stderr = err.decode(errors="replace")
        log.warning("ffmpeg failed for %s: %s", src.name, stderr.strip()[-500:])
        if "matches no streams" in stderr or "does not contain any stream" in stderr:
            raise AudioError("В этом файле нет звуковой дорожки — голос взять неоткуда.")
        raise AudioError("Не получилось извлечь звук из файла. Попробуйте другой файл или формат.")
    if not dst.exists() or dst.stat().st_size <= 44:
        raise AudioError("После обработки звук оказался пустым. Попробуйте другой файл.")
    return await probe_duration(dst)


async def encode_chunks(
    chunks: list[Path], out: Path, voice_message: bool, speed: float = 1.0, mp3_bitrate: str = "128k"
) -> None:
    """Join WAV chunks and encode them as mp3 (audio) or OGG/Opus (Telegram voice message).

    ``speed`` changes the tempo without changing the pitch (1.0 = as generated)."""
    if not chunks:
        raise AudioError("Не получилось озвучить текст.")
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{c.resolve()}'\n" for c in chunks), encoding="utf-8")
    codec = (
        ["-c:a", "libopus", "-b:a", "64k", "-ar", "48000", "-f", "ogg"]
        if voice_message
        else ["-c:a", "libmp3lame", "-b:a", mp3_bitrate, "-f", "mp3"]
    )
    code, _, err = await _run(
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "concat", "-safe", "0", "-i", str(listing),
        *(["-af", f"atempo={speed:.3f}"] if abs(speed - 1.0) > 0.01 else []),
        "-ac", "1", *codec, str(out),
    )
    if code != 0 or not out.exists():
        log.error("encoding failed: %s", err.decode(errors="replace")[-500:])
        raise AudioError("Не удалось собрать аудиофайл.")
