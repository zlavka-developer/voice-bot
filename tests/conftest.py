from __future__ import annotations

import subprocess
from pathlib import Path

import pytest


def _ffmpeg(*args: str) -> None:
    subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args],
        check=True,
    )


@pytest.fixture(scope="session")
def media_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("media")


@pytest.fixture(scope="session")
def video_with_audio(media_dir: Path) -> Path:
    """8-second mp4 with a video track and a tone as the audio track."""
    out = media_dir / "talk.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10",
        "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=44100",
        "-t", "8", "-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(out),
    )
    return out


@pytest.fixture(scope="session")
def video_without_audio(media_dir: Path) -> Path:
    out = media_dir / "silent.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=160x120:rate=10", "-t", "3", "-c:v", "mpeg4", str(out))
    return out


@pytest.fixture(scope="session")
def short_voice(media_dir: Path) -> Path:
    """2-second OGG/Opus, like a Telegram voice message."""
    out = media_dir / "short.ogg"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=300:sample_rate=48000", "-t", "2", "-c:a", "libopus", str(out))
    return out


@pytest.fixture(scope="session")
def tts_mp3(media_dir: Path) -> bytes:
    """A real mp3 that the fake ElevenLabs server returns as synthesized speech."""
    out = media_dir / "tts.mp3"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100", "-t", "1.5", "-c:a", "libmp3lame", str(out))
    return out.read_bytes()
