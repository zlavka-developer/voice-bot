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
def tts_wav(media_dir: Path) -> Path:
    """A 1.5 s mono 24 kHz WAV, like one chunk produced by the TTS engine."""
    out = media_dir / "chunk.wav"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=24000", "-t", "1.5", "-c:a", "pcm_s16le", str(out))
    return out


@pytest.fixture
def voice_catalog(tmp_path: Path, tts_wav: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Two made-up ready-made voices in a temporary folder (instead of the ones shipped with the bot)."""
    import json
    import shutil

    from bot import presets

    folder = tmp_path / "presets"
    folder.mkdir()
    voices = [
        {"id": "maxim", "name": "Максим", "about": "низкий и спокойный", "text": "Первый образец.", "pitch_samples": [100.0, 102.0, 98.0]},
        {"id": "artem", "name": "Артём", "about": "мягкий и тёплый", "text": "Второй образец."},
        {"id": "ghost", "name": "Призрак", "about": "без файла", "text": "Нет записи."},
    ]
    (folder / "voices.json").write_text(json.dumps(voices, ensure_ascii=False), encoding="utf-8")
    for voice in voices[:2]:
        shutil.copy(tts_wav, folder / f"{voice['id']}.wav")
        (folder / f"{voice['id']}.mp3").write_bytes(b"ID3 fake sample of " + voice["id"].encode())
    monkeypatch.setattr(presets, "DIR", folder)
    presets.catalog.cache_clear()
    yield folder
    presets.catalog.cache_clear()
