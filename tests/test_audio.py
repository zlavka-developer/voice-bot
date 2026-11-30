from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from bot.audio import AudioError, encode_chunks, extract_voice_sample, probe_duration


async def test_extracts_audio_track_from_video(video_with_audio: Path, tmp_path: Path) -> None:
    out = tmp_path / "sample.wav"
    duration = await extract_voice_sample(video_with_audio, out, max_seconds=60)
    assert 7.5 < duration < 8.5
    assert out.read_bytes()[:4] == b"RIFF"


async def test_trims_long_input(video_with_audio: Path, tmp_path: Path) -> None:
    out = tmp_path / "sample.wav"
    duration = await extract_voice_sample(video_with_audio, out, max_seconds=3)
    assert 2.5 < duration < 3.5


async def test_video_without_sound_gives_clear_error(video_without_audio: Path, tmp_path: Path) -> None:
    with pytest.raises(AudioError, match="нет звуковой дорожки"):
        await extract_voice_sample(video_without_audio, tmp_path / "s.wav", max_seconds=60)


async def test_garbage_file_gives_error(tmp_path: Path) -> None:
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"definitely not a video" * 100)
    with pytest.raises(AudioError):
        await extract_voice_sample(junk, tmp_path / "s.wav", max_seconds=60)


@pytest.mark.parametrize(("voice_message", "magic"), [(False, (b"ID3", b"\xff\xfb", b"\xff\xf3")), (True, (b"OggS",))])
async def test_encode_chunks(tts_wav: Path, tmp_path: Path, voice_message: bool, magic: tuple[bytes, ...]) -> None:
    chunks = []
    for i in range(3):
        chunk = tmp_path / f"chunk {i}.wav"  # spaces in paths must be handled
        shutil.copy(tts_wav, chunk)
        chunks.append(chunk)
    out = tmp_path / ("out.ogg" if voice_message else "out.mp3")
    await encode_chunks(chunks, out, voice_message)
    assert out.read_bytes().startswith(magic)
    assert 4.0 < await probe_duration(out) < 5.0
