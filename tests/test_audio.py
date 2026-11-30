from __future__ import annotations

from pathlib import Path

import pytest

from bot.audio import AudioError, extract_voice_sample, mp3_to_ogg_opus, probe_duration


async def test_extracts_audio_track_from_video(video_with_audio: Path, tmp_path: Path) -> None:
    out = tmp_path / "sample.mp3"
    duration = await extract_voice_sample(video_with_audio, out, max_seconds=180)
    assert 7.5 < duration < 8.5
    assert out.read_bytes()[:3] in (b"ID3", b"\xff\xfb", b"\xff\xf3")


async def test_trims_long_input(video_with_audio: Path, tmp_path: Path) -> None:
    out = tmp_path / "sample.mp3"
    duration = await extract_voice_sample(video_with_audio, out, max_seconds=3)
    assert 2.5 < duration < 3.5


async def test_video_without_sound_gives_clear_error(video_without_audio: Path, tmp_path: Path) -> None:
    with pytest.raises(AudioError, match="нет звуковой дорожки"):
        await extract_voice_sample(video_without_audio, tmp_path / "s.mp3", max_seconds=60)


async def test_garbage_file_gives_error(tmp_path: Path) -> None:
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"definitely not a video" * 100)
    with pytest.raises(AudioError):
        await extract_voice_sample(junk, tmp_path / "s.mp3", max_seconds=60)


async def test_mp3_to_ogg_opus(tts_mp3: bytes, tmp_path: Path) -> None:
    ogg = await mp3_to_ogg_opus(tts_mp3)
    assert ogg[:4] == b"OggS"
    path = tmp_path / "v.ogg"
    path.write_bytes(ogg)
    assert 1.0 < await probe_duration(path) < 2.0
