"""The kernel keeps every file that was read in memory as a cache, and the container is billed
for that memory: on Railway ~3.3 GB of model files stayed in the bill for 8-14 hours after
each voiceover. ``filecache.drop`` must really free it, and must be safe to call any time."""

from __future__ import annotations

import ctypes
import mmap
import os
import shutil
import sys
import types
from pathlib import Path

import pytest

from bot import filecache, tts_worker
from bot.stress import Accentuator

pytestmark = pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="Linux only")

PAGE = mmap.PAGESIZE


def resident_fraction(path: Path) -> float:
    """Share of the file's pages that are in the kernel's cache right now (mincore)."""
    size = path.stat().st_size
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    fd = os.open(path, os.O_RDONLY)
    try:
        address = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)   # maps, reads nothing
        assert address not in (None, ctypes.c_void_p(-1).value), ctypes.get_errno()
        pages = (size + PAGE - 1) // PAGE
        vector = ctypes.create_string_buffer(pages)
        try:
            assert libc.mincore(address, size, vector) == 0, ctypes.get_errno()
        finally:
            libc.munmap(address, size)
    finally:
        os.close(fd)
    return sum(byte & 1 for byte in vector.raw[:pages]) / pages


def write_file(path: Path, megabytes: int = 8) -> Path:
    """A file whose pages are in the cache and clean (written to disk), as after reading a model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(os.urandom(megabytes * 2**20))
        fh.flush()
        os.fsync(fh.fileno())
    path.read_bytes()
    return path


def test_a_file_that_was_read_leaves_the_cache(tmp_path: Path) -> None:
    model = write_file(tmp_path / "model.bin")
    assert resident_fraction(model) > 0.9
    assert filecache.drop([model]) == model.stat().st_size
    assert resident_fraction(model) < 0.05


def test_every_file_in_a_folder_is_dropped_and_a_pipe_does_not_block(tmp_path: Path) -> None:
    files = [write_file(tmp_path / "models" / "tts" / "weights.bin"), write_file(tmp_path / "models" / "vocab.txt", 1)]
    os.mkfifo(tmp_path / "models" / "pipe")                    # opening it for reading must not wait
    assert filecache.drop([tmp_path / "models"]) == 9 * 2**20
    assert all(resident_fraction(f) < 0.05 for f in files)


def test_pages_a_process_still_uses_stay(tmp_path: Path) -> None:
    model = write_file(tmp_path / "model.bin")
    with open(model, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
        sum(mapped[i] for i in range(0, len(mapped), PAGE))   # in use: every page mapped
        filecache.drop([model])
        assert resident_fraction(model) > 0.9                 # the kernel keeps what is in use
    filecache.drop([model])
    assert resident_fraction(model) < 0.05


def test_missing_paths_are_skipped(tmp_path: Path) -> None:
    assert filecache.drop([tmp_path / "nothing here", tmp_path / "nor.bin"]) == 0


def test_files_in_use_are_the_code_and_the_mapped_files_of_this_process(tmp_path: Path) -> None:
    import aiogram
    import numpy

    model = write_file(tmp_path / "mapped.bin", 1)
    with open(model, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ):
        used = filecache.files_in_use()
    assert str(model) in used                                       # a mapped file
    assert numpy.__file__ in used and aiogram.__file__ in used      # imported code
    assert any(".so" in Path(f).name for f in used)                 # the libraries it runs on
    assert all(os.path.isabs(f) for f in used)


def test_ffmpeg_comes_with_its_libraries() -> None:
    files = filecache.ffmpeg_files()
    if not shutil.which("ffmpeg"):
        pytest.skip("no ffmpeg here")
    assert files[0] == shutil.which("ffmpeg")
    assert any("libavcodec" in Path(f).name for f in files), files
    assert all(Path(f).is_file() for f in files)


def test_whisper_files_leave_the_cache_once_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weights = write_file(tmp_path / "whisper" / "model.bin")

    class WhisperModel:
        def __init__(self, folder: str, **_: object) -> None:
            (Path(folder) / "model.bin").read_bytes()          # what loading a model does

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=WhisperModel))
    monkeypatch.setattr(tts_worker, "_whisper", None)
    monkeypatch.setattr(tts_worker, "_whisper_dir", str(tmp_path / "whisper"))
    assert isinstance(tts_worker._get_whisper(), WhisperModel)
    assert resident_fraction(weights) < 0.05


def test_stress_model_files_leave_the_cache_once_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weights = write_file(tmp_path / "ruaccent" / "nn" / "model.onnx")

    class RUAccent:
        def load(self, workdir: str, **_: object) -> None:
            for file in Path(workdir).rglob("*.onnx"):
                file.read_bytes()

    monkeypatch.setitem(sys.modules, "ruaccent", types.SimpleNamespace(RUAccent=RUAccent))
    assert isinstance(Accentuator(tmp_path / "ruaccent")._load(), RUAccent)
    assert resident_fraction(weights) < 0.05


def test_container_memory_is_a_number_or_unknown() -> None:
    assert filecache.container_memory_mb() >= -1
