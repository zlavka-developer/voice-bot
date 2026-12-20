"""Give back the memory the system keeps as a copy of the files the bot has read.

Whatever a process reads from disk — the models (~3.5 GB), the libraries, ffmpeg — the kernel
keeps in memory as a cache, in case it is read again. That memory is charged to the bot's
container, and Railway bills it like any memory in use; the kernel gives it up only when
something else needs the room. On Railway that took 8–14 hours after every voiceover: the
worker with the models was stopped after 10 idle minutes, and ~3.3 GB of cached model files
and libraries stayed in the bill.

``drop`` tells the kernel the files are no longer needed, and their cache is freed at once.
The kernel leaves alone the pages a running process still has mapped, so this is safe to call
at any time: it only means the next reader takes the file from disk again.

Only files that were really read are worth telling about: opening any file costs the kernel
~2 KB of its own memory, charged to the container as well (measured: 28 MB for a walk through
14,600 library files). So a process lists the files it has used (``files_in_use``) instead of
whole folders being walked; only the model folder, a few dozen files, is walked.
"""

from __future__ import annotations

import functools
import os
import shutil
import stat
import subprocess
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path


def drop(paths: Iterable[str | os.PathLike[str]]) -> int:
    """Drop these files (a folder: every file in it) from the kernel's cache.

    Returns the size of the files the kernel was told about, in bytes (0 where the system
    has no such call, e.g. macOS)."""
    advise = getattr(os, "posix_fadvise", None)
    if advise is None:
        return 0
    total = 0
    for path in paths:
        for file in _files(Path(path)):
            try:
                fd = os.open(file, os.O_RDONLY | os.O_NONBLOCK)    # never waits, even on a pipe
            except OSError:
                continue
            try:
                info = os.fstat(fd)
                if stat.S_ISREG(info.st_mode):
                    advise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    total += info.st_size
            except OSError:
                pass
            finally:
                os.close(fd)
    return total


def _files(path: Path) -> Iterator[str]:
    if not path.is_dir():
        yield str(path)
        return
    for folder, _, names in os.walk(path):
        for name in names:
            yield os.path.join(folder, name)


def files_in_use() -> list[str]:
    """The files this process has read to run: those it maps (libraries, mapped models) and the
    code of every module it has imported."""
    files: set[str] = set()
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                fields = line.split(maxsplit=5)      # address perms offset device inode path
                if len(fields) == 6 and fields[5].startswith("/"):
                    files.add(fields[5].rstrip("\n").removesuffix(" (deleted)"))
    except OSError:
        pass
    for module in list(sys.modules.values()):
        for name in ("__file__", "__cached__"):
            try:
                path = getattr(module, name, None)
            except Exception:  # noqa: BLE001 — a lazy module may fail on any attribute
                continue
            if isinstance(path, str) and os.path.isabs(path):
                files.add(path)
    return sorted(files)


@functools.lru_cache(maxsize=1)
def ffmpeg_files() -> tuple[str, ...]:
    """ffmpeg and ffprobe with the libraries they load: one run leaves ~70 MB of them cached."""
    files: list[str] = []
    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        if not path:
            continue
        files.append(path)
        try:
            listing = subprocess.run(["ldd", path], capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        # "\tlibavcodec.so.61 => /lib/x86_64-linux-gnu/libavcodec.so.61 (0x7f...)"
        files += [word for line in listing.splitlines() for word in line.split() if word.startswith("/")]
    return tuple(dict.fromkeys(files))


def container_memory_mb() -> int:
    """Memory the container is charged for right now — processes and file cache together,
    as Railway counts it — or -1 when the system does not say."""
    for path in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            return int(Path(path).read_text().strip()) // 2**20
        except (OSError, ValueError):
            continue
    return -1
