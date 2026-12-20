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
"""

from __future__ import annotations

import os
import platform
import shutil
import stat
import sysconfig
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
    if path.is_file():
        yield str(path)
        return
    for folder, _, names in os.walk(path):
        for name in names:
            yield os.path.join(folder, name)


def program_files() -> list[Path]:
    """Where the code the bot runs lies: Python with its libraries (torch alone is ~1 GB of
    files), the system libraries and ffmpeg."""
    paths = sysconfig.get_paths()
    candidates = [Path(paths[key]) for key in ("stdlib", "platstdlib", "purelib", "platlib") if paths.get(key)]
    for arch in (sysconfig.get_config_var("MULTIARCH"), f"{platform.machine()}-linux-gnu"):
        if arch:
            candidates += [Path("/usr/lib") / arch, Path("/lib") / arch]
    for tool in ("ffmpeg", "ffprobe"):
        found = shutil.which(tool)
        if found:
            candidates.append(Path(found))
    return outermost(candidates)


def outermost(paths: Iterable[Path]) -> list[Path]:
    """The paths that exist, each once, without those inside another one of them."""
    found: list[Path] = []
    for path in paths:
        try:
            real = path.resolve()
        except OSError:
            continue
        if real.exists() and real not in found:
            found.append(real)
    return [p for p in found if not any(other in p.parents for other in found)]


def container_memory_mb() -> int:
    """Memory the container is charged for right now — processes and file cache together,
    as Railway counts it — or -1 when the system does not say."""
    for path in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            return int(Path(path).read_text().strip()) // 2**20
        except (OSError, ValueError):
            continue
    return -1
