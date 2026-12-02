"""Ready-made voices that ship with the bot.

Each voice is one clean recording of a volunteer from Mozilla Common Voice (Russian, CC0:
released into the public domain by the speakers), its exact text, and the usual pitch of the
voice as the model renders it. ``<id>.wav`` is the reference clip (24 kHz mono), ``<id>.mp3``
a short sample to listen to before choosing. The names are made up.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DIR = Path(__file__).parent


@dataclass(frozen=True)
class Preset:
    id: str
    name: str            # shown to the user
    about: str           # one line: what the voice is like
    text: str            # what is said in the reference clip
    pitch_samples: tuple[float, ...] = ()
    speed: float = 1.0   # below 1: speak a little slower than the recording (the volunteers read briskly)

    @property
    def wav(self) -> Path:
        return DIR / f"{self.id}.wav"

    @property
    def preview(self) -> Path:
        return DIR / f"{self.id}.mp3"


@lru_cache(maxsize=1)
def catalog() -> tuple[Preset, ...]:
    """The voices, in the order they are offered. Only those whose files are in place."""
    try:
        raw = json.loads((DIR / "voices.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    voices = [
        Preset(v["id"], v["name"], v.get("about", ""), v["text"], tuple(v.get("pitch_samples") or ()),
               float(v.get("speed", 1.0)))
        for v in raw
    ]
    return tuple(v for v in voices if v.wav.is_file())


def get(preset_id: str) -> Preset | None:
    return next((v for v in catalog() if v.id == preset_id), None)


def by_wav(path: str | Path) -> Preset | None:
    """The preset a reference file belongs to (the worker gets voices as file paths)."""
    path = Path(path)
    if path.parent.resolve() != DIR.resolve():
        return None
    return get(path.stem)
