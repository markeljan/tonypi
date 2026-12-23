"""The pictures he takes because somebody asked for one. The dashboard shows them on its page "Pictures and clips"
(home/album.py), and his memory knows what is on them. Asked to forget one, he deletes the picture too."""

from __future__ import annotations

import json
import time
from pathlib import Path

from tonypi.core.paths import user_dir
from tonypi.mind.memory import clean, memory


def folder() -> Path:
    return user_dir() / "pictures"


def keep(jpeg: bytes, eye: str, seen: str) -> Path:
    """The picture, and next to it when it was taken, with which eye, and what he saw on it."""
    t, seen = time.time(), clean(seen, 1000)
    folder().mkdir(parents=True, exist_ok=True)
    path = folder() / time.strftime("%Y%m%d-%H%M%S.jpg", time.localtime(t))
    path.write_bytes(jpeg)
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps({"t": round(t), "eye": eye, "seen": seen}, ensure_ascii=False))
    part.replace(path.with_suffix(".json"))  # the last step: who finds this finds the picture too
    memory().event("picture", f"took a picture with the {eye} camera: {seen}", weight=2, t=t)
    return path


def forget(texts: list[str]) -> int:
    """Delete the pictures of which `texts` (memories just deleted) tell. Returns how many."""
    n = 0
    for about in folder().glob("*.json"):
        seen = json.loads(about.read_text())["seen"]
        if seen and any(seen in t for t in texts):
            for f in folder().glob(f"{about.stem}.*"):
                f.unlink()
            n += 1
    return n
