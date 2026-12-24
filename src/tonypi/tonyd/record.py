"""How often each everyday move has gone well on this body, and how often it has thrown him over.

The simulator says which moves ought to hold up, and only his body can say which do. So every one he plays is counted, in
exactly the version he has: a move that was made anew begins at nothing again. A move that was stopped, or that made room
for another one, says nothing about itself and is not counted. (The moves he made up himself are counted by the lab.)
"""

from __future__ import annotations

import time
from pathlib import Path

from tonypi.core.files import keep, kept


class Record:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._rows: dict[str, dict] = kept(path) or {}

    def count(self, name: str, digest: str, fell: bool) -> None:
        row = self._rows.get(name) or {}
        if row.get("digest") != digest:
            row = {"digest": digest, "done": 0, "fell": 0}
        which = "fell" if fell else "done"
        self._rows = self._rows | {name: row | {which: row[which] + 1, "last": round(time.time())}}
        keep(self.path, self._rows)

    def of(self, name: str, digest: str | None) -> dict | None:
        """{"done", "fell"}, or None: this version he has never done."""
        row = self._rows.get(name)
        return {k: row[k] for k in ("done", "fell")} if row and row["digest"] == digest else None
