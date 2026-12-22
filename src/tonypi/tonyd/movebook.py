"""Which moves tonyd plays when asked, and their servo frames. Nothing here invents a joint angle.

A name is looked up in this order:
1. the owner's promoted moves (measured on this robot, `promoted_skills.json`)
2. Tony's own basic moves in Motion Lab format (degrees), `~/.local/share/tonypi/moves/<name>.json` before
   `data/moves/<name>.json`, once they carry `verified` with the digest of exactly this move
3. the curated factory library (`data/motion_catalog.json`), the entries that passed the model check

Everything is checked as strictly as before (hashes, calibration, limits), but only once: results are kept until one of
the files they come from changes, so a command does not wait for 20 files to be read and hashed.
"""

from __future__ import annotations

import functools
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path

from tonypi.motion import catalog
from tonypi.motion.library import DATA_DIR, REPO_DATA_DIR, Frame, Motion
from tonypi.motion.recovery import recovery

log = logging.getLogger(__name__)
SHIPPED = REPO_DATA_DIR / "moves"
MAX_COUNT = 5


def stamp(*paths: Path) -> tuple:
    """Changes when any of these files or folders does."""
    out = []
    for p in paths:
        try:
            st = os.stat(p)
            out.append((st.st_mtime_ns, st.st_size))
        except OSError:
            out.append(None)
    return tuple(out)


@functools.lru_cache(maxsize=256)
def _read(path: Path, _stamp: tuple) -> dict:
    return json.loads(path.read_text())


def read(path: Path) -> dict | None:
    s = stamp(path)
    return None if s == (None,) else _read(path, s)


class MoveBook:
    def __init__(self, studio, joints: Callable[[], dict], shipped: Path = SHIPPED) -> None:
        self.studio, self._joints = studio, joints
        self.own = (studio.user_dir / "moves", shipped)
        self._library = functools.lru_cache(maxsize=256)(self._from_library)

    # ---- the factory library and promoted moves ---------------------------------------------------------------------

    def _files(self) -> tuple:
        user = self.studio.user_dir
        return stamp(catalog.MANIFEST, DATA_DIR, user / "promoted_skills.json", user / "skills.json", user / "motions",
                     user / "calibration.json")

    def _from_library(self, name: str, count: int, _stamp: tuple) -> tuple[Motion, ...] | ValueError:
        try:
            return tuple(catalog.resolve_skill(name, calibration=self.studio.calibration(), count=count,
                                               user_dir=self.studio.user_dir))
        except ValueError as e:
            return e

    def _promoted(self, name: str) -> bool:
        return name in (read(self.studio.user_dir / "promoted_skills.json") or {})

    def expected_eeprom(self) -> dict:
        return read(catalog.MANIFEST)["hardware_calibration_snapshot"]

    # ---- Tony's own basic moves -------------------------------------------------------------------------------------

    def _own(self, name: str) -> dict | None:
        """The file of an own move: a Motion Lab move with "verified": {"digest": ...} and maybe "ends": "lying" beside
        it, or {"sequence": ["walk_start", "*walk_step", "walk_stop"], ...}, "*" = repeated by count."""
        if not name.replace("_", "").isalnum():
            return None
        for folder in self.own:
            if (row := read(folder / f"{name}.json")) is not None:
                return row if "move" in row or "sequence" in row else {"move": row, **{
                    k: row[k] for k in ("verified", "ends", "description") if k in row}}
        return None

    @staticmethod
    def _checked(row: dict) -> bool:
        """It passed the checks, and it is still the move that passed them."""
        from tonypi.lab.moves import move_digest

        ok = row.get("verified")
        return bool(ok) and ("move" not in row or ok.get("digest") == move_digest(row["move"]))

    def _calibration(self):
        """The Motion Lab's joint calibration (counts <-> degrees), read again when it changes."""
        from tonypi.lab.calibration import Calibration

        path = self.studio.user_dir / "lab" / "calibration.json"
        key = stamp(path)
        if getattr(self, "_cal", (None, None))[0] != key:
            self._cal = (key, Calibration.load(path))
        return self._cal[1]

    def degrees(self, raw: dict) -> dict[str, float | None]:
        from tonypi.lab.joints import JOINTS

        cal = self._calibration()
        return {JOINTS[i].name: None if raw.get(i) is None else cal.to_deg(i, raw[i]) for i in JOINTS}

    def _compile(self, row: dict) -> Motion:
        """Servo frames from where the joints are right now."""
        from tonypi.lab.moves import compile_move

        cal, raw = self._calibration(), self._joints()["raw"]
        if any(v is None for v in raw.values()):
            raise ValueError("not every servo answers; cannot start from an unknown pose")
        c = compile_move(row["move"], cal, {i: cal.to_deg(i, v) for i, v in raw.items()})
        if c["errors"]:
            raise ValueError("; ".join(c["errors"][:3]))
        limits, trim = (self.studio.calibration()[k] for k in ("limits", "trim"))
        for f in c["raw_frames"]:
            for i, v in f["pos"].items():
                lo, hi = limits.get(i, (0, 1000))
                if not lo <= v <= hi:
                    raise ValueError(f"servo {i} target {v} is outside its soft limits [{lo}, {hi}]")
        return Motion(row["move"]["name"], [Frame(f["ms"], {i: v - trim.get(i, 0) for i, v in f["pos"].items()})
                                            for f in c["raw_frames"]])

    # ---- what the body asks -----------------------------------------------------------------------------------------

    def resolve(self, name: str, count: int = 1) -> list[Motion]:
        """The segments to play. ValueError says why a move is not available."""
        if type(count) is not int or not 1 <= count <= MAX_COUNT:
            raise ValueError("count must be an integer from 1 to 5")
        if not self._promoted(name) and (row := self._own(name)) and self._checked(row):
            return self._segments(row, count)
        got = self._library(name, count, self._files())
        if isinstance(got, ValueError):
            raise got
        return list(got)

    def _segments(self, row: dict, count: int) -> list[Motion]:
        if "sequence" not in row:
            return [self._compile(row)] * count
        out = []
        for part in row["sequence"]:  # ["walk_start", "*walk_step", "walk_stop"]
            out += self.resolve(part.lstrip("*"), 1) * (count if part.startswith("*") else 1)
        return out

    def ends_lying(self, name: str) -> bool:
        return name == "lie_down" or (self._own(name) or {}).get("ends") == "lying"

    def recovery(self, state) -> list[str] | None:
        """The get-up for how he lies (motion/recovery.py), or None when none fits."""
        return recovery(state)

    def list(self) -> list[dict]:
        """Every move with whether he can do it, and if not, why."""
        rows = {name: {"description": row.get("description", ""), "source": "factory library"}
                for name, row in read(catalog.MANIFEST)["skills"].items()}
        for name, row in (read(self.studio.user_dir / "promoted_skills.json") or {}).items():
            rows[name] = {"description": row.get("description", ""), "source": "promoted on this robot"}
        for name in {path.stem for folder in self.own for path in folder.glob("*.json")}:
            row = self._own(name)
            if row and (name not in rows or self._checked(row)) and not self._promoted(name):
                rows[name] = {"description": row.get("description") or row.get("move", {}).get("description", ""),
                              "source": "basic moves"}
        out = []
        for name, row in sorted(rows.items()):
            entry = {"name": name, **row}
            try:
                moves = self.resolve(name, 1)
                entry |= {"ok": True, "ms": sum(m.duration_ms for m in moves)}
            except ValueError as e:
                entry |= {"ok": False, "why": str(e)}
            out.append(entry)
        return out
