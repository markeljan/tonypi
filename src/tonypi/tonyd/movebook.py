"""Which moves tonyd plays when asked, and their servo frames. Nothing here invents a joint angle.

A name is looked up in this order:
1. the owner's promoted moves (measured on this robot, `promoted_skills.json`)
2. Tony's own basic moves in Motion Lab format (degrees), `~/.local/share/tonypi/moves/<name>.json` before
   `data/moves/<name>.json`, once they carry `verified` with the digest of exactly this move
3. the curated factory library (`data/motion_catalog.json`), the entries that passed the model check

`resolve` gives the segments to play: `Motion` (keyframes), `Steered` (a gait, a pose on one leg, the end of a get-up:
it watches where he leans while it runs) or `Later`, one of these that is made from where the joints are when its turn
comes: after a get-up he is somewhere else than when he was asked.

Everything is checked as strictly as before (hashes, calibration, limits), but only once: results are kept until one of
the files they come from changes, so a command does not wait for 20 files to be read and hashed.
"""

from __future__ import annotations

import functools
import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from tonypi.motion import catalog
from tonypi.motion.library import DATA_DIR, REPO_DATA_DIR, Frame, Motion
from tonypi.motion.recovery import recovery
from tonypi.tonyd.leash import Step

log = logging.getLogger(__name__)
SHIPPED = REPO_DATA_DIR / "moves"
MAX_COUNT = 5
ARMS = (6, 7, 8, 14, 15, 16)
SOON_MS = 100  # that close to a pose is in it
LEGS_DEG = 10  # and so are legs that are off by less: his weight bends them a few degrees


@dataclass
class Steered:
    """Targets come one at a time, each from what the senses say right now."""

    name: str
    step: Callable[[object, float], dict[int, int] | None]  # (senses, dt) -> servo -> counts; None = done
    plan: dict  # what the `moving` event says about it, so that the twin can do the same


@dataclass
class Later:
    name: str
    make: Callable[[], Motion | Steered]
    duration_ms: int = 0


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


@functools.lru_cache(maxsize=256)
def _read_move(path: Path, _stamp: tuple) -> dict:
    from tonypi.lab.moves import read_file

    return read_file(path)


def read_move(path: Path) -> dict:
    return _read_move(path, stamp(path))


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

    def _own(self, name: str) -> Path | None:
        """The file of an own move (lab/moves.py says what it can hold)."""
        if name.replace("_", "").isalnum():
            for folder in self.own:
                if (path := folder / f"{name}.json").exists():
                    return path
        return None

    def _row(self, name: str) -> dict:
        path = self._own(name)
        return {} if path is None else read_move(path)

    def _checked(self, path: Path) -> bool:
        """It passed the checks (tonypi-lab check), and it is still exactly the move that passed them."""
        from tonypi.lab.moves import file_digest

        try:
            return read_move(path)["verified"]["digest"] == file_digest(path, read_move)
        except (KeyError, TypeError, ValueError, OSError, ImportError) as e:
            log.debug("%s is not verified: %r", path.stem, e)
            return False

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
        """Servo frames, of a get-up those before his feet carry him. A move begins where it was checked: standing. So
        he takes that pose first, if he is not in it."""
        from tonypi.lab.moves import standing, steering

        now = self._now()
        here = self._from_here(row["move"], now)
        first = [] if here else self._to_stand().frames
        c, frames = self._frames(row["move"], now if here else standing())
        return Motion(row["move"]["name"], first + frames[:steering(c)[0]])

    def _frames(self, move: dict, start: dict[int, float]) -> tuple[dict, list[Frame]]:
        """The compiled move from that pose, and its servo frames. ValueError when he cannot play it like that."""
        from tonypi.lab.moves import compile_move

        c = compile_move(move, self._calibration(), start)
        if c["errors"]:
            raise ValueError("; ".join(c["errors"][:3]))
        limits, trim = (self.studio.calibration()[k] for k in ("limits", "trim"))
        for f in c["raw_frames"]:
            for i, v in f["pos"].items():
                lo, hi = limits.get(i, (0, 1000))
                if not lo <= v <= hi:
                    raise ValueError(f"servo {i} target {v} is outside its soft limits [{lo}, {hi}]")
        return c, [Frame(f["ms"], {i: v - trim.get(i, 0) for i, v in f["pos"].items()}) for f in c["raw_frames"]]

    def _now(self, which: str = "raw") -> dict[int, float]:
        """The joints in degrees: as measured, or "held" (Body.joints)."""
        cal, raw = self._calibration(), self._joints()[which]
        if any(v is None for v in raw.values()):
            raise ValueError("not every servo answers; cannot start from an unknown pose")
        return {i: cal.to_deg(i, v) for i, v in raw.items()}

    def _from_here(self, move: dict, now: dict[int, float]) -> bool:
        """Whether a move may begin where the joints are: one that names them all, when the legs are in the stand or in
        its first pose already. Out of the low squat of `rest` a punch would throw him over. A get-up begins on the floor,
        and `stand` is the way into the stand. Balancing begins in the stand."""
        from tonypi.lab.moves import from_anywhere, opening, standing

        if (move.get("limits") or {}).get("objective") == "recover":
            return True
        if not from_anywhere(move) or move.get("balance"):
            return False
        stand, first = standing(), opening(move)
        near = lambda a, b: max(abs(a[i] - b[i]) for i in now if i not in ARMS) <= LEGS_DEG  # noqa: E731
        return near(now, stand) or near(now, first) or len(move["keyframes"]) == 1 and near(first, stand)

    def _counts(self, pose: dict) -> dict[int, int]:
        """Joint angles (by name or servo) as servo counts, within the limits."""
        from tonypi.lab.joints import resolve

        cal, (limits, trim) = self._calibration(), (self.studio.calibration()[k] for k in ("limits", "trim"))
        out = {}
        for joint, deg in pose.items():
            i = resolve(joint).sid if isinstance(joint, str) else joint
            lo, hi = limits.get(i, (0, 1000))
            out[i] = min(max(cal.to_pulse(i, deg), lo), hi) - trim.get(i, 0)
        return out

    def _to_stand(self) -> Motion:
        """Into the pose walks and moves begin in, at the pace of the checked `stand` move, the arms twice as fast. No
        frames when he is close: his weight bends the joints a few degrees, and the next frame makes up for that."""
        from tonypi.lab.moves import eased, standing

        now, goal = self._now(), standing()
        ms = max(abs(goal[i] - now[i]) * (8 if i in ARMS else 16) for i in goal)
        return Motion("stand", [Frame(t, self._counts(pose)) for t, pose in eased(now, goal, round(ms))] if ms > SOON_MS else [])

    def _steered(self, name: str, count: int) -> Steered:
        from tonypi.motion import gait

        return Steered(name, self._follow(gait.MOVES[name](count)), {"gait": name, "count": count})

    def balancing(self, motion: Motion, legs: str) -> Steered:
        """The same, and on top of it the ankles of these legs answer the balance sensor (motion/balance.py)."""
        from tonypi.lab.moves import balanced

        cal, trim, frames = self._calibration(), self.studio.calibration()["trim"], []
        pose = start = self._now("held")
        for f in motion.frames:
            pose = pose | {i: cal.to_deg(i, p + trim.get(i, 0)) for i, p in f.pos.items()}
            frames.append({"ms": f.ms, "pose": pose})
        return Steered(motion.name, self._follow(balanced(frames, start, legs)),
                       {"frames": [[f.ms, f.pos] for f in motion.frames], "balance": legs})

    def _balanced(self, move: dict) -> Steered:
        """The part of a move in which his ankles balance: all of it, or the end of a get-up."""
        from tonypi.lab.moves import standing, steering

        c, frames = self._frames(move, standing())
        return self.balancing(Motion(move["name"], frames[steering(c)[0]:]), move["balance"])

    def _follow(self, walk) -> Callable[[object, float], dict[int, int] | None]:
        started = False

        def step(senses, dt: float) -> dict[int, int] | None:
            nonlocal started
            if not started:
                walk.start(senses)
                started = True
            return None if walk.done else self._counts(walk.step(senses, dt))

        return step

    # ---- what the body asks -----------------------------------------------------------------------------------------

    def resolve(self, name: str, count: int = 1) -> list[Motion | Later]:
        """The segments to play. ValueError says why a move is not available."""
        if type(count) is not int or not 1 <= count <= MAX_COUNT:
            raise ValueError("count must be an integer from 1 to 5")
        if not self._promoted(name) and (path := self._own(name)) and self._checked(path):
            return self._segments(path, count)
        got = self._library(name, count, self._files())
        if isinstance(got, ValueError):
            raise got
        return list(got)

    def _segments(self, path: Path, count: int) -> list[Motion | Later]:
        row = read_move(path)
        if "gait" in row:
            return [Later("stand", self._to_stand), Later(row["gait"], lambda: self._steered(row["gait"], count))]
        if "sequence" not in row:
            m = row["move"]
            ms = sum(k["ms"] + k.get("hold_ms", 0) for k in m["keyframes"]) + m.get("return_ms", 900) * bool(m.get("return_to_start"))
            if m.get("balance"):  # a get-up begins with its frames on the floor, everything else standing
                first = (m["name"], lambda: self._compile(row)) if m.get("balance_from") else ("stand", self._to_stand)
                return [Later(*first), Later(m["name"], lambda: self._balanced(m), ms)] * count
            return [Later(m["name"], lambda: self._compile(row), ms)] * count
        out = []
        for part in row["sequence"]:  # the digest of the sequence covers its parts
            out += self._segments(path.with_name(part.lstrip("*") + ".json"), 1) * (count if part.startswith("*") else 1)
        return out

    def takes_ms(self, name: str) -> int:
        """How long one of his own moves takes from where he is now, standing up first included."""
        ms, move = sum(m.duration_ms for m in self.resolve(name)), self._row(name).get("move")
        return ms if move is None or self._from_here(move, self._now()) else ms + self._to_stand().duration_ms

    def ends_lying(self, name: str) -> bool:
        from tonypi.lab.moves import lies_down

        return name == "lie_down" or lies_down(self._row(name).get("move") or {})

    def _tags(self, name: str) -> list[str]:
        return (self._row(name).get("move") or {}).get("tags") or []

    def is_aside(self, name: str) -> bool:
        """A gesture that tonyd may play by the way while he talks (`Tonyd.aside`): the ones made for it, and the everyday
        ones of the arms alone."""
        tags = self._tags(name)
        return "talk" in tags or "arms" in tags and "legs" not in tags

    def step(self, name: str) -> Step | None:
        """How far one count of a walk or a turn takes him, as measured when it was checked."""
        found = self._row(name).get("verified") or {}
        if (t := found.get("travel")) is None:
            return None
        return Step(*(t[k] / t["steps"] for k in ("forward_m", "left_m", "turn_deg")), found.get("seconds", t["steps"]) / t["steps"])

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
            row, path = self._row(name), self._own(name)
            if path and (name not in rows or self._checked(path)) and not self._promoted(name):
                rows[name] = {"description": row.get("description") or row.get("move", {}).get("description", ""),
                              "source": "basic moves", "digest": (row.get("verified") or {}).get("digest"),
                              **({"aside": True} if "talk" in self._tags(name) else {})}  # no move to ask for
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
