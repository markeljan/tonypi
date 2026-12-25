"""Which moves tonyd plays when asked, and their servo frames. Nothing here invents a joint angle.

A move is a file in Motion Lab format (degrees, lab/moves.py): `~/.local/share/tonypi/moves/<name>.json`, or else
`data/moves/<name>.json`. It is played only while it carries `verified` with the digest of exactly this move, and nothing
else is ever played in its place.

`resolve` gives the segments to play: `Motion` (keyframes), `Steered` (a gait, a pose on one leg, the end of a get-up:
it watches where he leans while it runs) or `Later`, one of these that is made from where the joints are when its turn
comes: after a get-up he is somewhere else than when he was asked.

`ready` is the stand with bent knees in which every checked move begins and ends (data/moves/stand.json). `stand` is how he
stands around: the same, unless somebody has shown him a stance (stance.py). In that a gesture of the arms leaves his legs
alone, and for everything else he gets ready first.

What was read is kept until its file changes, so a command does not wait for the disk.
"""

from __future__ import annotations

import functools
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from tonypi.motion import gait
from tonypi.motion.library import REPO_DATA_DIR, Frame, Motion
from tonypi.motion.recovery import recovery
from tonypi.tonyd.leash import Step
from tonypi.tonyd.motor import IDS
from tonypi.tonyd.stance import Stance

log = logging.getLogger(__name__)
SHIPPED = REPO_DATA_DIR / "moves"
MAX_COUNT = 5
ARMS = (6, 7, 8, 14, 15, 16)
READY = "ready"
SOON_MS, THERE_MS = 100, 40  # that close to the stand, and to his stance, is in it
LEGS_DEG = 10  # and so are legs that are off by less: his weight bends them a few degrees
PACE, GENTLY = 16, 25  # ms per degree into the stand and into his stance; the arms are twice as fast


@dataclass
class Steered:
    """Targets come one at a time, each from what the senses say right now."""

    name: str
    step: Callable[[object, float], dict[int, int] | None]  # (senses, dt) -> servo -> counts; None = done
    plan: dict  # what the `moving` event says about it, so that the twin can do the same
    finish: Callable[[], None] | None = None  # a walk: puts his feet together with one more step, and is done


@dataclass
class Later:
    name: str
    make: Callable[[], Motion | Steered]
    duration_ms: int = 0


def near(a: dict[int, float], b: dict[int, float]) -> bool:
    """The legs are in the same pose, wherever the arms are."""
    return max(abs(a[i] - b[i]) for i in a if i not in ARMS) <= LEGS_DEG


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
def _read_move(path: Path, _stamp: tuple) -> dict:
    from tonypi.lab.moves import read_file

    return read_file(path)


def read_move(path: Path) -> dict:
    return _read_move(path, stamp(path))


class MoveBook:
    def __init__(self, studio, joints: Callable[[], dict], shipped: Path = SHIPPED,
                 kneels: Callable[[], bool] = lambda: False) -> None:
        self.studio, self._joints, self._kneels = studio, joints, kneels
        self.own = (studio.user_dir / "moves", shipped)
        self.stance = Stance(studio.user_dir / "stance.json")

    def _own(self, name: str) -> Path | None:
        """The file of a move (lab/moves.py says what it can hold)."""
        name = "stand" if name == READY else name
        if name.replace("_", "").isalnum():
            for folder in self.own:
                if read_move(path := folder / f"{name}.json"):
                    return path
        return None

    def _row(self, name: str) -> dict:
        path = self._own(name)
        return {} if path is None else read_move(path)

    def version(self, name: str) -> str | None:
        """What tells this move from an older or a newer one of the same name."""
        return (self._row(name).get("verified") or {}).get("digest")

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

        name, now = row["move"]["name"], self._now()
        here = self._from_here(row["move"], now)
        which, legs = self._moved_by(name)
        first = [] if here else self._to_stand(which).frames
        c, frames = self._frames(row["move"], now if here else standing())
        return Motion(name, [Frame(f.ms, {i: p for i, p in f.pos.items() if i in which} | legs)
                             for f in first + frames[:steering(c)[0]]])

    def _moved_by(self, name: str) -> tuple[tuple[int, ...], dict[int, int]]:
        """The joints a move is played with, and what the others hold meanwhile. All of them, but a gesture of the arms
        leaves his legs as they are in his stance, where they hold it, and on his knees, where they carry nothing. So
        does "stand" there, which ends one early."""
        if self._kneels():
            return (ARMS, {}) if name == "stand" or self.is_aside(name) else (IDS, {})
        if self.is_aside(name) and self.in_stance():
            return ARMS, {i: p for i, p in self._counts(self._stance()).items() if i not in ARMS}
        return IDS, {}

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
        its first pose already and the arms get there in time. Out of the low squat of `rest` a punch would throw him over.
        A get-up begins on the floor, and `stand` is the way into the stand. Balancing begins in the stand."""
        from tonypi.lab.moves import compile_move, from_anywhere, full_pose, standing

        if (move.get("limits") or {}).get("objective") == "recover":
            return True
        if not from_anywhere(move) or move.get("balance") or self._kneels():
            return False
        stand, first = standing(), full_pose(move)
        if not (near(now, stand) or near(now, first) or len(move["keyframes"]) == 1 and near(first, stand)):
            return False
        return not compile_move(move | {"keyframes": move["keyframes"][:1]}, self._calibration(), now)["errors"]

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

    def _to_stand(self, which: tuple[int, ...] = IDS) -> Motion:
        """Into the pose walks and moves begin in (these joints of it), at the pace of the checked `stand` move, the
        arms twice as fast. No frames when he is close: his weight bends the joints a few degrees, and the next frame
        makes up for that."""
        from tonypi.lab.moves import standing

        now, goal = ({i: deg for i, deg in pose.items() if i in which} for pose in (self._now(), standing()))
        return Motion("stand", self._way(now, goal, PACE))

    def _way(self, now: dict[int, float], goal: dict[int, float], pace: float, soon_ms: float = SOON_MS) -> list[Frame]:
        from tonypi.lab.moves import eased

        ms = max(abs(goal[i] - now[i]) * (pace / 2 if i in ARMS else pace) for i in goal)
        return [Frame(t, self._counts(pose)) for t, pose in eased(now, goal, round(ms))] if ms > soon_ms else []

    # ---- his stance -------------------------------------------------------------------------------------------------

    def rests(self) -> dict[int, int]:
        """The servo counts he stands in when he has nothing to do."""
        from tonypi.lab.moves import standing

        trim = self.studio.calibration()["trim"]
        return self.stance.raw or {i: p + trim.get(i, 0) for i, p in self._counts(standing()).items()}

    def _stance(self) -> dict[int, float] | None:
        return self.stance.raw and self._angles(self.stance.raw)

    def _angles(self, raw: dict[int, int]) -> dict[int, float]:
        cal = self._calibration()
        return {i: cal.to_deg(i, v) for i, v in raw.items()}

    def in_stance(self) -> bool:
        return self._stands_like(self._stance())

    def in_stand(self) -> bool:
        """Ready for any move, with bent knees."""
        from tonypi.lab.moves import standing

        return self._stands_like(standing())

    def came_to_rest(self) -> bool:
        """In a pose that he takes by himself when he is done: the stand, or a stance of his, an earlier one too."""
        return self.in_stand() or any(self._stands_like(self._angles(raw)) for raw in self.stance.every())

    def _stands_like(self, pose: dict[int, float] | None) -> bool:
        try:
            return pose is not None and near(self._now(), pose)
        except ValueError:  # a servo does not answer
            return False

    def _to_stance(self) -> Motion:
        """Gently into his stance: straight from the stand, and from elsewhere by way of it. His legs were shown to stand
        like that with all of him at rest, so his arms come along."""
        from tonypi.lab.moves import standing

        now, goal = self._now(), self._stance()
        first = [] if near(now, goal) or near(now, standing()) else self._to_stand().frames
        return Motion("stand", first + self._way(standing() if first else now, goal, GENTLY, THERE_MS))

    def _steered(self, name: str, count: int) -> Steered:
        walk = gait.MOVES[name](count)
        return Steered(name, self._follow(walk), {"gait": name, "count": count}, walk.finish)

    def balancing(self, motion: Motion, legs: str, start: dict[int, float] | None = None) -> Steered:
        """The same, and on top of it the ankles of these legs answer the balance sensor (motion/balance.py). It goes on
        from `start` (degrees), or else from where the joints are now."""
        from tonypi.lab.moves import balanced

        cal, trim, frames = self._calibration(), self.studio.calibration()["trim"], []
        pose = start = start or self._now("held")
        for f in motion.frames:
            pose = pose | {i: cal.to_deg(i, p + trim.get(i, 0)) for i, p in f.pos.items()}
            frames.append({"ms": f.ms, "pose": pose})
        return Steered(motion.name, self._follow(balanced(frames, start, legs)),
                       {"frames": [[f.ms, f.pos] for f in motion.frames], "balance": legs})

    def _balanced(self, move: dict) -> Steered:
        """The part of a move in which his ankles balance: all of it, or the end of a get-up. That goes on from the last
        frame before it, as in the simulator."""
        from tonypi.lab.moves import standing, steering

        c, frames = self._frames(move, standing())
        k = steering(c)[0]
        return self.balancing(Motion(move["name"], frames[k:]), move["balance"], c["frames_deg"][k - 1]["pose"] if k else None)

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
        if (path := self._own(name)) is None:
            raise ValueError(f"I don't know a move called {name!r}")
        if not self._checked(path):
            raise ValueError(f"{name} has changed since it was checked, or never was: tonypi-lab check --write {path}")
        if name == "stand" and self.stance.raw:  # on his knees only his arms come down
            row = read_move(path)
            return [Later(name, lambda: self._compile(row) if self._kneels() else self._to_stance(), 1000)]
        return self._segments(path, count)

    def _segments(self, path: Path, count: int) -> list[Motion | Later]:
        row = read_move(path)
        if "gait" in row:
            ms = round(1000 * (step.sways_s + count * step.seconds)) if (step := self.step(path.stem)) else 0
            return [Later("stand", self._to_stand), Later(row["gait"], lambda: self._steered(row["gait"], count), ms)]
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
        """How long a move takes from where he is now, standing up first included."""
        if name == "stand" and self.stance.raw and not self._kneels():
            return self._to_stance().duration_ms
        ms, move = sum(m.duration_ms for m in self.resolve(name)), self._row(name).get("move")
        if move is not None and not self._from_here(move, self._now()):
            ms += self._to_stand(self._moved_by(name)[0]).duration_ms
        return ms

    def ends(self, name: str) -> str:
        """How he is after it: "standing", "lying", "kneeling" or "sitting"."""
        from tonypi.lab.moves import ends

        return ends(self._row(name).get("move") or {})

    def near_the_floor(self, name: str) -> bool:
        """On the way down or up he leans as far as it takes: that is no fall."""
        return bool((self._row(name).get("move") or {}).get("limits", {}).get("objective"))

    def _tags(self, name: str) -> list[str]:
        return (self._row(name).get("move") or {}).get("tags") or []

    def is_way_down(self, name: str) -> bool:
        """It only takes him to the floor, so there is nothing to do when he is there already. Push-ups end on the floor
        too, but he is asked for them for their own sake."""
        return "rest" in self._tags(name)

    def is_aside(self, name: str) -> bool:
        """A gesture that tonyd may play by the way while he talks (`Tonyd.aside`): the ones made for it, and the everyday
        ones of the arms alone. On his knees he does these without getting up."""
        if parts := self._row(name).get("sequence"):  # "wave" is "wave_right"
            return all(self.is_aside(part.lstrip("*")) for part in parts)
        tags = self._tags(name)
        return "talk" in tags or "arms" in tags and "legs" not in tags

    def step(self, name: str) -> Step | None:
        """How far one count of a walk or a turn takes him, and how long, as measured when it was checked."""
        row = self._row(name)
        found = row.get("verified") or {}
        if (t := found.get("travel")) is None:
            return None
        n, whole = t["steps"], found.get("seconds", t["steps"])
        one = whole / n
        if "gait" in row:  # he sways before the first step and after the last, however many there are
            walk = gait.MOVES[row["gait"]](1)
            one = walk.seconds or abs(walk.heading) / walk.spinning.max_turn
        return Step(*(t[k] / n for k in ("forward_m", "left_m", "turn_deg")), one, max(0.0, whole - n * one))

    def recovery(self, state) -> list[str] | None:
        """The get-up for how he lies (motion/recovery.py), or None when none fits."""
        return recovery(state)

    def list(self) -> list[dict]:
        """Every move with whether he can do it, and if not, why."""
        out = []
        for name in sorted({path.stem for folder in self.own for path in folder.glob("*.json") if read_move(path)}):
            row = self._row(name)
            entry = {"name": name, "description": row.get("description") or row.get("move", {}).get("description", ""),
                     "source": "basic moves", "digest": self.version(name),
                     **({"aside": True} if "talk" in self._tags(name) else {})}  # no move to ask for
            try:
                entry |= {"ok": True, "ms": sum(m.duration_ms for m in self.resolve(name))}
            except ValueError as e:
                entry |= {"ok": False, "why": str(e)}
            out.append(entry)
        return out
