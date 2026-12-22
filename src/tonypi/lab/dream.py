"""Daydreaming: while Tony has nothing to do he tries movements in his head and keeps the good ones.

A round takes moves he knows, changes them a little (the torso a bit lower, a hand further, another rhythm, the arms of
one with the legs of another), plays all of them in MuJoCo at once and looks at what they do. EFFECTS says what counts:
how far he turned, how low he crouched, how high a hand or a foot came, in small steps. For every step he remembers the
cleanest move that gets there, and builds the next ones on it (MAP-Elites: many small discoveries feed each other).

What he finds has to hold up in worlds he may really be in (worlds.Belief), and before it is saved in the lab's library
in 64 of them. It is saved under a name that says what it does, `crouch_4cm`, `turn_left_20deg`, and runs on the body
only through the lab's gate, like every self-made move. Better ones replace it until it has worked on the real body.

`Dreamer` does this in a thread with the lowest priority, when tonyd says that he is idle, less often the longer nothing
new turns up. `ask` makes him think about one thing right away.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import gate
from .joints import JOINTS, resolve
from .moves import MoveError, compile_move, validate
from .physics import SIDS, Trace
from .reach import ARM, LEG, ROW, Reach, mirrored

log = logging.getLogger(__name__)
GRID_MS = 60  # all timings are multiples of this: moves that change frames together simulate fastest
KIDS, KEYFRAMES = 48, 6  # moves tried per round, keyframes a move may grow to
TRY_WORLDS, FINAL_WORLDS, HOLDS_UP = 10, 64, 0.9
MOVES_DEG = 1.5  # joints that never move further than this are left out of a saved move


@dataclass(frozen=True)
class Effect:
    name: str
    step: float
    unit: str
    says: str
    travels: bool = False  # his feet may move for it


EFFECTS = {e.name: e for e in (
    Effect("turn_left", 10, "deg", "turn {} degrees to the left", True),
    Effect("turn_right", 10, "deg", "turn {} degrees to the right", True),
    Effect("go_forward", 2, "cm", "move {} cm forward", True),
    Effect("go_backward", 2, "cm", "move {} cm backward", True),
    Effect("go_left", 2, "cm", "move {} cm to the left", True),
    Effect("go_right", 2, "cm", "move {} cm to the right", True),
    Effect("crouch", 1, "cm", "crouch {} cm down and come back up"),
    Effect("lean_forward", 5, "deg", "lean {} degrees forward and straighten up"),
    Effect("lean_back", 5, "deg", "lean {} degrees back and straighten up"),
    Effect("lean_left", 5, "deg", "lean {} degrees to the left and straighten up"),
    Effect("lean_right", 5, "deg", "lean {} degrees to the right and straighten up"),
    Effect("left_foot_up", 1, "cm", "stand on the right foot and lift the left one {} cm"),
    Effect("right_foot_up", 1, "cm", "stand on the left foot and lift the right one {} cm"),
    Effect("left_hand_up", 4, "cm", "raise the left hand {} cm"),
    Effect("right_hand_up", 4, "cm", "raise the right hand {} cm"),
    Effect("both_hands_up", 4, "cm", "raise both hands {} cm"),
    Effect("left_hand_forward", 4, "cm", "reach {} cm forward with the left hand"),
    Effect("right_hand_forward", 4, "cm", "reach {} cm forward with the right hand"),
    Effect("both_hands_forward", 4, "cm", "reach {} cm forward with both hands"),
    Effect("left_hand_out", 4, "cm", "reach {} cm out to the left with the left hand"),
    Effect("right_hand_out", 4, "cm", "reach {} cm out to the right with the right hand"),
)}


def effects(t: Trace) -> dict[str, np.ndarray]:
    """How much of each effect every run had (at its peak, or in the end for turns and travel)."""
    feet, up, tilt = t.feet(), t.up, t.tilt
    steady = np.where(tilt < 30, 1.0, np.nan)
    peak = lambda x: np.nan_to_num(np.nanmax(np.where(np.isfinite(x), x, -1.0), axis=1))  # noqa: E731
    yaw, go = t.yaw()[:, -1], (t["com"][:, -1] - t["com"][:, 0]) * 100
    z = t.qpos[..., 2] * 100
    lean = np.degrees(np.arcsin(np.clip(up, -1, 1)))
    out = {"turn_left": yaw, "turn_right": -yaw, "go_forward": -go[:, 1], "go_backward": go[:, 1], "go_left": go[:, 0],
           "go_right": -go[:, 0], "crouch": peak((z[:, :1] - z) * steady * np.where(feet.all(-1), 1, np.nan)),
           "lean_forward": peak(lean[..., 2]), "lean_back": peak(-lean[..., 2]),
           "lean_left": peak(lean[..., 1]), "lean_right": peak(-lean[..., 1])}
    for k, side in enumerate(("left", "right")):
        lifted = (t[f"{side[0]}_pos"][..., 2] - t[f"{side[0]}_pos"][:, :1, 2]) * 100
        out[f"{side}_foot_up"] = peak(lifted * steady * np.where(feet[..., 1 - k] & ~feet[..., k], 1, np.nan))
        hand = (t[f"{side[0]}_hand"] - t[f"{side[0]}_hand"][:, :1]) * 100
        out[f"{side}_hand_up"], out[f"{side}_hand_forward"] = hand[..., 2], -hand[..., 1]
        out[f"{side}_hand_out"] = peak(hand[..., 0] * (1 - 2 * k))
    for way in ("up", "forward"):
        a, b = out[f"left_hand_{way}"], out[f"right_hand_{way}"]
        out[f"both_hands_{way}"] = peak(np.minimum(a, b))
        out[f"left_hand_{way}"], out[f"right_hand_{way}"] = peak(a), peak(b)
    return {k: np.where(t.finite, v, 0.0) for k, v in out.items()}


@dataclass
class Idea:
    """A move as numbers: how far each joint is from standing at every keyframe, and the time it gets."""

    angles: np.ndarray  # [K, 16] degrees
    ms: np.ndarray  # [K]
    hold: np.ndarray  # [K]
    origin: str = ""  # what it came from

    def copy(self, **changes) -> Idea:
        return Idea(**{"angles": self.angles.copy(), "ms": self.ms.copy(), "hold": self.hold.copy(),
                       "origin": self.origin} | changes)


@dataclass
class Elite:
    """The cleanest move found so far for one step of one effect."""

    idea: Idea
    value: float
    quality: float
    share: float  # of the likely worlds it works in
    drive: float = 1.0  # how much its variations brought lately
    saved: str | None = None


class Mind:
    """The moves he has thought of so far, and how he gets from them to new ones. No threads, no files."""

    def __init__(self, world, cal, stand: dict[int, float], belief=None, seed: int | None = None) -> None:
        self.world, self.cal, self.belief = world, cal, belief
        self.stand = np.array([stand[s] for s in SIDS])
        self.rng = np.random.default_rng(seed)
        self.reach = Reach(world.physics)
        lo, hi = np.array([cal.limits_deg(s) for s in SIDS]).T
        self.lo, self.hi = np.minimum(lo + 1 - self.stand, 0), np.maximum(hi - 1 - self.stand, 0)
        self.speed = np.array([cal.joint(s).get("speed_dps") or 300.0 for s in SIDS]) * 0.5
        self.elites: dict[tuple[str, int], Elite] = {}
        self.ideas: list[Idea] = [Idea(np.zeros((1, 16)), np.array([600]), np.array([0]), "standing")]
        self.tried = 0

    # ---- moves <-> ideas --------------------------------------------------------------------------------------------

    def idea_of(self, move: dict) -> Idea:
        """Any keyframe move, played from standing. MoveError when it cannot be."""
        c = compile_move(move, self.cal, dict(zip(SIDS, map(float, self.stand))))
        if c["errors"]:
            raise MoveError("; ".join(c["errors"][:3]))
        angles, ms, hold, t = [], [], [], 0
        for f in c["frames_deg"]:
            t += f["ms"]
            if f["key"]:
                pose = np.array([f["pose"][s] for s in SIDS]) - self.stand
                if angles and np.abs(pose - angles[-1]).max() < 0.1:
                    hold[-1] += t
                else:
                    angles.append(pose), ms.append(t), hold.append(0)
                t = 0
        if len(angles) > 1 and np.abs(angles[-1]).max() < 1:  # the way back is part of every idea
            del angles[-1], ms[-1], hold[-1]
        return self._possible(Idea(np.array(angles), np.array(ms), np.array(hold), move.get("name", "")))

    def move_of(self, idea: Idea, name: str = "dream", effect: Effect | None = None, says: str = "") -> dict:
        used = [k for k in range(16) if np.abs(idea.angles[:, k]).max() > MOVES_DEG] or [0]
        frames = [{"ms": int(ms), "hold_ms": int(hold), "ease": "smooth",
                   "pose": {JOINTS[SIDS[k]].name: round(float(self.stand[k] + row[k]), 1) for k in used}}
                  for row, ms, hold in zip(idea.angles, idea.ms, idea.hold)]
        back = np.abs(idea.angles[-1] / self.speed).max() * 1000
        return validate({"name": name, "description": says, "keyframes": frames, "return_to_start": True,
                         "return_ms": int(min(5000, max(600, math.ceil(back / GRID_MS) * GRID_MS))),
                         "limits": limits_for(effect), "author": "dream", "tags": ["dreamed", effect.name] if effect else ["dreamed"]})

    def _possible(self, idea: Idea) -> Idea:
        """Within the joints' ranges and speeds, on the time grid."""
        idea.angles = np.clip(idea.angles, self.lo, self.hi)
        need = np.abs(np.diff(idea.angles, axis=0, prepend=0)) / self.speed * 1000
        idea.ms = np.ceil(np.clip(np.maximum(idea.ms, need.max(1)), 2 * GRID_MS, 4000) / GRID_MS).astype(int) * GRID_MS
        idea.hold = np.round(np.clip(idea.hold, 0, 2000) / GRID_MS).astype(int) * GRID_MS
        return idea

    # ---- having ideas -----------------------------------------------------------------------------------------------

    def _parents(self, n: int, about: str | None) -> list[tuple[Idea, Elite | None]]:
        pool = [(e.idea, e) for (name, _), e in self.elites.items() if about in (None, name)]
        if about:  # the strongest ones lead further
            pool = sorted(pool, key=lambda p: -p[1].value)[:6]
        pool += [(i, None) for i in self.ideas]
        w = np.array([(e.drive if e else 0.6) for _, e in pool])
        return [pool[i] for i in self.rng.choice(len(pool), n, p=w / w.sum())]

    def vary(self, a: Idea, b: Idea) -> Idea:
        """One change. b: another move to borrow from."""
        rng, kid = self.rng, a.copy()
        k, n = rng.integers(len(a.ms)), len(a.ms)
        kind = rng.choice(["torso", "foot", "hand", "joints", "scale", "mix", "borrow", "mirror", "time", "frames"],
                          p=[.18, .12, .14, .14, .10, .08, .08, .04, .06, .06])
        pose = self.stand + kid.angles[k]
        if kind in ("torso", "foot", "hand"):
            size = rng.choice([0.5, 1.0, 2.0])
            side = rng.choice(["left", "right"])
            if kind == "torso":
                keep = rng.random(5) < 0.45  # in a few of the directions
                pose = self.reach.move(pose, torso=size * keep * rng.normal(0, [1.2, 1.2, 1.5, 5, 6]))
            elif kind == "foot":
                pose = self.reach.move(pose, feet={side: size * rng.normal(0, [0.8, 1.5, 1.2])})
            else:
                by = size * rng.normal(0, [3, 4, 5])
                both = {"left": by, "right": by * [-1, 1, 1]}
                pose = self.reach.move(pose, hands=both if rng.random() < 0.4 else {side: both[side]})
            kid.angles[k] = pose - self.stand
        elif kind == "joints":
            step = np.where(rng.random(16) < 0.2, rng.normal(0, 8, 16), 0)
            if rng.random() < 0.5:
                step = np.where(np.abs(step) > 0, step, mirrored(step))
            kid.angles[k:k + 1 + rng.integers(2)] += step
        elif kind == "scale":
            kid.angles = kid.angles * rng.lognormal(0.1, 0.25)
        elif kind == "mix" and len(b.ms) == n:
            kid.angles += rng.normal(0, 0.6) * (b.angles - a.angles)
        elif kind == "borrow":  # his arms like this, his legs like that
            part = [ROW[s] for ids in (ARM if rng.random() < 0.5 else LEG).values() for s in ids]
            at = np.round(np.linspace(0, len(b.ms) - 1, n)).astype(int)
            kid.angles[:, part] = b.angles[at][:, part]
        elif kind == "mirror":
            kid.angles = mirrored(kid.angles)
        elif kind == "time":
            kid.ms = kid.ms * (rng.lognormal(0, 0.35) if rng.random() < 0.5 else rng.lognormal(0, 0.35, n))
            kid.hold = kid.hold + rng.choice([0, 0, 240]) - rng.choice([0, 0, 240])
        elif n < KEYFRAMES and (n == 1 or rng.random() < 0.6):  # another keyframe: a copy that the next rounds change
            new = kid.angles[k] * rng.uniform(0, 1.1) + np.where(rng.random(16) < 0.2, rng.normal(0, 6, 16), 0)
            kid.angles, kid.ms, kid.hold = (np.insert(x, k, v, axis=0) for x, v in (
                (kid.angles, new), (kid.ms, 420), (kid.hold, 0)))
        elif n > 1:
            kid.angles, kid.ms, kid.hold = (np.delete(x, k, axis=0) for x in (kid.angles, kid.ms, kid.hold))
        return self._possible(kid)

    # ---- trying them ------------------------------------------------------------------------------------------------

    def play(self, ideas: list[Idea], worlds=None) -> tuple[list[dict], list[dict], dict[str, np.ndarray]]:
        """(compiled, the gate's measures, effects) of moves played side by side."""
        start = dict(zip(SIDS, map(float, self.stand)))
        compiled = [compile_move(self.move_of(i), self.cal, start) for i in ideas]
        trace = self.world.run(compiled, worlds, settle_s=0.6)
        self.tried += len(ideas)
        return compiled, self.world.judged(trace), effects(trace)

    @staticmethod
    def _passes(compiled: dict, row: dict, effect: Effect) -> bool:
        c = compiled | {"move": compiled["move"] | {"limits": limits_for(effect)}}
        return not compiled["errors"] and gate.passes(c, row)

    def _quality(self, idea: Idea, row: dict, effect: Effect, got: dict[str, float]) -> float:
        """Clean: quick, calm, and nothing else going on."""
        travel = 0 if effect.travels else 1.0 * row["displacement_m"] * 100 + 0.4 * abs(row["yaw_deg"])
        drift = 0.4 * abs(got["turn_left"]) if effect.travels and "turn" not in effect.name else 0
        return -(3 * (idea.ms.sum() + idea.hold.sum()) / 1000 + 0.02 * np.abs(np.diff(idea.angles, axis=0, prepend=0)).sum()
                 + travel + drift + 20 * row["torque_saturation_s"]
                 + (0 if effect.name.startswith("lean") else 0.3 * row["max_tilt_deg"]))

    def round(self, about: str | None = None, kids: int = KIDS) -> list[tuple[str, int]]:
        """One round of thinking. Returns the steps he can do now and could not (or not as well) before."""
        parents = self._parents(kids, about)
        ideas = [self.vary(a, parents[(i + 1) % kids][0]) for i, (a, _) in enumerate(parents)]
        compiled, rows, got = self.play(ideas)
        found: dict[tuple[str, int], tuple[float, int]] = {}
        for name, e in EFFECTS.items():
            for i in np.flatnonzero(got[name] >= e.step):
                key, q = (name, int(got[name][i] // e.step)), self._quality(ideas[i], rows[i], e, {k: v[i] for k, v in got.items()})
                old = max(self.elites[key].quality if key in self.elites else -math.inf, found.get(key, (-math.inf,))[0])
                if q > old + 1 and self._passes(compiled[i], rows[i], e):
                    found[key] = (q, i)
        # new ground first, then what he was asked about, then clear improvements
        order = sorted(found, key=lambda k: (k in self.elites, k[0] != about, -k[1]))[:12]
        better = self._keep([(k, ideas[found[k][1]], found[k][0]) for k in order])
        brought = {found[k][1] for k in better}
        for i, (_, e) in enumerate(parents):
            if e is not None:
                e.drive = min(3.0, e.drive + 0.5) if i in brought else max(0.1, e.drive * 0.97)
        return better

    def _keep(self, candidates: list[tuple[tuple[str, int], Idea, float]]) -> list[tuple[str, int]]:
        """Those that also work in the worlds he may be in."""
        if not candidates:
            return []
        shares, values = self.shares([(EFFECTS[k[0]], idea) for k, idea, _ in candidates], TRY_WORLDS)
        out = []
        for (key, idea, q), share, value in zip(candidates, shares, values):
            if share >= HOLDS_UP and value >= EFFECTS[key[0]].step * key[1] * 0.8:
                self.elites[key] = Elite(idea, round(float(value), 1), q, share)
                out.append(key)
        return out

    def shares(self, ideas: list[tuple[Effect, Idea]], n: int) -> tuple[list[float], list[float]]:
        """Per move: the share of n likely worlds it passes in, and how much of its effect it has there (median)."""
        from .worlds import sample

        worlds = self.belief.worlds(n) if self.belief is not None else sample(n, int(self.rng.integers(1 << 30)))
        many = [i for _, i in ideas for _ in worlds]
        compiled, rows, got = self.play(many, worlds * len(ideas))
        ok = np.array([self._passes(c, r, ideas[k // n][0]) for k, (c, r) in enumerate(zip(compiled, rows))]).reshape(-1, n)
        return ok.mean(1).tolist(), [float(np.median(got[e.name][k * n:(k + 1) * n])) for k, (e, _) in enumerate(ideas)]

    # ---- remembering ------------------------------------------------------------------------------------------------

    def to_json(self) -> dict:
        return {"stand": self.stand.round(2).tolist(), "tried": self.tried, "elites": [
            {"effect": k[0], "step": k[1], "value": e.value, "quality": round(e.quality, 2), "share": e.share, "saved": e.saved,
             "angles": e.idea.angles.round(2).tolist(), "ms": e.idea.ms.tolist(), "hold": e.idea.hold.tolist(),
             "origin": e.idea.origin} for k, e in self.elites.items()]}

    def recall(self, data: dict) -> None:
        self.tried = data.get("tried", 0)
        for r in data["elites"]:
            if r["effect"] in EFFECTS:
                idea = self._possible(Idea(np.array(r["angles"]), np.array(r["ms"]), np.array(r["hold"]), r["origin"]))
                self.elites[r["effect"], r["step"]] = Elite(idea, r["value"], r["quality"], r["share"], saved=r["saved"])


def limits_for(effect: Effect | None) -> dict:
    """What the gate allows a move that is for this. None: anything that ends on his feet (before he knows what for)."""
    tilt = 45 if effect is None or effect.name.startswith("lean") else 25 if effect.travels else 20
    return {"max_tilt_deg": tilt, "allow_ground_contact": False, "locomotion": effect is None or effect.travels}
