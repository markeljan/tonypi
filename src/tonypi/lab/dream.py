"""Daydreaming: while Tony has nothing to do he tries movements in his head and keeps the good ones.

A round takes moves he knows, changes them a little (the torso a bit lower, a hand further, another rhythm, the same
twice, the arms of one with the legs of another, one ankle that keeps his balance), plays all of them in MuJoCo at once
and looks at what they do. EFFECTS says what counts: how low he crouched, how high a hand came, how long he stood on one
leg, in small steps. For every step he remembers the cleanest move that gets there, and builds the next ones on it
(MAP-Elites: many small discoveries feed each other).

What he finds has to hold up in worlds he may really be in (worlds.Belief), and before it is saved in the lab's library
in 64 of them. It is saved under a name that says what it does, `crouch_4cm`, `turn_left_20deg`, and runs on the body
only through the lab's gate, like every self-made move. Better ones replace it until it has worked on the real body. When
he stands differently than he did, or finds out something about himself (Belief.news), all of it has to hold up again.

`Dreamer` is a process of its own (tonypi-dream.service, `tonypi-lab dream`) that gets only the computing time nobody
else wants. Normally it backs off as discoveries slow down. In until-stop mode it thinks about one kind after the other
whenever his voice and body are idle. A faster computer can dream for him too: `pass_on` writes what it found into
data/dreams.json, and every Tony takes that over once. Events:

    dream.ask   {"about": "crouch" or null, "seconds": 60, "idea": a move or null}   think about this now
    dreaming    {"state": "thinking", why not, or "over", "about", "tried", "knows"}   over: `found` is what came of a wish
    dreamed     {"name", "effect", "value", "unit", "says", "holds_up", "from"}      a new move is in the library
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
import queue
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tonypi.brain import store
from tonypi.core import bus
from tonypi.core.feed import BodyFeed
from tonypi.core.files import keep
from tonypi.motion.library import REPO_DATA_DIR
from tonypi.voice.autonomy import IDLE_S
from tonypi.voice.client import VoiceClient

from . import dance, gate
from .calibration import Calibration
from .check import simulator
from .joints import JOINTS
from .library import Library
from .moves import MoveError, compile_move, read_file, standing, validate
from .physics import SIDS, Trace
from .reach import ARM, LEG, ROW, Reach, mirrored
from .worlds import Belief, sample

log = logging.getLogger(__name__)
GIVEN = REPO_DATA_DIR / "dreams.json"  # what he dreamed on a faster computer
GRID_MS = 60  # all timings are multiples of this: moves that change frames together simulate fastest
KIDS, KEYFRAMES = 48, 8  # moves tried per round, keyframes a move may grow to
AT_ONCE = 64  # moves simulated side by side
TOGETHER_S, SHORT_S = 250.0, 60.0  # and for so long all together: more needs a lot of memory, and while somebody may call
# him away, more would take too long
SETTLES_S = 0.6  # he has to stand still for so long at the end
LONGEST_MS = 20_000  # longer moves are no start for a dream, and none becomes longer
COOL_C, HOT_C = 58.0, 75.0  # in between he thinks less and less of the time, above not at all
SAY_S, SCENE_S = 10.0, 4.0  # how often he says how far he is, and shows something of what he dreams
TRY_WORLDS, FINAL_WORLDS, HOLDS_UP = 10, 64, 0.9
MAKES_UP_S = 300.0  # a dance somebody asked for gets so long at most: he is through as soon as he has one
MOVES_DEG = 1.5  # joints that never move further than this are left out of a saved move
LOOK_EVERY, STOOD = 14, 6  # simulator steps between two looks at a dream, and looks in a row, to call it standing
OTHER = {"left": "right", "right": "left", "both": "both", "": ""}  # legs, seen in a mirror


@dataclass(frozen=True)
class Effect:
    name: str
    step: float
    unit: str
    says: str
    travels: bool = False  # it takes him somewhere
    least: int = 1  # fewer steps than this are not worth a place in the library
    lifts: bool = False  # a foot leaves the floor for it
    composed: bool = False  # put together from the others (dance.py). They are numbered, and `says` tells their seconds

    def amount(self, steps: int) -> str:
        return self.says.format(f"{self.step * steps:g}")


EFFECTS = {e.name: e for e in (
    Effect("turn_left", 10, "deg", "turn {} degrees to the left", True),
    Effect("turn_right", 10, "deg", "turn {} degrees to the right", True),
    Effect("go_forward", 2, "cm", "move {} cm forward", True),
    Effect("go_backward", 2, "cm", "move {} cm backward", True),
    Effect("go_left", 2, "cm", "move {} cm to the left", True),
    Effect("go_right", 2, "cm", "move {} cm to the right", True),
    Effect("crouch", 1, "cm", "crouch {} cm down and come back up", least=2),
    Effect("lean_forward", 5, "deg", "lean {} degrees forward and straighten up", least=2),
    Effect("lean_back", 5, "deg", "lean {} degrees back and straighten up", least=2),
    Effect("lean_left", 5, "deg", "lean {} degrees to the left and straighten up", least=2),
    Effect("lean_right", 5, "deg", "lean {} degrees to the right and straighten up", least=2),
    Effect("left_foot_up", 1, "cm", "stand on the right foot and lift the left one {} cm", lifts=True),
    Effect("right_foot_up", 1, "cm", "stand on the left foot and lift the right one {} cm", lifts=True),
    Effect("left_hand_up", 4, "cm", "raise the left hand {} cm", least=3),
    Effect("right_hand_up", 4, "cm", "raise the right hand {} cm", least=3),
    Effect("both_hands_up", 4, "cm", "raise both hands {} cm", least=3),
    Effect("left_hand_forward", 4, "cm", "reach {} cm forward with the left hand", least=2),
    Effect("right_hand_forward", 4, "cm", "reach {} cm forward with the right hand", least=2),
    Effect("both_hands_forward", 4, "cm", "reach {} cm forward with both hands", least=2),
    Effect("left_hand_out", 4, "cm", "reach {} cm out to the left with the left hand", least=2),
    Effect("right_hand_out", 4, "cm", "reach {} cm out to the right with the right hand", least=2),
    Effect("both_hands_out", 4, "cm", "spread both arms {} cm", least=2),
    Effect("bob", 1, "x", "bob down and up {} times", least=2),
    Effect("sway", 1, "x", "sway from side to side {} times", least=2),
    Effect("flap", 1, "x", "flap both arms {} times", least=2),
    Effect("left_foot_ahead", 1, "cm", "stand with the left foot {} cm ahead and take it back", least=2, lifts=True),
    Effect("right_foot_ahead", 1, "cm", "stand with the right foot {} cm ahead and take it back", least=2, lifts=True),
    Effect("feet_apart", 1, "cm", "stand with the feet {} cm further apart and come back", least=2, lifts=True),
    Effect("on_left_leg", 1, "s", "balance on the left leg for {} s", least=2, lifts=True),
    Effect("on_right_leg", 1, "s", "balance on the right leg for {} s", least=2, lifts=True),
    Effect("left_kick", 2, "cm", "kick {} cm forward with the left foot", least=2, lifts=True),
    Effect("right_kick", 2, "cm", "kick {} cm forward with the right foot", least=2, lifts=True),
    Effect("dance", 1, "s", "dance for {} seconds to a tune of its own", composed=True),
)}


def next_effect(rounds: int) -> str:
    """One kind after the other, by the saved round count. What takes him somewhere only when somebody asks: after 680
    rounds such dreams got him 2 cm and 20 degrees far, his body may not play them at the cable, and his steered walks do
    it better."""
    names = [e.name for e in EFFECTS.values() if not e.travels]
    return names[rounds % len(names)]


def called(effect: str, steps: int) -> str:
    """The name of the move that does so many steps of an effect."""
    e = EFFECTS[effect]
    return f"{e.name}_{steps}" if e.composed else f"{e.name}_{e.step * steps:g}{e.unit}"


def what_for(move: dict) -> tuple[str, int] | None:
    """The other way round: what a move he dreamed up is for, and how many steps of it he does. None: he did not dream it."""
    e = EFFECTS.get(move["tags"][-1]) if move.get("author") == "dream" and move.get("tags") else None
    return e and (e.name, round(float(move["name"][len(e.name) + 1:].removesuffix(e.unit)) / e.step))


def does(key: tuple[str, int], idea: Idea) -> str:
    """What he does in it, in words."""
    effect = EFFECTS[key[0]]
    return effect.amount(int(idea.seconds) if effect.composed else key[1])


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
    gap = (t["l_pos"] - t["r_pos"]) * 100
    gap = gap - gap[:, :1]
    out["feet_apart"] = _stood(gap[..., 0], feet, tilt)
    out["bob"] = _swings(-z, 1.5)[0]
    out["sway"] = (sum(_swings(t["com"][..., 0] * 100, 3)) + 1) // 2  # left, right, left, right: twice
    for k, side in enumerate(("left", "right")):
        foot = (t[f"{side[0]}_pos"] - t[f"{side[0]}_pos"][:, :1]) * 100
        lifted = feet[..., 1 - k] & ~feet[..., k]
        out[f"{side}_foot_up"] = peak(foot[..., 2] * steady * np.where(lifted, 1, np.nan))
        out[f"{side}_kick"] = peak(-foot[..., 1] * steady * np.where(lifted, 1, np.nan))
        out[f"on_{OTHER[side]}_leg"] = _longest(lifted & (tilt < 30)) * t.p.dt
        out[f"{side}_foot_ahead"] = _stood(-gap[..., 1] * (1 - 2 * k), feet, tilt)
        hand = (t[f"{side[0]}_hand"] - t[f"{side[0]}_hand"][:, :1]) * 100
        out[f"{side}_hand_up"], out[f"{side}_hand_forward"] = hand[..., 2], -hand[..., 1]
        out[f"{side}_hand_out"] = hand[..., 0] * (1 - 2 * k)
    out["flap"] = _swings(np.minimum(out["left_hand_up"], out["right_hand_up"]), 4)[0]
    for way in ("up", "forward", "out"):
        a, b = out[f"left_hand_{way}"], out[f"right_hand_{way}"]
        out[f"both_hands_{way}"] = peak(np.minimum(a, b))
        out[f"left_hand_{way}"], out[f"right_hand_{way}"] = peak(a), peak(b)
    return {k: np.where(t.finite, v, 0.0) for k, v in out.items()}


def _stood(x: np.ndarray, feet: np.ndarray, tilt: np.ndarray) -> np.ndarray:
    """The most every run had of it for a third of a second, upright and with both feet on the floor."""
    x = np.where(feet.all(-1) & (tilt < 30) & np.isfinite(x), x, -1.0)[:, ::LOOK_EVERY]
    return np.lib.stride_tricks.sliding_window_view(x, STOOD, axis=1).min(-1).max(1)


def _swings(x: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """How many times every run went up, and down, by at least `size`, each time after the other."""
    low, high = x[:, 0].copy(), x[:, 0].copy()  # since it last turned round
    way, ups, downs = (np.zeros(len(x), int) for _ in range(3))
    for now in x[:, ::LOOK_EVERY].T:
        low, high = np.minimum(low, now), np.maximum(high, now)
        up, down = (way <= 0) & (now - low >= size), (way >= 0) & (high - now >= size)
        ups, downs, way = ups + up, downs + down, np.where(up, 1, np.where(down, -1, way))
        low, high = np.where(down, now, low), np.where(up, now, high)
    return ups, downs


def _longest(on: np.ndarray) -> np.ndarray:
    """The longest time without a break in every run, in simulator steps."""
    n = np.cumsum(on, 1)
    return (n - np.maximum.accumulate(np.where(on, 0, n), 1)).max(1)


@dataclass
class Idea:
    """A move as numbers: how far each joint is from standing at every keyframe, and the time it gets."""

    angles: np.ndarray  # [K, 16] degrees
    ms: np.ndarray  # [K]
    hold: np.ndarray  # [K]
    origin: str = ""  # what it came from
    leg: str = ""  # "left", "right" or "both": whose ankle keeps his balance (motion/balance.py)

    @property
    def seconds(self) -> float:
        """Without the way back."""
        return float(self.ms.sum() + self.hold.sum()) / 1000

    def copy(self, **changes) -> Idea:
        return Idea(**{"angles": self.angles.copy(), "ms": self.ms.copy(), "hold": self.hold.copy(),
                       "origin": self.origin, "leg": self.leg} | changes)


@dataclass
class Elite:
    """The cleanest move found so far for one step of one effect."""

    idea: Idea
    value: float
    quality: float
    share: float  # of the likely worlds it works in
    drive: float = 1.0  # how much its variations brought lately
    round: int = 0  # when he had it
    saved: bool = False
    doubted: bool = False  # he stood differently then, or took himself for another


class Mind:
    """The moves he has thought of so far, and how he gets from them to new ones. No threads, no files."""

    def __init__(self, world, cal, stand: dict[int, float], belief=None, seed: int | None = None) -> None:
        self.world, self.cal, self.belief = world, cal, belief
        self.stand = np.array([stand[s] for s in SIDS])
        self.rng = np.random.default_rng(seed)
        self.reach = Reach(world.physics)
        self._ranges()
        self.speed = np.array([cal.joint(s).get("speed_dps") or 300.0 for s in SIDS]) * 0.5
        self.elites: dict[tuple[str, int], Elite] = {}
        self.ideas: list[Idea] = [Idea(np.zeros((1, 16)), np.array([600]), np.array([0]), "standing")]
        self.wish: Idea | None = None  # what somebody asked him to think about
        self.free: Callable[[str], bool] = lambda name: True  # may something new have this name?
        self.tried = self.rounds = 0
        self.checkpoint: Callable[[], None] | None = None
        self.scene: tuple[Idea, str] = (self.ideas[0], "standing")  # something of the last round, to look at

    def _ranges(self) -> None:
        lo, hi = np.array([self.cal.limits_deg(s) for s in SIDS]).T
        self.lo, self.hi = np.minimum(lo + 1 - self.stand, 0), np.maximum(hi - 1 - self.stand, 0)

    # ---- moves <-> ideas --------------------------------------------------------------------------------------------

    def idea_of(self, move: dict) -> Idea:
        """Any keyframe move, played from standing; one that is too fast or reaches too far becomes one he can do."""
        c = compile_move(move, self.cal, dict(zip(SIDS, map(float, self.stand))))
        if c["duration_ms"] > LONGEST_MS:
            raise MoveError(f"{c['duration_ms'] / 1000:.0f} s is too long to dream about")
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
        return self._possible(Idea(np.array(angles), np.array(ms), np.array(hold), move.get("name", ""), move.get("balance", "")))

    def move_of(self, idea: Idea, name: str = "dream", effect: Effect | None = None, says: str = "") -> dict:
        used = [k for k in range(16) if np.abs(idea.angles[:, k]).max() > MOVES_DEG] or [0]
        back = np.abs(idea.angles[-1] / self.speed).max() * 1000
        back = int(min(4000, max(600, math.ceil(back / GRID_MS) * GRID_MS)))
        frames = [{"ms": int(ms), "hold_ms": int(hold), "ease": "smooth",
                   "pose": {JOINTS[SIDS[k]].name: round(float(self.stand[k] + row[k]), 1) for k in used}}
                  for row, ms, hold in zip([*idea.angles, np.zeros(16)], [*idea.ms, back], [*idea.hold, 0])]  # ends standing
        return validate({"name": name, "description": says, "keyframes": frames, **({"balance": idea.leg} if idea.leg else {}),
                         "limits": limits_for(effect), "author": "dream", "tags": ["dreamed", effect.name] if effect else ["dreamed"]})

    def _possible(self, idea: Idea) -> Idea:
        """Within the joints' ranges and speeds, on the time grid. What comes after LONGEST_MS is cut off."""
        idea.angles = np.clip(idea.angles, self.lo, self.hi)
        need = np.abs(np.diff(idea.angles, axis=0, prepend=0)) / self.speed * 1000
        idea.ms = np.ceil(np.clip(np.maximum(idea.ms, need.max(1)), 2 * GRID_MS, 4000) / GRID_MS).astype(int) * GRID_MS
        idea.hold = np.round(np.clip(idea.hold, 0, 2000) / GRID_MS).astype(int) * GRID_MS
        n = max(1, int(np.searchsorted(np.cumsum(idea.ms + idea.hold), LONGEST_MS - 2000, side="right")))  # and the way back
        idea.angles, idea.ms, idea.hold = idea.angles[:n], idea.ms[:n], idea.hold[:n]
        return idea

    # ---- having ideas -----------------------------------------------------------------------------------------------

    def _parents(self, n: int, about: str | None) -> list[tuple[Idea, Elite | None]]:
        """What the moves of a round are made from: three of five times one of his best finds (about that), else any move
        he knows. He knows so many that without this share he hardly ever built on what he had found."""
        best = [(e.idea, e) for (name, _), e in self.elites.items() if about in (None, name) and not EFFECTS[name].composed]
        if about:  # the strongest ones lead further
            best = sorted(best, key=lambda p: -p[1].value)[:6]
        pool = best + [(i, None) for i in self.ideas]
        w = np.array([e.drive for _, e in best] + [1.0] * len(self.ideas))
        if best:
            w[:len(best)] *= 1.5 * len(self.ideas) / w[:len(best)].sum()
        chosen = [pool[i] for i in self.rng.choice(len(pool), n, p=w / w.sum())]
        if self.wish is not None:
            chosen[::3] = [(self.wish, None)] * len(chosen[::3])
        return chosen

    def vary(self, a: Idea, b: Idea) -> Idea:
        """One change. b: another move to borrow from."""
        rng, kid = self.rng, a.copy()
        k, n = rng.integers(len(a.ms)), len(a.ms)
        kind = rng.choice(["torso", "foot", "hand", "joints", "scale", "mix", "borrow", "mirror", "time", "frames", "leg", "again"],
                          p=[.17, .12, .14, .11, .08, .08, .08, .04, .06, .06, .02, .04])
        pose = self.stand + kid.angles[k]
        if kind in ("torso", "foot", "hand"):
            size = rng.choice([0.5, 1.0, 2.0])
            side = rng.choice(["left", "right"])
            if kind == "torso":
                keep = rng.random(5) < 0.45  # in a few of the directions
                pose = self.reach.move(pose, torso=size * keep * rng.normal(0, [1.2, 1.2, 1.5, 5, 6]))
            elif kind == "foot":
                pose = self.reach.move(pose, feet={side: size * rng.normal(0, [0.8, 1.5, 1.2])})
                if rng.random() < 0.5:
                    kid.leg = OTHER[side]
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
            limbs = ARM if rng.random() < 0.5 else LEG
            part = [ROW[s] for ids in limbs.values() for s in ids]
            at = np.round(np.linspace(0, len(b.ms) - 1, n)).astype(int)
            kid.angles[:, part] = b.angles[at][:, part]
            kid.leg = b.leg if limbs is LEG else kid.leg
        elif kind == "mirror":
            kid.angles, kid.leg = mirrored(kid.angles), OTHER[kid.leg]
        elif kind == "leg":
            kid.leg = str(rng.choice(list(OTHER)))
        elif kind == "time":
            kid.ms = kid.ms * (rng.lognormal(0, 0.35) if rng.random() < 0.5 else rng.lognormal(0, 0.35, n))
            kid.hold = kid.hold + rng.choice([0, 0, 240, 960]) - rng.choice([0, 0, 240])
        elif kind == "again" and n <= KEYFRAMES // 2:  # the same once more, with a way back in between where it has none
            back = slice(0, int(n == 1))
            kid.angles = np.concatenate([kid.angles, kid.angles[back] * rng.uniform(0, 0.3), kid.angles])
            kid.ms, kid.hold = (np.concatenate([x, y * x[back], x]) for x, y in ((kid.ms, 1), (kid.hold, 0)))
        elif n < KEYFRAMES and (n == 1 or rng.random() < 0.6):  # another keyframe: a copy that the next rounds change
            new = kid.angles[k] * rng.uniform(0, 1.1) + np.where(rng.random(16) < 0.2, rng.normal(0, 6, 16), 0)
            kid.angles, kid.ms, kid.hold = (np.insert(x, k, v, axis=0) for x, v in (
                (kid.angles, new), (kid.ms, 420), (kid.hold, 0)))
        elif n > 1:
            kid.angles, kid.ms, kid.hold = (np.delete(x, k, axis=0) for x in (kid.angles, kid.ms, kid.hold))
        return self._possible(kid)

    # ---- trying them ------------------------------------------------------------------------------------------------

    def play(self, ideas: list[Idea], worlds=None) -> tuple[list[dict], list[dict], dict[str, np.ndarray]]:
        """(compiled, the gate's measures, effects) of moves played side by side. In worlds other than the model's own his
        balance sensor has its faults too."""
        start = dict(zip(SIDS, map(float, self.stand)))
        made = {k: compile_move(self.move_of(i), self.cal, start) for k, i in {id(i): i for i in ideas}.items()}
        compiled = [made[id(i)] for i in ideas]  # the same one in many worlds
        rows, got = [{}] * len(ideas), {name: np.zeros(len(ideas)) for name in EFFECTS}
        for some in self._side_by_side(ideas):
            if self.checkpoint:
                self.checkpoint()
            seed = None if worlds is None else int(self.rng.integers(1 << 30))
            trace = self.world.run([compiled[i] for i in some], worlds and [worlds[i] for i in some], settle_s=SETTLES_S, seed=seed)
            for i, row in zip(some, self.world.judged(trace)):
                rows[i] = row
            for name, values in effects(trace).items():
                got[name][some] = values
        self.tried += len(ideas)
        return compiled, rows, got

    def _side_by_side(self, ideas: list[Idea]) -> Iterator[list[int]]:
        """Which of them are simulated together: all wait for the longest, so those that take about as long. What he
        balances in goes apart. Somebody who calls him waits for one of these pieces at most."""
        takes = [i.seconds + SETTLES_S for i in ideas]
        most_s = SHORT_S if self.checkpoint else TOGETHER_S
        for balances in (False, True):
            some: list[int] = []
            for i in sorted((i for i, x in enumerate(ideas) if bool(x.leg) == balances), key=takes.__getitem__):
                if some and (len(some) == AT_ONCE or (len(some) + 1) * takes[i] > most_s):
                    yield some
                    some = []
                some.append(i)
            if some:
                yield some

    @staticmethod
    def _passes(compiled: dict, row: dict, effect: Effect) -> bool:
        c = compiled | {"move": compiled["move"] | {"limits": limits_for(effect)}}
        return not compiled["errors"] and gate.passes(c, row)

    def _quality(self, idea: Idea, row: dict, effect: Effect, got: dict[str, float]) -> float:
        """Clean: quick, calm, nothing else going on, and an ankle that balances only where it takes one."""
        travel = 0 if effect.travels else 1.0 * row["displacement_m"] * 100 + 0.4 * abs(row["yaw_deg"])
        drift = 0.4 * abs(got["turn_left"]) if effect.travels and "turn" not in effect.name else 0
        return -(3 * idea.seconds + 0.02 * np.abs(np.diff(idea.angles, axis=0, prepend=0)).sum()
                 + travel + drift + 20 * row["torque_saturation_s"] + (2 if idea.leg else 0)
                 + (0 if effect.name.startswith("lean") else 0.3 * row["max_tilt_deg"]))

    def round(self, about: str | None = None, kids: int = KIDS, another: bool = False) -> list[tuple[str, int]]:
        """One round of thinking. Returns the steps he can do now and could not (or not as well) before. another: somebody
        waits for a new dance."""
        if self.cal.refresh():  # somebody measured his joints meanwhile
            self._ranges()
        if about and EFFECTS[about].composed:
            return self._dance(another)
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
        self.rounds += 1  # an interrupted batch leaves the same effect due next time
        brought = {found[k][1] for k in better}
        i = found[better[0]][1] if better else int(self.rng.integers(kids))
        self.scene = ideas[i], does(better[0], ideas[i]) if better else f"what if ... ({ideas[i].origin})"
        for i, (_, e) in enumerate(parents):
            if e is not None:
                e.drive = min(3.0, e.drive + 0.5) if i in brought else max(0.1, e.drive * 0.97)
        return better

    def _dance(self, another: bool) -> list[tuple[str, int]]:
        """A round in which he makes up a dance: one more while he has few, or for whoever waits for one, else a livelier one
        for the dullest that may go."""
        better, made = [], dance.compose(self, EFFECTS)
        if made:
            idea, lively = made
            mine = {k: e.quality for k, e in self.elites.items() if k[0] == "dance"}
            if another or len(mine) < dance.DANCES:
                numbers = itertools.count(max((n for _, n in mine), default=0) + 1)
                key = "dance", next(n for n in numbers if self.free(called("dance", n)))
            else:
                key = min((k for k in mine if self.free(called(*k))), key=mine.get, default=None)
            self.scene = idea, does(("dance", 0), idea)
            if key and lively > mine.get(key, -math.inf) + 1:
                better = self._keep([(key, idea, lively)])
        self.rounds += 1
        return better

    def _keep(self, candidates: list[tuple[tuple[str, int], Idea, float]]) -> list[tuple[str, int]]:
        """Those that also work in the worlds he may be in."""
        if not candidates:
            return []
        shares, values = self.shares([(EFFECTS[k[0]], idea) for k, idea, _ in candidates], TRY_WORLDS)
        out = []
        for (key, idea, q), share, value in zip(candidates, shares, values):
            if _good(key, share, value):
                old = self.elites.get(key)
                self.elites[key] = Elite(idea, round(float(value), 1), q, share, round=self.rounds + 1,
                                         doubted=old is not None and old.doubted)  # the library still has the old one
                out.append(key)
        return out

    def likely(self, n: int) -> list:
        """So many worlds he may be in."""
        return self.belief.worlds(n) if self.belief is not None else sample(n, int(self.rng.integers(1 << 30)))

    def shares(self, ideas: list[tuple[Effect, Idea]], n: int) -> tuple[list[float], list[float]]:
        """Per move: the share of n likely worlds it passes in, and how much of its effect it has there (median)."""
        worlds = self.likely(n)
        many = [i for _, i in ideas for _ in worlds]
        compiled, rows, got = self.play(many, worlds * len(ideas))
        ok = np.array([self._passes(c, r, ideas[k // n][0]) for k, (c, r) in enumerate(zip(compiled, rows))]).reshape(-1, n)
        return ok.mean(1).tolist(), [i.seconds if e.composed else float(np.median(got[e.name][k * n:(k + 1) * n]))
                                     for k, (e, i) in enumerate(ideas)]

    # ---- remembering ------------------------------------------------------------------------------------------------

    def to_json(self) -> dict:
        return {"tried": self.tried, "rounds": self.rounds, "elites": [
            {"effect": k[0], "step": k[1], "value": e.value, "quality": round(e.quality, 2), "share": e.share, "saved": e.saved,
             "doubted": e.doubted, "angles": e.idea.angles.round(2).tolist(), "ms": e.idea.ms.tolist(), "hold": e.idea.hold.tolist(),
             "origin": e.idea.origin, "leg": e.idea.leg} for k, e in self.elites.items()]}

    def recall(self, data: dict) -> None:
        self.tried, self.rounds = data["tried"], data["rounds"]
        for r in data["elites"]:
            if r["effect"] in EFFECTS:
                idea = self._possible(Idea(np.array(r["angles"]), np.array(r["ms"]), np.array(r["hold"]), r["origin"],
                                           r.get("leg", "")))
                self.elites[r["effect"], r["step"]] = Elite(idea, r["value"], r["quality"], r["share"],
                                                                saved=r["saved"], doubted=r.get("doubted", False))


def limits_for(effect: Effect | None) -> dict:
    """What the gate allows a move that is for this. None: anything that ends on his feet (before he knows what for)."""
    tilt = 45 if effect is None or effect.name.startswith("lean") else 25 if effect.travels else 20
    return {"max_tilt_deg": tilt, "allow_ground_contact": False, "locomotion": effect is None or effect.travels}


def moves_he_knows(library: Library, checked: Path) -> list[dict]:
    """Keyframe moves to start from: the basic ones, this robot's own checked ones (a folder) and those made up in the
    lab, without his own dreams."""
    names = [r["name"] for r in library.list() if r["author"] != "dream"]
    rows = [library.get(n) for n in names] + [read_file(p) for p in sorted(checked.glob("*.json"))]
    return [r["move"] for r in rows if "move" in r and not (r["move"].get("limits") or {}).get("objective")]


class InterruptedDream(Exception):
    """Leave a simulation at a batch boundary without promoting a partial result."""


def voice_busy() -> str | None:
    """A sleeping voice is normal. An unreachable voice cannot tell us when to yield."""
    try:
        s = VoiceClient(timeout=0.3).status()
    except (OSError, RuntimeError, ValueError):
        return "waiting for voice status"
    companion = s.get("companion") or {}
    if s.get("busy", True) or (s.get("autonomy") or {}).get("session") or s.get("session") not in ("on", "off"):
        return "someone needs him"
    ago = companion.get("ago_s") or {}
    if (companion.get("speaking", True) or (s["session"] == "on" and (s.get("idle_s") or 0) < IDLE_S)
            or any(ago.get(k) is not None and ago[k] < IDLE_S for k in ("addressed", "tony_spoke"))):
        return "waiting for quiet"
    return None


class Dreamer:
    """When he thinks, about what, and what becomes of it."""

    HARVEST, CHECKS = 8, 4  # rounds between looks at what is worth keeping, and how many of them get the full check at once
    RIPE = 4  # rounds a discovery has to stand before it is saved: early ones are replaced quickly

    def __init__(self, root: Path, threads: int = 2, world=None, seed: int | None = None) -> None:
        from .sim import World

        world = world or World(threads=threads)
        self.library, self.path = Library(root), root / "dreams.json"
        self.belief, self.taken, self.counts_on = Belief(root / "worlds.json", centre=world.physics.centre_mm), None, None
        self.mind = Mind(world, Calibration.load(root / "calibration.json"), standing(), self.belief, seed)
        try:
            self.mind.recall(own := json.loads(self.path.read_text()))
            self.taken, self.counts_on = own.get("taken"), own.get("counts_on")
        except (OSError, ValueError, KeyError, TypeError):
            pass  # nothing dreamed yet
        self.simulator = simulator(world.physics)
        self._doubt()
        self._take(json.loads(GIVEN.read_text()))
        for move in moves_he_knows(self.library, root.parent / "moves"):
            try:
                self.mind.ideas.append(self.mind.idea_of(move))
            except MoveError as e:
                log.info("%s is no start for a dream: %s", move.get("name"), e)
        self.mind.free = self._free
        self.feed, self.about, self.until, self.state, self._said, self._shown = BodyFeed(), None, 0.0, "", 0.0, 0.0
        self.wanted, self.found = False, []  # somebody waits for what comes of `about`, and what has come of it
        self._asked: queue.SimpleQueue = queue.SimpleQueue()
        self._wake, self.running = threading.Event(), True
        self._ear = bus.subscribe("dream.ask", "dream.control", on_event=self._ask)

    def close(self) -> None:
        self.running = False
        self._wake.set()
        self._ear.close()

    def _doubt(self) -> None:
        """His dreams count on the pose he stands in, on what he takes himself for and on the simulator. When that is not
        what it was, each of them gets the full check again (harvest)."""
        now = {"stand": self.mind.stand.round(1).tolist(), "believes": {k: round(v, 1) for k, v in self.belief.told.items()},
               "simulator": self.simulator}
        if now == self.counts_on:
            return
        self.counts_on = now
        for (effect, step), e in self.mind.elites.items():
            e.doubted = step >= EFFECTS[effect].least
        known = {called(*key) for key in self.mind.elites}
        for name in [r["name"] for r in self.library.own() if r["name"] not in known and r["author"] == "dream"]:
            self._give_up(name)  # nothing is left to check it with

    def _free(self, name: str) -> bool:
        """May a dream have this name? It takes it neither from a move of somebody else nor from one that has worked on
        his body."""
        if not self.library.has(name):
            return True
        row = self.library.get(name)
        return row["move"]["author"] == "dream" and not row["trials"]["ok"]

    def _give_up(self, name: str) -> None:
        if self.library.has(name) and self._free(name):
            self.library.delete(name)

    def _take(self, given: dict) -> None:
        """Once, what he dreamed on a faster computer, standing as he does now. What he has of his own stays as it is, and
        what he knows about his body has the last word."""
        if given["made"] == self.taken or given.get("stand") != self.counts_on["stand"]:
            return
        for r in given["dreams"]:
            key, move = (r["effect"], r["step"]), r["move"]
            own = self.mind.elites.get(key)
            if (not own.doubted if own else self.library.has(move["name"])) or not self._free(move["name"]):
                continue
            try:
                self.mind.elites[key] = Elite(self.mind.idea_of(move), r["value"], r["quality"], r["share"], saved=True,
                                              doubted=self.belief.seen > 0 or given.get("simulator") != self.simulator)
            except MoveError as e:  # his joints as measured do not go that far
                log.info("%s is nothing for him: %s", move["name"], e)
                continue
            self.library.save(move, note=f"dreamed on a faster computer: {_holds_up(r['share'])}; came from {r['from']}")
        self.taken = given["made"]
        self._write()

    def _write(self) -> None:
        keep(self.path, json.dumps(self.mind.to_json() | {"taken": self.taken, "counts_on": self.counts_on}))

    def _ask(self, ev) -> None:
        if ev.topic == "dream.control":
            self._wake.set()  # read the durable switch again, never treat it as a one-off request
            return
        self._asked.put(ev.data)
        self._wake.set()
        self._say("asked", again=True)

    def _listen(self) -> None:
        while not self._asked.empty():
            want = self._asked.get()
            about = want.get("about")
            self.about, self.mind.wish, self.found = about if about in EFFECTS else None, None, []
            seconds = min(600.0, float(want.get("seconds") or 60))
            if self.about and EFFECTS[self.about].composed:
                seconds = max(seconds, MAKES_UP_S)
            self.until = time.monotonic() + seconds
            if want.get("idea"):
                try:
                    self.mind.wish = self.mind.idea_of(want["idea"])
                except (MoveError, ValueError, TypeError) as e:
                    log.warning("cannot dream about that: %s", e)

    def why_not(self) -> str | None:
        """What keeps him from dreaming right now."""
        s = self.feed.latest(max_age=2.0)
        if s is None:
            return "his body is not there"
        if s.busy or s.mode == "active":
            return "he is busy"
        if s.battery_mv and s.battery_mv < 11_100 or s.draining:
            return "saving the battery"
        if (hot := cpu_celsius()) > HOT_C:
            return f"the computer is hot ({hot:.0f} C)"
        return None

    def _idle_mode(self) -> str:
        st = store.autonomy_state()
        mode = st["dream_mode"]
        if not self.running or mode not in ("auto", "until-stop"):
            raise InterruptedDream("idle dreams stopped")
        if st["paused_until"] > time.time():
            raise InterruptedDream("autonomy paused")
        if why := self.why_not() or (mode == "until-stop" and voice_busy()):
            raise InterruptedDream(why)
        return mode

    def _checkpoint(self) -> None:
        if not self._asked.empty():
            raise InterruptedDream("asked")
        self._idle_mode()

    def _say(self, state: str, again: bool = False, **more) -> None:
        now = time.monotonic()
        if again or state != self.state or now - self._said > SAY_S:
            self.state, self._said = state, now
            bus.publish("dreaming", {"state": state, "about": self.about, "tried": self.mind.tried,
                                     "knows": len(self.mind.elites)} | more)

    def run(self, seconds: float | None = None) -> None:
        """Dream until `close`, or for this long whatever his body does."""
        begin, pause = time.monotonic(), 0.0
        due = self.mind.rounds + self.HARVEST
        while self.running and (seconds is None or time.monotonic() - begin < seconds):
            self._listen()
            asked = seconds is not None or time.monotonic() < self.until
            began = time.monotonic()
            repeat = False
            try:
                if asked:
                    self.wanted = True
                else:
                    if self.wanted:  # explicit one-off requests work even with idle dreaming switched off
                        self.harvest(ripe=0, wish=True)
                        self._say("over", again=True, found=self.found)
                        self.about, self.mind.wish, self.wanted = None, None, False
                    repeat = self._idle_mode() == "until-stop"
                    self.mind.checkpoint = self._checkpoint
                    if repeat:
                        self.about = next_effect(self.mind.rounds)
                self._say("thinking")
                better = self.mind.round(self.about, another=asked)
                if not asked:
                    self._checkpoint()
                elif better and EFFECTS[better[0][0]].composed and self._check([(k, self.mind.elites[k]) for k in better]):
                    self.until = 0.0  # he has what somebody waits for
                if time.monotonic() - self._shown > SCENE_S:
                    self._shown, (idea, says) = time.monotonic(), self.mind.scene
                    bus.publish("dream.scene", {"says": says, "move": self.mind.move_of(idea)})
                pause = 0.0 if better or asked or repeat else min(60.0, pause * 1.4 + 0.5)
                if self.mind.rounds >= due or not asked and any(e.doubted for e in self.mind.elites.values()):
                    self.harvest()  # interrupted, it is due again after the next round
                    due = self.mind.rounds + self.HARVEST
            except InterruptedDream as why:
                self._say(str(why))
                pause = 2.0
            finally:
                self.mind.checkpoint = None
            self._sleep(pause if asked else max(pause, cooling(time.monotonic() - began)))
        if seconds is not None:
            self.harvest(most=len(self.mind.elites), ripe=0)
        else:
            self._write()

    def _sleep(self, seconds: float) -> None:
        if seconds and self.running:
            self._wake.wait(seconds)
            self._wake.clear()

    def harvest(self, most: int | None = None, ripe: int = RIPE, wish: bool = False) -> list[str]:
        """Discoveries that have stood for a while get the full check and a place in the library: at most so many, without
        a number a quarter of those that wait. What he doubts gets it again, and loses its place if it does not hold up any
        more; then comes what he could not do before, and last what he only does better now. What was checked before an
        interruption counts. wish: only what has come of it, because somebody waits."""
        self.belief.refresh()
        self._doubt()
        for key in [k for k, e in self.mind.elites.items() if e.saved and not self.library.has(called(*k))]:
            del self.mind.elites[key]  # his body could not do it (practice.py), so he looks for another way
        found = [(k, e) for k, e in self.mind.elites.items()
                 if e.doubted or not e.saved and k[1] >= EFFECTS[k[0]].least and self.mind.rounds - e.round >= ripe]
        if wish:
            found = [(k, e) for k, e in found if not e.doubted and self.about in (None, k[0])]
        new = {k for k, _ in found if not self.library.has(called(*k))}
        found = sorted(found, key=lambda ke: (ke[0][0] == self.about, ke[1].doubted, ke[0] in new, ke[0][1]), reverse=True)
        found = found[:max(self.CHECKS, len(found) // 4) if most is None else most]
        out = [name for i in range(0, len(found), self.CHECKS) for name in self._check(found[i:i + self.CHECKS])]
        self._write()
        return out

    def _check(self, found: list[tuple[tuple[str, int], Elite]]) -> list[str]:
        """The full check. Returns the names of what has a place in the library now."""
        out = []
        shares, values = self.mind.shares([(EFFECTS[k[0]], e.idea) for k, e in found], FINAL_WORLDS)
        for (key, e), share, value in zip(found, shares, values):
            if self.mind.checkpoint:
                self.mind.checkpoint()
            if not _good(key, share, value):
                del self.mind.elites[key]  # luck: it does not hold up
                if e.doubted:
                    self._give_up(called(*key))
                continue
            again, e.share, e.saved, e.doubted = e.doubted, share, True, False
            if name := self._save(key, e, share, value):
                out.append(name)
                if self.wanted and self.about in (None, key[0]) and not again:
                    self.found.append(name)
        return out

    def _save(self, key: tuple[str, int], e: Elite, share: float, value: float) -> str | None:
        effect, name = EFFECTS[key[0]], called(*key)
        says = does(key, e.idea)
        if not self._free(name):
            return None
        new = not self.library.has(name)
        self.library.save(self.mind.move_of(e.idea, name, effect, says[0].upper() + says[1:]),
                          note=f"dreamed: {_holds_up(share)}; came from {e.idea.origin or 'nothing'}")
        if new:  # a better way to do what he could do already is no news
            bus.publish("dreamed", {"name": name, "effect": effect.name, "value": round(value, 1), "unit": effect.unit,
                                    "says": says, "holds_up": _of_all(share), "from": e.idea.origin})
            bus.publish("skill_saved", {"name": name, "description": says, "source": "dream"})
        log.info("dreamed %s%s: %s (%s, from %s)", name, "" if new else " again", says,
                 _holds_up(share), e.idea.origin)
        return name


def _good(key: tuple[str, int], share: float, value: float) -> bool:
    """Does it hold up, and still do in the middle of them what its name says?"""
    effect = EFFECTS[key[0]]
    return share >= HOLDS_UP and (effect.composed or value >= 0.8 * effect.step * key[1])


def _of_all(share: float) -> str:
    return f"{round(share * FINAL_WORLDS)} of {FINAL_WORLDS}"


def _holds_up(share: float) -> str:
    return f"holds up in {_of_all(share)} likely worlds"


def pass_on(root: Path, out: Path = GIVEN, threads: int = 4) -> int:
    """Writes what was dreamed in this lab for every Tony, as far as it holds up once more in FINAL_WORLDS that nobody knows
    yet: the best of thousands was also lucky, and another Tony stands on another floor. Without what takes him somewhere:
    his steered walks do that better. Of the dances only a few, the calmest first. Returns how many."""
    dreamer = Dreamer(root, threads)
    dreamer.close()
    mind, tried, rows = dreamer.mind, dreamer.mind.tried, []
    mind.belief = None
    found = [(k, e) for k, e in mind.elites.items() if e.saved and not EFFECTS[k[0]].travels]
    shares, values = mind.shares([(EFFECTS[k[0]], e.idea) for k, e in found], FINAL_WORLDS)
    held = [(key, e, share, value) for (key, e), share, value in zip(found, shares, values) if _good(key, share, value)]
    for key, e, share, value in [h for h in held if h[0][0] != "dance"] + _few([h for h in held if h[0][0] == "dance"]):
        effect, says = EFFECTS[key[0]], does(key, e.idea)
        rows.append({"effect": key[0], "step": key[1], "value": round(value, 1), "quality": round(e.quality, 2),
                     "share": round(share, 3), "from": e.idea.origin,
                     "move": mind.move_of(e.idea, called(*key), effect, says[0].upper() + says[1:])})
    rows.sort(key=lambda r: ([*EFFECTS].index(r["effect"]), r["step"]))
    made = time.strftime("%Y-%m-%d %H:%M")
    out.write_text(f'{{"made": "{made}", "tried": {tried}, "stand": {dreamer.counts_on["stand"]}, '
                   f'"simulator": "{dreamer.simulator}", "dreams": [\n'
                   + ",\n".join(map(json.dumps, rows)) + "\n]}\n")
    return len(rows)


def _few(dances: list[tuple]) -> list[tuple]:
    """Six at most, so that he has room for his own: from the calmest to the liveliest, and of those that are about as lively
    the one that holds up best. They get new numbers."""
    ranked = sorted(dances, key=lambda h: h[1].quality)
    parts = [[ranked[i] for i in part] for part in np.array_split(np.arange(len(ranked)), dance.DANCES - 2) if len(part)]
    return [(("dance", n), *max(part, key=lambda h: h[2])[1:]) for n, part in enumerate(parts, 1)]


def cpu_celsius() -> float:
    """0 where nobody measures it."""
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        return 0.0


def cooling(worked: float) -> float:
    """The rest that a warm computer needs after so many seconds of thinking: as long again half way to HOT_C."""
    warm = min(0.9, max(0.0, (cpu_celsius() - COOL_C) / (HOT_C - COOL_C)))
    return worked * warm / (1 - warm)


def lowest_priority() -> None:
    """This thread, and the simulation threads it starts, get only the time that nobody else wants."""
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    try:
        os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    except (AttributeError, OSError):
        pass
