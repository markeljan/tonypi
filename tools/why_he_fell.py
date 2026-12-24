#!/usr/bin/env python3
"""Why did he fall? A recording that his lab kept of a real move (lab/recorder.py), and the same servo frames played in
many simulated Tonys: which of them lean and tip over the way he did.

    .venv/bin/python tools/why_he_fell.py              # his last fall
    .venv/bin/python tools/why_he_fell.py turn_left    # the last recording of a move, whether he fell or not
    .venv/bin/python tools/why_he_fell.py FILE ...     # these recordings
    .venv/bin/python tools/why_he_fell.py --short      # without the course of it

It moves nothing and changes nothing. A fall is over soon and has more than one explanation; a move in which he nearly
fell says more, and only a turn on the spot says how much the floor grips his soles: they slide in it. What it says
about his weight, his floor or his ankles belongs into the simulator (lab/worlds.py, motion/body_model.py) once several
recordings say the same.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from tonypi.core.feed import UNKNOWN
from tonypi.core.files import kept
from tonypi.core.paths import user_dir
from tonypi.lab import worlds
from tonypi.lab.calibration import Calibration
from tonypi.lab.feel import BOARD
from tonypi.lab.joints import JOINTS
from tonypi.lab.moves import standing
from tonypi.lab.physics import SIDS, Physics, Program, Variant
from tonypi.lab.recorder import read
from tonypi.lab.sim import model_path, radians

LOST_DEG = 30.0  # from here on nothing saves him, and the course is compared no further
FRAME_S = 0.05  # a walk and a balanced move tell the servos anew so often
LATE_S = 0.02  # the servos and their readings
WIDER = 1.6  # the worlds differ so much more than the ones in which moves are checked
ROUNDS = 6
LEAN_SD, JOINT_SD, TURN_SD = 1.5, 2.0, 4.0  # degrees that a right world may be off
GRIP = (0.5, 3.0)  # how much the floor grips, spread and most: unlike his joints nobody has measured it
SLOPE = [(0.0, worlds.SLOPE_DEG)] * 2  # typical and spread, like worlds.FIELDS
LEGS = [i for i, s in enumerate(SIDS) if any(part in JOINTS[s].name for part in ("hip", "knee", "ankle"))]


def leans(up: np.ndarray) -> np.ndarray:
    """[..., 2] degrees forward and to his right, from which way is up in the axes of the board (down, right, back)."""
    return np.degrees(np.stack([np.arctan2(up[..., 2], -up[..., 0]), np.arctan2(-up[..., 1], -up[..., 0])], -1))


def where(lean) -> str:
    """In words, for a lean of (forward, right) degrees."""
    ahead, right = lean
    words = [w for much, w in ((abs(ahead), "forward" if ahead > 0 else "back"),
                               (abs(right), "to his right" if right > 0 else "to his left"))
             if much > 0.4 * max(abs(ahead), abs(right))]
    return " and ".join(words)


def told(rows: np.ndarray, about: dict, angles, dt: float) -> tuple[float, Program] | None:
    """When the move began, and what the servos were told as a program for the simulator. None when nobody had told him
    to move."""
    parts = [e for e in about["told"] if e["topic"] == "moving"]
    if not parts:
        return None
    began, frames = float(parts[0]["mono"]), []  # (seconds since then, where each servo is told to be)
    was = rows[max(0, np.searchsorted(rows["mono"], began) - 1)]
    now = np.where(was["goals"] == UNKNOWN, was["joints"], was["goals"]).astype(float)
    over = next((e["mono"] for e in reversed(about["told"]) if e["topic"] == "moved"), np.inf)
    for part, until in zip(parts, [*(e["mono"] for e in parts[1:]), over]):
        if part.get("frames") and not part.get("balance"):
            end = part["mono"] - began
            for ms, to in part["frames"]:
                now, end = now.copy(), end + ms / 1000
                now[[int(s) - 1 for s in to]] = list(to.values())
                frames.append((end, now))
        else:  # he steers it himself: what he told his servos is in the samples
            some = rows[(rows["mono"] > part["mono"]) & (rows["mono"] < until) & (rows["goals"] != UNKNOWN).all(1)]
            for i in np.flatnonzero(np.diff(some["goals"].astype(int), axis=0).any(1)) + 1:
                now = some["goals"][i].astype(float)
                frames.append((float(some["mono"][i]) - began + FRAME_S, now))
    if not frames:
        return None
    ends = np.round(np.array([t for t, _ in frames]) / dt).astype(int)
    ends = np.maximum.accumulate(np.maximum(ends, 1) - np.arange(len(ends))) + np.arange(len(ends))  # each one later
    return began, Program(ends, np.array([angles(c) for _, c in frames]))


def world(row) -> Variant:
    """The properties of lab/worlds.py, and the slope of the floor to the left and to the back."""
    return replace(worlds.variant(row[:-2]), slope=(row[-2], row[-1]))


def weight(p: Physics, here: Variant) -> np.ndarray:
    """Where his weight presses on the floor when he stands in that world, mm ahead of the axes of his ankles and to his
    right. Whatever moves it counts: heavy cables, ankles that are off, joints that give way, a floor that slopes."""
    model = p.variant(here)
    data = p.mj.MjData(model)
    data.qpos[:] = p.settle(radians(standing()), [here], [model])[0][p.q0:p.v0]
    p.mj.mj_kinematics(model, data)
    p.mj.mj_comPos(model, data)
    at, pull = data.subtree_com[1], model.opt.gravity
    at = at - pull * (at[2] / pull[2]) - (data.body("l_ankle_roll").xpos + data.body("r_ankle_roll").xpos) / 2
    return -1000 * at[1::-1]


def apart(p: Physics, program: Program, real: dict, many: list[Variant]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[world, moment] how many degrees he leans differently there than he really did, [world, moment, 10] how far each
    joint of his legs is from where it was, and [world, moment] how much further he has turned there, + = left. He
    begins as he really stood, with his joints where they were and leaning as he leaned: his motors may have been off
    until then."""
    models = [p.variant(w) for w in many]
    starts = p.settle(real["start"], many, models, real["up"], seconds=0.05)
    trace = p.run(starts, [program] * len(many), many, models, settle_s=1.0)
    step = lambda t: np.clip((t / p.dt).astype(int), 0, trace.tilt.shape[1] - 1)  # noqa: E731
    lean = np.nan_to_num(leans(trace.up[:, step(real["t"] - LATE_S)]), nan=90.0) - real["lean"]
    joints = np.degrees(trace.joints[:, step(real["seen"]), np.arange(16)] - real["joints"])
    turned = np.nan_to_num(trace.yaw()[:, step(real["t"] - LATE_S)], nan=90.0) - real["turned"]
    return np.hypot(lean[..., 0], lean[..., 1]), np.nan_to_num(np.abs(joints[..., LEGS])), turned


def explain(p: Physics, program: Program, real: dict, n: int, rounds: int = ROUNDS) -> tuple[Variant, np.ndarray]:
    """The world in which the same servo frames go most like the real move, and how many mm further ahead and to his
    right his weight seems to be in it. Every round tries n worlds and goes on from the best of them."""
    rng = np.random.default_rng(1)
    typical, spread = np.array([*worlds.FIELDS.values(), *SLOPE]).T
    low, high = np.r_[worlds.LOW, -5, -5], np.r_[worlds.HIGH, 5, 5]
    grip = list(worlds.FIELDS).index("friction")
    spread[grip], high[grip] = GRIP
    mean, sd = typical, WIDER * spread
    for _ in range(rounds):
        facts = np.clip(mean + sd * rng.standard_normal((n, len(mean))), low, high)
        far, bent, turned = apart(p, program, real, [world(row) for row in facts])
        cost = ((np.minimum(far, 10) / LEAN_SD) ** 2).mean(1) + ((np.minimum(bent, 10) / JOINT_SD) ** 2).mean((1, 2))
        cost += (np.clip(turned / TURN_SD, -5, 5) ** 2).mean(1)
        unlikely = (((facts - typical) / (WIDER * spread)) ** 2).sum(1)
        best = np.argsort(cost + 0.05 * unlikely)[:max(4, n // 8)]
        mean, sd = facts[best].mean(0), 0.3 * sd + 0.7 * facts[best].std(0)
    usual, _, usually_turned = apart(p, program, real, [world(typical)])
    print(f"   On average he leaned {far[best].mean():.1f} degrees differently from the simulated Tonys that are most "
          f"like him, and {usual.mean():.1f} from the usual one. In the end he had turned {real['turned'][-1]:+.0f} "
          f"degrees, they {real['turned'][-1] + turned[best, -1].mean():+.0f}, and the usual one "
          f"{real['turned'][-1] + usually_turned[0, -1]:+.0f}. What is different with them:")
    for name, m, sure, t, was in zip([*worlds.FIELDS, "floor to left", "floor to back"], mean, facts[best].std(0),
                                     typical, spread):
        print(f"      {name:14s} {m:6.2f} give or take {sure:.2f}   usually {t:.2f}, spread {was:.2f}"
              f"{'   <--' if abs(m - t) > was else ''}")
    usually = weight(p, world(typical))
    further = typical + 10.0 * (np.arange(len(typical)) == list(worlds.FIELDS).index("ahead"))
    gives_way = (weight(p, world(further)) - usually)[0] / 10  # and adds to it: he presses further ahead by so much
    more = (weight(p, world(mean)) - usually) / [gives_way, 1]
    print(f"   All together he stood as if his weight were {abs(more[0]):.0f} mm further "
          f"{'ahead' if more[0] > 0 else 'back'} and {abs(more[1]):.0f} mm further to his "
          f"{'right' if more[1] > 0 else 'left'} than the moves are made for")
    return world(mean), more


def look(path: Path, p: Physics, angles, n: int, short: bool = False) -> None:
    rows, about = read(path)
    print(f"\n{path.name}: job {about['job']}, {about['move']}, {'he fell' if about['fell'] else 'he did not fall'}; "
          f"battery {rows['battery_mv'][0] / 1000:.2f} V, warmest servo {rows['temps'].max()} C")
    got = told(rows, about, angles, p.dt)
    if got is None:
        return print("   Nobody had told his servos to move: he was pushed or carried, or he fell from standing.")
    began, program = got
    t, lean = rows["mono"] - began, leans(rows["up"].astype(float))
    lost = np.flatnonzero((t > 0) & (rows["tilt"] > LOST_DEG))
    last = lost[0] if len(lost) else np.searchsorted(t, program.ends[-1] * p.dt + 1.0) - 1
    fell_at = float(t[last]) if len(lost) else None
    known = (rows["joints"] != UNKNOWN) & (rows["goals"] != UNKNOWN)
    lag = np.where(known, [angles(r) for r in rows["goals"]], np.nan) - np.array([angles(r) for r in rows["joints"]])
    if not short:
        print("   seconds  forward  to right  turned  farthest joint from its goal")
    for s in np.arange(-0.2, t[last] + 0.1, 0.1) if not short else ():
        i = min(np.searchsorted(t, s), last)
        j = int(np.nanargmax(np.abs(lag[i]))) if np.isfinite(lag[i]).any() else 0
        print(f"   {t[i]:6.2f}  {lean[i, 0]:7.1f}  {lean[i, 1]:8.1f}  {rows['heading'][i] - rows['heading'][0]:+6.1f}  "
              f"{JOINTS[SIDS[j]].name} {np.degrees(lag[i, j]):+.1f}")
        if i == last:
            break
    if fell_at is not None:
        print(f"   {LOST_DEG:.0f} degrees {where(lean[last])} after {fell_at:.2f} s")
    some = (t > 0) & (np.arange(len(t)) <= last)
    if some.sum() > 10:
        was = rows[max(0, np.searchsorted(t, 0.0) - 1)]
        joints = np.where(known[some], [angles(r) for r in rows["joints"][some]], np.nan)
        real = {"start": angles(was["joints"]), "up": BOARD.T @ was["up"], "t": t[some], "lean": lean[some],
                "seen": t[some, None] - rows["joint_age"][some] - LATE_S / 2, "joints": joints,
                "turned": rows["heading"][some] - was["heading"]}
        explain(p, program, real, n)


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", nargs="*", help="recordings, or the name of a move")
    a.add_argument("--worlds", type=int, default=96, help="so many at once")
    a.add_argument("--short", action="store_true", help="without the course of it")
    a.add_argument("--folder", type=Path, default=user_dir() / "recordings")
    args = a.parse_args()
    paths = []
    for what in args.what or ["-fell"]:
        found = [Path(what)] if what.endswith(".npz") else sorted(args.folder.glob(f"*-{what.strip('-')}*.npz"))
        if not found:
            print(f"There is no recording of {what.strip('-')} in {args.folder}")
            return 1
        paths.append(found[-1])
    os.nice(5)  # tonyd comes first
    cal, trim = Calibration.load(), (kept(user_dir() / "calibration.json") or {}).get("trim") or {}
    off = np.array([float(trim.get(str(s), 0)) for s in SIDS])
    angles = lambda counts: np.radians([cal.to_deg(s, c) for s, c in zip(SIDS, counts + off)])  # noqa: E731
    p = Physics(model_path())
    for path in paths:
        look(path, p, angles, args.worlds, args.short)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
