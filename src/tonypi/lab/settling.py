"""Measure get-up rocking in MuJoCo. Run with one or more directories of get-up files.

    uv run python -m tonypi.lab.settling data/moves /tmp/candidate/data/moves

All versions rise from the same saved states, including the velocity and the carpet under each foot.
This diagnostic never writes verification records. Run tonypi-lab check separately for each full sequence.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from tonypi.motion.library import REPO_DATA_DIR

from . import check, gate
from .calibration import Calibration
from .moves import MoveError, compile_move, read_file, steering
from .physics import SIDS, Trace
from .sim import World
from .worlds import sample

RISE = {"lie_down_front": "front", "lie_down": "back", "kneel": "kneeling", "sit_down": "sitting", "push_ups": "front"}


def rocking(trace: Trace, start: int) -> np.ndarray:
    """Worst sole's pitch range in degrees from first upright, last command and 400 ms later [run, 3].

    The vertical component of the sole's long unit axis is the sine of its pitch. Measure each foot
    separately so opposite excursions cannot cancel. A seated torso can already be upright before balance.
    """
    pitch = np.degrees(np.arcsin(np.clip(np.stack([trace[s + "_y"][..., 2] for s in "lr"], axis=-1), -1, 1)))
    result = np.full((len(trace.programs), 3), np.nan)
    for i, (program, tilt) in enumerate(zip(trace.programs, trace.tilt)):
        up = np.flatnonzero(tilt[start:] <= gate.END_TILT_DEG)
        if len(up):
            end = program.ends[-1] - 1
            for j, at in enumerate((start + up[0], end, end + round(0.4 / trace.p.dt))):
                result[i, j] = np.ptp(pitch[i, at:], axis=0).max()
    return result


def _run(world, down, valid, move, cal, seed):
    stood, swing = np.zeros(len(valid), bool), np.full((len(valid), 3), np.nan)
    groups = {}
    joints = np.degrees(down.joints[:, -1])
    for i, row in enumerate(valid):
        c = compile_move(move, cal, dict(zip(SIDS, map(float, joints[row]))))
        if c["errors"]:
            raise MoveError("; ".join(c["errors"][:3]))
        k, rest = steering(c)
        if rest is None:
            raise MoveError("expected a balanced get-up")
        # The compiler may lengthen a frame to reach it safely from an unusual pose.
        ms = sum(f["ms"] for f in c["frames_deg"][:k])
        groups.setdefault(ms, []).append((i, row, c))
    for ms, group in groups.items():
        idx, rows, compiled = zip(*group)
        trace = world.play(down.end[list(rows)], compiled, [down.worlds[i] for i in rows],
                           [down.models[i] for i in rows], seed=seed, settle_s=1.5)
        stood[list(idx)] = [gate.passes(c, r) for c, r in zip(compiled, world.judged(trace))]
        swing[list(idx)] = rocking(trace, round(ms / 1000 / world.physics.dt))
    return stood, swing


def compare(world: World, folders: list[Path], setup: str, soft: float, n: int = 20, seed: int = 29,
            cal: Calibration | None = None) -> dict:
    """Use the first directory's way down. Report every failure, compare swing on common successes only."""
    cal = cal or Calibration()
    parts = check.parts(folders[0] / f"{setup}.json")
    down = [check.joined(parts, cal, q) for q in check._starts(n, seed)]
    worlds = [replace(w, soft=soft) for w in sample(n, seed)]
    trace = world.run(down, worlds, seed=seed)
    valid = [i for i, (c, r) in enumerate(zip(down, world.judged(trace))) if gate.passes(c, r)]
    name = f"get_up_{RISE[setup]}"
    runs = [_run(world, trace, valid, read_file(d / f"{name}.json")["move"], cal, seed) for d in folders]
    paired = np.logical_and.reduce([ok & np.isfinite(a).all(1) for ok, a in runs])
    results = []
    for ok, a in runs:
        row = {"stood": int(ok.sum())}
        if paired.any():
            row.update(zip(("swing_deg", "end_deg", "after_400ms_deg"), a[paired].mean(0).round(2).tolist()))
            row["swing_sd_deg"] = round(float(a[paired, 0].std()), 2)
        results.append(row)
    return {"setup": setup, "move": name, "soft_mm": soft, "worlds": n, "starts": len(valid),
            "paired": int(paired.sum()), "runs": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="*", default=[REPO_DATA_DIR / "moves"])
    parser.add_argument("--worlds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    world = World()
    cal = Calibration.load(args.calibration) if args.calibration else Calibration()
    for soft in (0.9, 1.4, 0.0):
        for setup in RISE:
            print(json.dumps(compare(world, args.folders, setup, soft, args.worlds, args.seed, cal)), flush=True)
