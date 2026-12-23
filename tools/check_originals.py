#!/usr/bin/env python3
"""Play Hiwonder's 116 original moves in the lab's random worlds and write down how many end on his feet.

    uv run python tools/check_originals.py            # all of them, about a minute; writes data/original_moves.json
    uv run python tools/check_originals.py chest bow  # just these, only shown

Each one begins in Hiwonder's own stand, the two get-ups on the floor, and ends in it. The robot is not needed.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from tonypi.lab.calibration import Calibration
from tonypi.lab.physics import LYING, SIDS, Physics, Program
from tonypi.lab.sim import model_path
from tonypi.lab.worlds import sample
from tonypi.motion.library import ORIGINAL_DIR, REPO_DATA_DIR

WORLDS, ON_HIS_FEET_DEG = 24, 30
FROM_THE_FLOOR = {"stand_up_front": "face_down", "stand_up_back": "on_back"}
OUT = REPO_DATA_DIR / "original_moves.json"


def frames(name: str) -> list[dict]:
    cal = Calibration()
    return [{"ms": f["ms"], "pose": {s: cal.to_deg(s, f["pos"][str(s)]) for s in SIDS}}
            for f in json.loads((ORIGINAL_DIR / f"{name}.json").read_text())["frames"]]


def play(physics: Physics, name: str) -> dict:
    stand, move, worlds = frames("stand_slow"), frames(name), sample(WORLDS, 0)
    models = [physics.variant(w) for w in worlds]
    up = LYING.get(FROM_THE_FLOOR.get(name))
    starts = physics.settle(np.radians([stand[-1]["pose"][s] for s in SIDS]), worlds, models, up=up, seconds=0.8)
    trace = physics.run(starts, [Program.of(move + stand, physics.dt)] * WORLDS, worlds, models)
    m = trace.measures()
    mid = lambda key, scale: round(scale * float(np.median(m[key])))  # noqa: E731
    return {"stays_up": f"{int((m['end_tilt_deg'] < ON_HIS_FEET_DEG).sum())}/{WORLDS}",
            "seconds": round(sum(f["ms"] for f in move) / 1000, 1), "tilt_deg": mid("max_tilt_deg", 1),
            "forward_mm": mid("forward_m", 1000), "left_mm": mid("left_m", 1000), "turn_deg": mid("yaw_deg", 1)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*")
    args = p.parse_args()
    names = args.names or sorted(f.stem for f in ORIGINAL_DIR.glob("*.json"))
    physics, rows = Physics(model_path()), {}
    for name in names:
        rows[name] = play(physics, name)
        print(f"{name:28}", rows[name], flush=True)
    if not args.names:
        OUT.write_text("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in rows.items()) + "\n}\n")


if __name__ == "__main__":
    main()
