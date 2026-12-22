"""Measure on Tony what the simulator has to guess: does he stay up with his motors off, how stiff do his servos hold,
how much do the gears rub, and how far off balance does he stand?

    uv run python tools/measure_body.py        # about a minute: stand, knee_bends, rest, stand

A servo gives way a little under load. `knee_bends` stops at three depths on the way down and again on the way up. The
gears rub against every motion, so a joint is off by (load + rubbing) / stiffness on the way down and by
(load - rubbing) / stiffness on the way up. The load is what the simulated body has to hold in the measured pose.

Everything goes through tonyd and its guards. Results: ~/.local/share/tonypi/trials/<time>-body.json and a few lines
here. It works on the simulated body too (tonyd --sim, same TONYPI_RUN_DIR); that is how it was tested.
"""

from __future__ import annotations

import json
import sys
import threading
import time

import numpy as np
from try_moves import Over, ready

from tonypi.core.feed import UNKNOWN, BodyFeed
from tonypi.lab.calibration import Calibration
from tonypi.lab.joints import JOINTS
from tonypi.lab.physics import SIDS, Physics, Variant
from tonypi.lab.robot import robot_lock
from tonypi.lab.sim import model_path
from tonypi.tonyd.client import TonydClient, TonydError
from tonypi.tonyd.studio import USER_DIR

LIMP_S = 10.0  # watched this long with the motors off
PAUSE_S, LOOK_S = 1.4, 1.3  # told the same pose for this long = a pause; its end counts, one slow sway of his body
BENDING = ("ankle_pitch", "knee", "hip_pitch")


class Recorder:
    """Every body sample (100 a second) while something happens."""

    def __enter__(self) -> list:
        self.rows, self._on = [], True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self.rows

    def _run(self) -> None:
        for s in BodyFeed().stream(timeout=5):
            if not self._on:
                return
            self.rows.append(s)

    def __exit__(self, *_) -> None:
        self._on = False
        self._thread.join(1)


def act(tonyd: TonydClient, move: str) -> list:
    """Make the move; its body samples."""
    ready(tonyd)
    with Recorder() as rows:
        job = tonyd.call("act", timeout=65, move=move, wait=True, wait_s=60, label="measure")["job"]
    if job["state"] != "done":
        raise Over(f"{move}: {job.get('error') or job['state']}")
    return rows


def lean(up) -> dict:
    """Degrees he leans forward and to the left (IMU axes: x down, y right, z backward)."""
    return {"forward": round(float(np.degrees(np.arctan2(up[2], -up[0]))), 1),
            "left": round(float(np.degrees(np.arctan2(up[1], -up[0]))), 1)}


def degrees(cal: Calibration, counts) -> np.ndarray:
    return np.array([np.nan if c == UNKNOWN else cal.to_deg(i + 1, c) for i, c in enumerate(counts)])


def limp(cal: Calibration) -> dict:
    """Wait until the motors are off, then see whether he stays where he is."""
    feed, end = BodyFeed(), time.monotonic() + 6
    while not feed.latest().limp:
        if time.monotonic() > end:
            raise Over("the motors stay on")
        time.sleep(0.05)
    before = feed.latest()
    time.sleep(LIMP_S)
    after = feed.latest()
    moved = np.abs(degrees(cal, after.joints) - degrees(cal, before.joints))
    worst = int(np.nanargmax(moved))
    return {"stays_up": after.tilt < 20, "lean_before": lean(before.up), "lean_after": lean(after.up),
            "most_moved": JOINTS[worst + 1].name, "moved_deg": round(float(moved[worst]), 1)}


def pauses(rows: list, cal: Calibration) -> list[dict]:
    """Every depth he stopped at: joints as told and as measured, and from which side they came."""
    out, start = [], 0
    for n in range(1, len(rows) + 1):
        if n < len(rows) and rows[n].goals == rows[start].goals:
            continue
        held, start = rows[start:n], n
        if held[-1].mono - held[0].mono < PAUSE_S or UNKNOWN in held[0].goals:
            continue
        late = [s for s in held if s.mono > held[-1].mono - LOOK_S]
        told = degrees(cal, held[0].goals)
        out.append({"told": told, "is": np.mean([degrees(cal, s.joints) for s in late], 0),
                    "up": np.mean([s.up for s in late], 0),
                    "sways_deg": round(float(np.ptp([s.tilt for s in late])), 1),
                    "came": np.sign(told - out[-1]["told"]) if out else np.zeros(16)})
    return out


def loads(physics: Physics, joints_deg: np.ndarray, up) -> np.ndarray:
    """Torque (N m) each joint has to hold in this pose on both feet, with "down" where his balance sensor feels it."""
    stiff = Variant(stiffness=10.0)
    model, mj = physics.variant(stiff), physics.mj
    down, d = np.array([up[1], -up[2], up[0]]), mj.MjData(model)  # board axes -> torso axes
    physics.place(d, np.radians(joints_deg), up=-down, model=model)
    for _ in range(4):  # his soles find the floor, he turns a little with them, and so does "down"
        model.opt.gravity[:] = 9.81 * d.xmat[physics.torso].reshape(3, 3) @ down
        for _ in range(round(0.4 / physics.dt)):
            mj.mj_step(model, d)
    return d.actuator_force[physics.act].copy()


def stiffness(stops: list[dict], torques: list[np.ndarray], part: str) -> dict | None:
    """One line through all pauses of a pair of joints: error = (load + rubbing * side it came from) / stiffness."""
    columns = [SIDS.index(s) for s in SIDS if JOINTS[s].name.endswith(part)]
    rows = [(t[c], p["came"][c], np.radians(p["told"][c] - p["is"][c]))
            for p, t in zip(stops, torques) for c in columns if p["came"][c]]
    if len(rows) < 4:
        return None
    a = np.array(rows)
    (per_load, per_side), *_ = np.linalg.lstsq(a[:, :2], a[:, 2], rcond=None)
    off = a[:, 2] - a[:, :2] @ (per_load, per_side)
    if per_load <= 0:
        return None
    return {"n_m_per_rad": round(1 / per_load, 1), "rubbing_n_m": round(per_side / per_load, 3),
            "load_n_m": [round(float(np.abs(a[:, 0]).min()), 2), round(float(np.abs(a[:, 0]).max()), 2)],
            "error_deg": round(float(np.degrees(np.abs(a[:, 2]).max())), 2),
            "unexplained_deg": round(float(np.degrees(np.sqrt(np.mean(off ** 2)))), 2)}


def main() -> int:
    tonyd, cal, physics = TonydClient(), Calibration.load(), Physics(model_path(), threads=1)
    out: dict = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "calibration": cal.digest()}
    path = USER_DIR / "trials" / time.strftime("%Y%m%d-%H%M%S-body.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with robot_lock():
            stand = act(tonyd, "stand")
            out |= {"battery_mv": stand[-1].battery_mv, "stand": lean(stand[-1].up), "stand_limp": limp(cal)}
            stops = pauses(act(tonyd, "knee_bends"), cal)
            act(tonyd, "rest")
            out["rest_limp"] = limp(cal)
            act(tonyd, "stand")
    except (Over, TonydError) as e:
        out["ended"] = str(e)
    else:
        torques = [loads(physics, p["is"], p["up"]) for p in stops]
        out["servos"] = {part: stiffness(stops, torques, part) for part in BENDING}
        out["pauses"] = [{"lean": lean(p["up"]), "sways_deg": p["sways_deg"],
                          **{k: p[k].round(2).tolist() for k in ("told", "is")},
                          "load_n_m": t.round(3).tolist()} for p, t in zip(stops, torques)]
        out["model"] = {"n_m_per_rad": float(physics.model.actuator_gainprm[physics.act[SIDS.index(3)], 0])}
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "pauses"}, indent=1))
    print(path)
    return 1 if "ended" in out else 0


if __name__ == "__main__":
    sys.exit(main())
