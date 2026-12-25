"""Is his weight over the middle of his soles? He leans in small steps, feels how the carpet gives way, and can put his
hips where they belong.

    uv run python tools/find_middle.py             # a minute: rock back and forth on his feet, further each time
    uv run python tools/find_middle.py --write     # and correct it: his hips go back (or forward) in every move
    uv run python tools/find_middle.py --forget    # take the correction back

Something heavy in front, a cable that pulls, a joint that is a little off: each brings his weight closer to the edge of
his soles, in every move he makes. In the simulator his moves do not mind a centimetre. With one and a half every third
turn ends on the floor. That is, away from where the simulator's body has his weight (motion/body_model.py, `FRONT_MM`).

A carpet gives way under his soles. While his weight is near the middle they tip by 0.2 degrees for every degree that he
leans, and near an edge by 0.6. So he stops at a few angles, and the simulator says with which weight, on which carpet,
the same body, going through the same poses, would tip like that. A floor that slopes or a balance sensor that is off
adds the same to every stop, so neither can fool him. He goes further only while he would still stand in every world
that fits what he felt so far, and ends as soon as the answer is good enough.

The correction turns his ankles and his hips against each other: his torso stays upright, so everything that balances by
the sensor goes on as before. It is stored as the zeros of these four joints in the Motion Lab's calibration
(~/.local/share/tonypi/lab/calibration.json), and only there. Needs tonyd and tonypi-lab, on the robot or simulated.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time

import numpy as np
from measure_body import LOOK_S, lean, pauses
from tape import Tape
from try_moves import Over, ready

from tonypi.core.client import BodyError, LabClient
from tonypi.lab.calibration import DEFAULT_ZERO, Calibration
from tonypi.lab.moves import standing
from tonypi.lab.physics import SIDS, Physics, Program, Variant
from tonypi.lab.sim import model_path
from tonypi.tonyd.client import TonydClient, TonydError
from tonypi.tonyd.studio import USER_DIR

ROCKS = (2, 3.5, 5, 6.5, 8)  # degrees at both ankles, back and then forward
MS_PER_DEG, STOP_MS, TILT_DEG = 200, 1700, 12  # the lab says no when he would lean further than this
AHEAD_MM, SOFT_MM = np.arange(-21, 22, 3.0), (0.1, 0.25, 0.4, 0.55, 0.7, 0.9, 1.1)  # what may be: weight, carpet
AHEAD, SOFT, ALWAYS_DEG = (0, 8), (0.5, 0.25), 1.4  # before he felt anything: typical, spread; floor and sensor
FELT_DEG = 0.2  # so well are the sensor and six joints known at a stop
LEANS_DEG, RISK = 9.0, 0.03  # a step is safe when he leans less than this in all but so few of the worlds that fit
UNLIKELY = 1e-4  # worlds with a smaller share are not looked at again
GOOD_MM = 2.5  # good enough
MM_PER_DEG = 1.4  # his weight goes so far back when his ankles and hips turn by one degree
MOST_DEG, ENOUGH_MM, SURE = 8.0, 3.0, 1.5  # the largest correction; what is not worth one; how many errors it takes
HIPS = {2: 1, 10: 1, 4: -1, 12: -1}  # ankles and hips against each other


def bend(joints_deg: np.ndarray) -> np.ndarray:
    """How far his joints alone lean him forward (degrees), the mean of both legs."""
    legs = [SIDS.index(s) for s in (2, 3, 4, 10, 11, 12)]
    return -joints_deg[..., legs].sum(-1) / 2


def stops(offsets: list[float], cal: Calibration, folder) -> list[dict]:
    """Lean to these angles one after the other: his joints and his lean at each stop, his stand among them. Empty when
    the lab says that he would not stand."""
    stand, name, frames, at = standing(), f"rock_{max(map(abs, offsets)):.0f}", [], 0.0
    for deg in (0.0, *offsets, 0.0):
        frames.append({"ms": max(400, abs(deg - at) * MS_PER_DEG), "hold_ms": STOP_MS,
                       "pose": {str(s): stand[s] + deg for s in (2, 10)}})
        at = deg
    with Tape() as tape:
        got = LabClient().try_move({"name": name, "description": "lean in small steps to feel where his weight is",
                                    "limits": {"max_tilt_deg": TILT_DEG}, "keyframes": frames}, run=True)
    if not got["executed"]:
        print(f"the lab says no to {name}: {got['simulation']['verdict']}", flush=True)
        return []
    tape.save(folder / f"{name}.npz")
    if got["body"]["job"]["state"] != "done":
        raise Over(f"{name}: {got['body']['job'].get('error') or got['body']['job']['state']}")
    return pauses(tape.body.view(np.recarray), cal)


def tips(physics: Physics, poses_deg: np.ndarray, asked: np.ndarray,
         ahead_mm=AHEAD_MM, soft_mm=SOFT_MM) -> np.ndarray:
    """[ahead, soft, stop] degrees that his soles tip forward when he goes from one of these poses to the next and stops
    at each, with his weight so far ahead and on a carpet he sinks into so far. Only in the worlds that are `asked`
    [ahead, soft]. nan = not asked, or he has fallen."""
    m, mj, dt = physics.model, physics.mj, physics.dt
    torso, models, worlds = int(np.argmax(m.body_mass)), [], []
    for ahead, wanted in zip(ahead_mm, asked):
        base = copy.copy(m)
        base.body_ipos[torso][1] -= ahead / 1000 * m.body_mass.sum() / m.body_mass[torso]  # he faces -y
        mj.mj_setConst(base, mj.MjData(base))
        for soft in np.array(soft_mm)[wanted]:
            worlds.append(Variant(stiffness=10.0, soft=float(soft)))
            models.append(physics.variant(worlds[-1], base))
    went = np.abs(np.diff(poses_deg[:, SIDS.index(2)], prepend=poses_deg[0, SIDS.index(2)]))
    ms = np.stack([np.maximum(400, went * MS_PER_DEG), np.full(len(went), STOP_MS)], 1).ravel()
    ends, goals = np.round(np.cumsum(ms) / 1000 / dt).astype(int), np.radians(np.repeat(poses_deg, 2, 0))
    begin = physics.settle(goals[0], worlds, models, seconds=1.0)
    trace = physics.run(begin, [Program(ends, goals)] * len(worlds), worlds, models, settle_s=0)
    up, tip = trace.up, -bend(np.degrees(trace.joints))
    tip += np.degrees(np.arctan2(up[..., 2], -up[..., 0]))
    tip[np.maximum.accumulate(trace.tilt > 30, 1)] = np.nan
    look, out = round(LOOK_S / dt), np.full((*asked.shape, len(poses_deg)), np.nan)
    out[asked] = np.stack([tip[:, end - look:end].mean(1) for end in ends[1::2]], -1)
    return out


def before() -> np.ndarray:
    """[ahead, soft] minus twice the logarithm of how likely each world is when he has not felt anything yet."""
    return (((AHEAD_MM - AHEAD[0]) / AHEAD[1]) ** 2)[:, None] + ((np.array(SOFT_MM) - SOFT[0]) / SOFT[1]) ** 2


def find(felt_deg: np.ndarray, tips_deg: np.ndarray) -> tuple[dict, np.ndarray]:
    """The weight and the carpet that explain best how his soles tipped at each stop, with something unknown added to
    all of them alike. And how likely every world is."""
    off = np.nan_to_num(tips_deg, nan=99.0) - felt_deg
    always = np.median(off, -1, keepdims=True)
    miss = np.minimum(np.abs(off - always), 10)
    best = np.unravel_index((miss ** 2).sum(-1).argmin(), miss.shape[:2])
    unexplained = float(np.sqrt((miss[best] ** 2).mean()))
    chi = ((miss / max(FELT_DEG, unexplained)) ** 2).sum(-1) + (always[..., 0] / ALWAYS_DEG) ** 2 + before()
    likely = np.exp((chi.min() - chi) / 2)
    likely /= likely.sum()
    ahead, soft = likely.sum(1) @ AHEAD_MM, likely.sum(0) @ np.array(SOFT_MM)
    spread = np.sqrt(likely.sum(1) @ (AHEAD_MM - ahead) ** 2 + 1)
    return {"ahead_mm": round(float(ahead), 1), "give_or_take_mm": round(float(spread), 1),
            "soft_mm": round(float(soft), 2), "slope_and_sensor_deg": round(float(-always[best][0]), 1),
            "unexplained_deg": round(unexplained, 2)}, likely


def safe(physics: Physics, likely: np.ndarray, stand_deg: np.ndarray, deg: float) -> bool:
    """Whether he would stand, not leaning far, with his ankles turned by so much, in all worlds that are likely."""
    pose = stand_deg + deg * np.isin(SIDS, (2, 10))
    leans = tips(physics, np.stack([stand_deg, pose]), likely > UNLIKELY * likely.sum())[..., 1] + bend(pose)
    return bool(likely[~(np.abs(leans) < LEANS_DEG)].sum() <= RISK * likely.sum())


def put_hips_back(cal: Calibration, deg: float) -> None:
    """Every move from now on with his hips so many degrees further back, his torso as upright as before."""
    for sid, way in HIPS.items():
        cal.set_joint(sid, zero=cal.to_pulse(sid, way * deg))


def hips_back(cal: Calibration) -> float:
    """The correction that is in the calibration now, in degrees."""
    was = {sid: Calibration().to_deg(sid, cal.joint(sid)["zero"]) * way for sid, way in HIPS.items()}
    return round(sum(was.values()) / len(was), 1)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--write", action="store_true")
    p.add_argument("--forget", action="store_true")
    args = p.parse_args()
    cal = Calibration.load()
    if args.forget:
        for sid in HIPS:
            cal.set_joint(sid, zero=DEFAULT_ZERO[sid], zero_measured=False)
        cal.save("find_middle: took the correction of his hips back")
        print("his hips are where every TonyPi has them")
        return 0
    tonyd, physics = TonydClient(), Physics(model_path())
    folder = USER_DIR / "trials" / time.strftime("%Y%m%d-%H%M%S-middle")
    folder.mkdir(parents=True)
    out: dict = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "hips_back_deg": hips_back(cal)}
    seen, tipped, likely = [], np.zeros((len(AHEAD_MM), len(SOFT_MM), 0)), np.exp(-before() / 2)
    try:
        ready(tonyd)
        tonyd.call("act", timeout=35, move="ready", wait=True, wait_s=30, label="find middle")
        for deg in ROCKS:
            pose = seen[0]["is"] if seen else np.array([standing()[s] for s in SIDS])
            ready(tonyd)
            way = [d for d in (deg, -deg) if safe(physics, likely, pose, d)]
            if not way:
                print(f"no further than this: {deg} degrees are not safe either way", flush=True)
                break
            if not (new := stops(way, cal, folder)):
                break
            seen += new
            poses = np.array([s["is"] for s in new])
            tipped = np.concatenate([tipped, tips(physics, poses, likely > UNLIKELY * likely.sum())], -1)
            found, likely = find(np.array([lean(s["up"])["forward"] - bend(s["is"]) for s in seen]), tipped)
            out |= found
            print(f"{' and '.join(f'{d:+}' for d in way)} degrees: {found}", flush=True)
            if found["give_or_take_mm"] <= GOOD_MM:
                break
        if not seen:
            raise Over("the lab does not let him lean, so nothing was measured")
    except (Over, TonydError, BodyError) as e:
        out["ended"] = str(e)
    if args.write and "ended" not in out and abs(out["ahead_mm"]) >= max(ENOUGH_MM, SURE * out["give_or_take_mm"]):
        more = out["ahead_mm"] / MM_PER_DEG
        more = float(np.clip(out["hips_back_deg"] + more, -MOST_DEG, MOST_DEG)) - out["hips_back_deg"]
        put_hips_back(cal, more)
        cal.save(f"find_middle: his weight was {out['ahead_mm']} mm ahead of the middle, hips {more:.1f} degrees back")
        out["hips_back_deg_now"] = hips_back(cal)
    (folder / "middle.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(folder)
    return 1 if "ended" in out else 0


if __name__ == "__main__":
    sys.exit(main())
