"""The simulation gate and the body executor.

Nothing reaches the servos unless the exact frames were simulated from (within a few counts of) the body's current
pose, with the current calibration, and passed every blocking check below. The executor then re-checks the body
(stop latch, battery, temperature, posture, tether, pose drift) right before submitting through tonyd, takes the
robot lock, and keeps tonyd's own tilt guard, stop latch and thermal stops in front of the move.
"""

from __future__ import annotations

import time

from .joints import JOINTS
from .robot import RobotError, robot_lock

MAX_SATURATION_S = 0.25
MAX_END_TRACKING_DEG = 8.0
END_TILT_DEG = 12.0
LOCOMOTION_M = 0.03
LOCOMOTION_YAW_DEG = 8.0
POSE_DRIFT_COUNTS = 25
MIN_BATTERY_MV = 10900
MAX_TEMP_C = 70


def checks(compiled: dict, physics: dict) -> list[dict]:
    lim = compiled["move"]["limits"]
    ground_ok = lim["allow_ground_contact"]
    rows = []

    def add(name, ok, value, limit, block=True, why=""):
        rows.append({"check": name, "ok": bool(ok), "value": value, "limit": limit,
                     "severity": "block" if block else "warn", "why": why})

    add("compiles", not compiled["errors"], len(compiled["errors"]), 0, why="; ".join(compiled["errors"][:4]))
    add("finite physics", physics["finite"], physics["finite"], True)
    add("peak torso tilt", physics["max_tilt_deg"] <= lim["max_tilt_deg"], physics["max_tilt_deg"],
        lim["max_tilt_deg"], why="leaned further than the move allows (raise limits.max_tilt_deg only if intended)")
    if not ground_ok:
        add("ends upright", physics["end_tilt_deg"] <= END_TILT_DEG, physics["end_tilt_deg"], END_TILT_DEG)
        add("only feet touch the floor", not physics["ground_contacts"], physics["ground_contacts"], [],
            why="a fall or a knee/hand down; set limits.allow_ground_contact for kneeling/sitting moves")
        add("feet on the floor at the end", physics["feet_on_ground_at_end"] >= 1, physics["feet_on_ground_at_end"], ">=1")
    add("no self-collision", not physics["self_collisions"], physics["self_collisions"], [],
        why="body parts pass through each other (arm into torso, legs crossing)")
    add("servo torque headroom", physics["torque_saturation_s"] <= MAX_SATURATION_S, physics["torque_saturation_s"],
        MAX_SATURATION_S, why=f"{physics['saturated_joint']} at its torque limit; slower or smaller motion")
    add("reaches its final pose", physics["end_tracking_error_deg"] <= MAX_END_TRACKING_DEG,
        physics["end_tracking_error_deg"], MAX_END_TRACKING_DEG, why="a joint is blocked or overloaded at the end")
    add("no jumping", physics["airborne_s"] <= 0.05, physics["airborne_s"], 0.05)
    travelled = physics["displacement_m"] > LOCOMOTION_M or abs(physics["yaw_deg"]) > LOCOMOTION_YAW_DEG
    add("stays in place (or declares locomotion)", lim["locomotion"] or not travelled,
        {"m": physics["displacement_m"], "yaw_deg": physics["yaw_deg"]}, {"m": LOCOMOTION_M, "yaw_deg": LOCOMOTION_YAW_DEG},
        why="the feet moved; set limits.locomotion (refused while tethered)")
    overlaps = physics.get("start_overlaps") or []
    add("start pose clear of itself", not overlaps, overlaps, [], block=False,
        why="the start pose already overlaps in the model (measured pose under a rough calibration?); "
            "tolerated unless the move presses deeper")
    margin = physics["min_support_margin_mm"]
    add("support margin", margin is None or margin >= 5, margin, 5, block=False,
        why="the centre of mass came close to or past the edge of the feet")
    add("simulated lag", max(physics["keyframe_lag_deg"] or [0]) <= 25, max(physics["keyframe_lag_deg"] or [0]), 25,
        block=False, why="the simulated servos fell behind the keyframes; the real body may lag too")
    return rows


def verdict(rows: list[dict]) -> dict:
    blocked = [r for r in rows if not r["ok"] and r["severity"] == "block"]
    warned = [r for r in rows if not r["ok"] and r["severity"] == "warn"]
    return {"passed": not blocked, "blocked_by": [r["check"] for r in blocked],
            "warnings": [r["check"] for r in warned],
            "summary": "PASS" if not blocked else "FAIL: " + "; ".join(
                f"{r['check']} ({r['value']} vs {r['limit']}){' - ' + r['why'] if r['why'] else ''}" for r in blocked)}


def preflight(robot, compiled: dict) -> dict:
    """Everything the body must satisfy right now. Raises RobotError with the reason."""
    st = robot.state(fresh=True)
    lim = compiled["move"]["limits"]
    if st.get("stop_latched"):
        raise RobotError("stop latch is on; the owner clears it (the lab never does)")
    if st.get("busy"):
        raise RobotError("tonyd is running another job")
    if st.get("battery_mv") is None or st["battery_mv"] < MIN_BATTERY_MV:
        raise RobotError(f"battery {st.get('battery_mv')} mV; body work needs >= {MIN_BATTERY_MV}")
    hottest = st.get("hottest")
    if hottest and hottest[2] is not None and hottest[2] >= MAX_TEMP_C:
        raise RobotError(f"servo {hottest[0]} at {hottest[2]} C; pause body work below {MAX_TEMP_C} C")
    if not lim["allow_ground_contact"] and (st.get("lying") or (st.get("tilt_deg") or 0) > 15):
        raise RobotError(f"Tony is not upright (tilt {st.get('tilt_deg')}); get_up first")
    if lim["locomotion"] and st.get("tether", {}).get("on", True):
        raise RobotError("locomotion moves are refused while the tether is on (tonyd tether accounting)")
    raw = robot.joints_raw()
    drift = {s: (None if raw.get(s) is None else raw[s] - compiled["start_raw"][s]) for s in JOINTS}
    bad = {JOINTS[s].name: d for s, d in drift.items() if d is None or abs(d) > POSE_DRIFT_COUNTS}
    if bad:
        raise RobotError(f"the body moved since the simulation (counts off: {bad}); simulate again from the current pose")
    return st


def run_on_body(robot, compiled: dict, report: dict, cal) -> dict:
    """Play a passed simulation on the body. `cal` is the live Calibration (its digest must match the report)."""
    if not report.get("verdict", {}).get("passed"):
        raise RobotError("this simulation did not pass; the body only runs passed simulations")
    if report.get("digest") != compiled["digest"] or compiled["calibration"] != cal.digest():
        raise RobotError("move, start pose or calibration changed since the simulation; simulate again")
    lim = compiled["move"]["limits"]
    with robot_lock():
        before = preflight(robot, compiled)
        t0 = time.time()
        job = robot.play(compiled["raw_frames"], hold_s=0.6, guard_tilt_deg=min(45.0, lim["max_tilt_deg"] + 10),
                         label=f"lab:{compiled['move']['name']}", trace=True,
                         timeout=compiled["duration_ms"] / 1000 + 30)
        try:
            after_raw = robot.joints_raw()
        except Exception:
            after_raw = {}
    final = compiled["frames_deg"][-1]["pose"]
    end_err = {JOINTS[s].name: round(cal.to_deg(s, after_raw[s]) - final[s], 1)
               for s in JOINTS if after_raw.get(s) is not None}
    sim = report["physics"]
    real_tilt = job.get("max_tilt_deg")
    return {"job": {k: job.get(k) for k in ("id", "state", "seconds", "max_tilt_deg", "end_tilt_deg", "yaw_deg",
                                              "said", "lying_after", "error", "trace")},
            "ok": job.get("state") == "done" and not job.get("lying_after"),
            "t": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)),
            "battery_mv": before.get("battery_mv"),
            "sim_to_real": {"sim_max_tilt_deg": sim["max_tilt_deg"], "real_max_tilt_deg": real_tilt,
                            "tilt_gap_deg": None if real_tilt is None else round(real_tilt - sim["max_tilt_deg"], 1),
                            "end_pose_error_deg": end_err,
                            "worst_end_joint": max(end_err.items(), key=lambda kv: abs(kv[1]), default=None)}}
