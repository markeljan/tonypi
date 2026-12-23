"""Per-joint calibration: servo counts <-> simulator angles, plus the procedures that measure it.

    pulse = zero + sign * radians(deg) * counts_per_rad        deg = degrees(sign * (pulse - zero) / counts_per_rad)

`zero` is the raw servo count when the joint is at the simulator's home pose (legs straight, arms hanging), `sign`
says whether more counts turn the joint in the model's positive direction. The default zeros were measured on pictures
of Tony, the default signs are those of PAB47/TonyPi (MIT); `capture_zero`, the range recorder, the sign check and the
simulation fit replace them with numbers measured on his joints. A zero that was never measured there follows the
defaults, so better ones reach him with an update. Every saved change appends to `history` and changes `digest`, which
invalidates every simulation report made with the old calibration.

Raw counts are what the servo is commanded *after* tonyd's trim; frames sent to tonyd are raw minus trim
(tonyd adds the trim back), so the lab owns the full mapping and tonyd's own soft limits stay a second fence.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import statistics
import threading
import time
from pathlib import Path

import numpy as np

from tonypi.core.paths import user_dir
from tonypi.motion.body_model import range_deg

from .joints import JOINTS, resolve

LAB_DIR = Path(os.environ.get("TONYPI_LAB_DIR") or user_dir() / "lab")
COUNTS_PER_RAD = 1000 / math.radians(240)  # Hiwonder LX bus servos: 1000 counts over 240 degrees
RANGE_MARGIN_DEG = 3.0
ZERO_SLACK_DEG = 8.0  # the servos' own EEPROM offsets line the joints up: real zeros are this close to the nominal

# Where Tony's joints are straight: legs in line, arms hanging along the body. Measured on eleven pictures of him
# standing, lying and getting up (2026-12-23), give or take two degrees; his recorded get-ups, played again in the
# simulator, say the same (docs/MOVES.md). Close to Hiwonder's own zero pose (action group "0"). The table of
# PAB47/TonyPi that stood here before was measured on a TonyPi Pro: 22 degrees off at Tony's hips, 15 at his knees,
# 11 at his shoulders.
DEFAULT_ZERO = {1: 500, 2: 487, 3: 304, 4: 506, 5: 500, 6: 534, 7: 840, 8: 709,
                9: 500, 10: 513, 11: 696, 12: 494, 13: 500, 14: 466, 15: 160, 16: 291}
# Which way the counts go: PAB47/TonyPi control/servo_map.py at 97807f5e (MIT, (c) 2026 Pranav Bhounsule).
DEFAULT_SIGN = {1: 1, 2: 1, 3: 1, 4: -1, 5: -1, 6: -1, 7: -1, 8: 1,
                9: 1, 10: -1, 11: -1, 12: 1, 13: -1, 14: -1, 15: -1, 16: -1}


class CalibrationError(ValueError):
    pass


def default_joint(sid: int) -> dict:
    return {"zero": DEFAULT_ZERO[sid], "sign": DEFAULT_SIGN[sid], "counts_per_rad": COUNTS_PER_RAD,
            "min_deg": None, "max_deg": None, "speed_dps": None,
            "zero_measured": False, "sign_verified": False, "range_measured": False}


class Calibration:
    def __init__(self, data: dict | None = None, path: Path | None = None) -> None:
        self.path, self._mtime = path, None
        self.data = data or {"version": 1, "source": "default (zeros from pictures of Tony, signs from PAB47)",
                             "joints": {str(s): default_joint(s) for s in JOINTS}, "history": []}
        self._lock = threading.RLock()

    # ---- persistence -------------------------------------------------------------------------------------------

    @classmethod
    def load(cls, path: Path | None = None) -> "Calibration":
        cal = cls(None, path or LAB_DIR / "calibration.json")
        cal.refresh()
        return cal

    def refresh(self) -> bool:
        """Read the file again if somebody saved it since. The version that wrote it may have had other defaults, and a
        zero that nobody measured on Tony is the one of the version that runs now."""
        if not self.path or not self.path.exists():
            return False
        with self._lock:
            mtime = self.path.stat().st_mtime
            if mtime == self._mtime:
                return False
            new = Calibration(json.loads(self.path.read_text()))
            for sid, zero in DEFAULT_ZERO.items():
                row = new.data["joints"].setdefault(str(sid), default_joint(sid))
                if not row["zero_measured"] and row["zero"] != zero:
                    new.set_joint(sid, zero=zero, zero_measured=False)
            self.data, self._mtime = new.data, mtime
        return True

    def save(self, note: str) -> dict:
        with self._lock:
            self.data["history"] = (self.data.get("history", []) + [
                {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": note[:300], "digest": self.digest()}])[-200:]
            self.data["source"] = "measured on Tony" if any(
                j["zero_measured"] for j in self.data["joints"].values()) else self.data.get("source")
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self.data, indent=1))
                tmp.replace(self.path)
                self._mtime = self.path.stat().st_mtime
            return self.summary()

    def copy(self) -> "Calibration":
        return Calibration(copy.deepcopy(self.data), None)

    def digest(self) -> str:
        core = {k: {f: v[f] for f in ("zero", "sign", "counts_per_rad", "min_deg", "max_deg")}
                for k, v in sorted(self.data["joints"].items(), key=lambda kv: int(kv[0]))}
        return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:16]

    def joint(self, sid: int) -> dict:
        return self.data["joints"][str(sid)]

    # ---- mapping -----------------------------------------------------------------------------------------------

    def to_pulse(self, sid: int, deg: float) -> int:
        j = self.joint(sid)
        return int(round(j["zero"] + j["sign"] * math.radians(deg) * j["counts_per_rad"]))

    def to_deg(self, sid: int, pulse: float) -> float:
        j = self.joint(sid)
        return math.degrees(j["sign"] * (pulse - j["zero"]) / j["counts_per_rad"])

    def limits_deg(self, sid: int) -> tuple[float, float]:
        """Allowed angles: model range ∩ servo 0..1000 ∩ measured range (with margin)."""
        lo, hi = range_deg(JOINTS[sid].sim)
        a, b = sorted((self.to_deg(sid, 0), self.to_deg(sid, 1000)))
        lo, hi = max(lo, a), min(hi, b)
        j = self.joint(sid)
        if j.get("min_deg") is not None:
            lo = max(lo, j["min_deg"])
        if j.get("max_deg") is not None:
            hi = min(hi, j["max_deg"])
        return round(lo, 2), round(hi, 2)

    def pose_deg(self, raw: dict) -> dict[int, float | None]:
        return {int(s): None if p is None else round(self.to_deg(int(s), p), 2) for s, p in raw.items()
                if int(s) in JOINTS}

    def tonyd_limits(self) -> dict[str, list[int]]:
        """The same allowed range in raw counts, for tonyd's own soft-limit fence."""
        out = {}
        for sid in JOINTS:
            lo, hi = self.limits_deg(sid)
            a, b = sorted((self.to_pulse(sid, lo), self.to_pulse(sid, hi)))
            out[str(sid)] = [max(0, a), min(1000, b)]
        return out

    def summary(self) -> dict:
        rows = []
        for sid, j in sorted(self.data["joints"].items(), key=lambda kv: int(kv[0])):
            s = int(sid)
            rows.append({"id": s, "name": JOINTS[s].name, "zero": j["zero"], "sign": j["sign"],
                         "limits_deg": self.limits_deg(s), "speed_dps": j.get("speed_dps"),
                         "zero_measured": j["zero_measured"], "sign_verified": j["sign_verified"],
                         "range_measured": j["range_measured"]})
        done = sum(r["zero_measured"] and r["sign_verified"] for r in rows)
        return {"digest": self.digest(), "source": self.data.get("source"), "joints": rows,
                "calibrated_joints": done, "complete": done == len(rows),
                "history": self.data.get("history", [])[-10:], "sim_fit": self.data.get("sim_fit")}

    # ---- edits ---------------------------------------------------------------------------------------------------

    def set_joint(self, key, **fields) -> dict:
        sid = resolve(key).sid
        allowed = {"zero", "sign", "min_deg", "max_deg", "speed_dps", "zero_measured", "sign_verified",
                   "range_measured", "counts_per_rad"}
        bad = set(fields) - allowed
        if bad:
            raise CalibrationError(f"unknown calibration fields {sorted(bad)}")
        if "sign" in fields and fields["sign"] not in (-1, 1):
            raise CalibrationError("sign must be -1 or 1")
        if "zero" in fields and not 0 <= int(fields["zero"]) <= 1000:
            raise CalibrationError("zero must be a raw count 0..1000")
        with self._lock:
            row, turned = self.joint(sid), {"zero", "sign", "counts_per_rad"} & set(fields)
            ends = [self.to_pulse(sid, row[k]) for k in ("min_deg", "max_deg")] if row["range_measured"] else []
            row.update({"zero_measured": True} | fields if "zero" in fields else fields)
            if turned and ends and not {"min_deg", "max_deg"} & set(fields):  # the range stays where the servo was moved
                row["min_deg"], row["max_deg"] = sorted(round(self.to_deg(sid, p), 1) for p in ends)
        return row


# ---- procedures ---------------------------------------------------------------------------------------------------
# All of them talk to the body only through tonyd (robot.py): torque on/off, joints readback and small guarded poses.


def _samples(robot, ids, n: int = 5, gap: float = 0.05) -> dict[int, int]:
    reads = {sid: [] for sid in ids}
    for _ in range(n):
        raw = robot.joints_raw()
        for sid in ids:
            if raw.get(sid) is not None:
                reads[sid].append(raw[sid])
        time.sleep(gap)
    missing = [sid for sid, r in reads.items() if not r]
    if missing:
        raise CalibrationError(f"no position readback from servos {missing}")
    return {sid: int(statistics.median(r)) for sid, r in reads.items()}


def capture_zero(cal: Calibration, robot, ids=None, force: bool = False) -> dict:
    """The owner holds Tony in the simulator's home pose (shown in the dashboard, torque off); record each servo's
    count as that joint's zero. A knee that was not quite straight would bend every move from then on (2026-12-09: 24
    degrees), so zeros that no TonyPi has are refused unless `force`."""
    ids = [resolve(i).sid for i in (ids or JOINTS)]
    robot.torque(ids, False)
    got = _samples(robot, ids, n=9)
    before = {sid: cal.joint(sid)["zero"] for sid in ids}
    off = {JOINTS[sid].name: math.degrees((pulse - DEFAULT_ZERO[sid]) / COUNTS_PER_RAD) for sid, pulse in got.items()}
    odd = [f"{name} by {abs(deg):.0f} degrees" for name, deg in off.items() if abs(deg) > ZERO_SLACK_DEG]
    if odd and not force:
        raise CalibrationError(f"This is not the home pose, so nothing was saved. Too far from where a TonyPi has its "
                               f"zeros: {', '.join(odd)}.")
    for sid, pulse in got.items():
        cal.set_joint(sid, zero=pulse)
    return {"zero": got, "changed_counts": {sid: got[sid] - before[sid] for sid in ids}}


def nominal_zero(cal: Calibration) -> dict:
    """Back to the zeros that every TonyPi has once its servos' own offsets are set."""
    before = {sid: cal.joint(sid)["zero"] for sid in JOINTS}
    for sid, pulse in DEFAULT_ZERO.items():
        cal.set_joint(sid, zero=pulse, zero_measured=False)
    cal.data["source"] = "nominal zeros"
    return {"zero": dict(DEFAULT_ZERO), "changed_counts": {sid: DEFAULT_ZERO[sid] - before[sid] for sid in JOINTS}}


class RangeRecorder:
    """Torque off on the chosen joints; the owner moves each one gently through its full comfortable range by hand.
    Records the extremes at ~10 Hz, then stores them (minus a margin) as the joint's allowed range."""

    def __init__(self, cal: Calibration, robot, ids) -> None:
        self.cal, self.robot = cal, robot
        self.ids = [resolve(i).sid for i in ids]
        self.lo: dict[int, int] = {}
        self.hi: dict[int, int] = {}
        self.running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.robot.torque(self.ids, False)
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self.running:
            try:
                raw = self.robot.joints_raw()
            except Exception:
                time.sleep(0.3)
                continue
            for sid in self.ids:
                p = raw.get(sid)
                if p is not None:
                    self.lo[sid] = min(self.lo.get(sid, p), p)
                    self.hi[sid] = max(self.hi.get(sid, p), p)
            time.sleep(0.1)

    def status(self) -> dict:
        return {"ids": self.ids, "running": self.running,
                "deg": {sid: sorted((round(self.cal.to_deg(sid, self.lo[sid]), 1),
                                     round(self.cal.to_deg(sid, self.hi[sid]), 1)))
                        for sid in self.ids if sid in self.lo}}

    def finish(self, save: bool = True) -> dict:
        self.running = False
        if self._thread:
            self._thread.join(1)
        out = {}
        for sid in self.ids:
            if sid not in self.lo or self.hi[sid] - self.lo[sid] < 20:
                out[sid] = "not moved enough (need >= 20 counts); unchanged"
                continue
            a, b = sorted((self.cal.to_deg(sid, self.lo[sid]), self.cal.to_deg(sid, self.hi[sid])))
            lo, hi = round(a + RANGE_MARGIN_DEG, 1), round(b - RANGE_MARGIN_DEG, 1)
            if save:
                self.cal.set_joint(sid, min_deg=lo, max_deg=hi, range_measured=True)
            out[sid] = [lo, hi]
        return out


def sign_check(cal: Calibration, robot, sim, key, deg: float = 15.0) -> dict:
    """Turn one joint by +deg in the simulator and, through tonyd, on the body (small, slow, tilt-guarded).
    The owner compares the two in the dashboard and answers with `confirm_sign`."""
    j = resolve(key)
    if abs(deg) > 25:
        raise CalibrationError("sign checks use at most 25 degrees")
    raw = robot.joints_raw()
    if raw.get(j.sid) is None:
        raise CalibrationError(f"no readback from servo {j.sid}")
    start = cal.to_deg(j.sid, raw[j.sid])
    lo, hi = cal.limits_deg(j.sid)
    target = max(lo, min(hi, start + deg))
    if sim is not None:
        sim.show_pose({s: cal.to_deg(s, p) for s, p in raw.items() if p is not None} | {j.sid: target})
    job = robot.pose({j.sid: cal.to_pulse(j.sid, target)}, ms=800, hold_s=4, guard_tilt_deg=15)
    after = robot.joints_raw().get(j.sid)
    return {"joint": j.name, "from_deg": round(start, 1), "to_deg": round(target, 1),
            "readback_deg": None if after is None else round(cal.to_deg(j.sid, after), 1), "job": job,
            "ask": f"Did {j.name} on the robot turn the same way as in the simulator? Answer with confirm_sign."}


def confirm_sign(cal: Calibration, key, same_direction: bool) -> dict:
    j = resolve(key)
    row = cal.joint(j.sid)
    if not same_direction:
        # Keep the current pose's meaning: flipping the sign around the same zero.
        cal.set_joint(j.sid, sign=-row["sign"])
    cal.set_joint(j.sid, sign_verified=True)
    return {"joint": j.name, "sign": cal.joint(j.sid)["sign"], "flipped": not same_direction}


def measure_speed(cal: Calibration, robot, key, deg: float = 20.0) -> dict:
    """Command a step and time the readback: the joint's real speed bounds how fast a move may ask it to go."""
    j = resolve(key)
    raw = robot.joints_raw()
    if raw.get(j.sid) is None:
        raise CalibrationError(f"no readback from servo {j.sid}")
    start = raw[j.sid]
    lo, hi = cal.limits_deg(j.sid)
    target_deg = max(lo, min(hi, cal.to_deg(j.sid, start) + deg))
    target = cal.to_pulse(j.sid, target_deg)
    robot.pose({j.sid: target}, ms=20, hold_s=1.5, guard_tilt_deg=15, wait=False)
    t0, trace = time.monotonic(), []
    while time.monotonic() - t0 < 1.2:
        p = robot.joints_raw().get(j.sid)
        if p is not None:
            trace.append((time.monotonic() - t0, p))
    robot.pose({j.sid: start}, ms=600, hold_s=0.5, guard_tilt_deg=15)
    span = target - start
    if not trace or abs(span) < 10:
        raise CalibrationError("step too small or no readback")
    t90 = next((t for t, p in trace if (p - start) / span >= 0.9), None)
    if t90 is None:
        return {"joint": j.name, "reached": False, "trace": trace[-5:]}
    dps = round(abs(target_deg - cal.to_deg(j.sid, start)) * 0.9 / max(t90, 1e-3), 1)
    cal.set_joint(j.sid, speed_dps=dps)
    return {"joint": j.name, "speed_dps": dps, "t90_s": round(t90, 3), "samples": len(trace)}


def fit_to_simulation(cal: Calibration, sim, samples: list[dict], ids=None, span: int = 30) -> dict:
    """Calibrate with MuJoCo: each sample is a standing pose (raw counts) with Tony's measured torso tilt. For the
    chosen leg joints, search zero offsets (± span counts) that make the simulator's settled tilt match the IMU.
    Returns the fit; the caller decides to save it."""
    if len(samples) < 2:
        raise CalibrationError("need at least 2 measured poses (raw + tilt_deg)")
    ids = [resolve(i).sid for i in (ids or (2, 4, 10, 12))]  # ankle and hip pitch move the torso tilt most
    want = np.array([float(s["tilt_deg"]) for s in samples])

    def losses(cals: list[Calibration]) -> np.ndarray:
        poses = [{int(k): c.to_deg(int(k), v) for k, v in s["raw"].items()} for c in cals for s in samples]
        return ((np.reshape(sim.settled_tilt(poses), (len(cals), -1)) - want) ** 2).mean(1)

    trial = cal.copy()
    best = start = float(losses([trial])[0])
    for step in (16, 8, 4, 2):
        while True:  # every single step at once, take the best one
            options = []
            for sid in ids:
                for z in (trial.joint(sid)["zero"] - step, trial.joint(sid)["zero"] + step):
                    if abs(z - cal.joint(sid)["zero"]) <= span and 0 <= z <= 1000:
                        options.append(trial.copy())
                        options[-1].set_joint(sid, zero=z)
            got = losses(options) if options else np.array([math.inf])
            if got.min() > best - 1e-6:
                break
            best, trial = float(got.min()), options[int(got.argmin())]
    offsets = {JOINTS[sid].name: trial.joint(sid)["zero"] - cal.joint(sid)["zero"] for sid in ids}
    return {"rms_tilt_error_before_deg": round(math.sqrt(start), 2),
            "rms_tilt_error_after_deg": round(math.sqrt(best), 2), "zero_offsets_counts": offsets,
            "zeros": {sid: trial.joint(sid)["zero"] for sid in ids}, "samples": len(samples)}
