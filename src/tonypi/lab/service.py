"""The Lab: one object that owns calibration, the MuJoCo world, the live viewer sim, the move library and the robot
link. The dashboard, the Claude agent, the MCP tools and the CLI all call these methods, so every path to the body
goes through the same simulate-then-gate-then-run sequence."""

from __future__ import annotations

import threading
import time
import uuid

from . import calibration as calib
from . import gate
from .calibration import LAB_DIR, Calibration
from .joints import JOINTS, resolve, table
from .library import Library
from .moves import MoveError, compile_move, mirror_move, validate
from .robot import NoRobot, RobotError


class LabError(ValueError):
    pass


class Lab:
    def __init__(self, world, robot=None, cal: Calibration | None = None, root=LAB_DIR, live: bool = True) -> None:
        self.world = world
        self.robot = robot or NoRobot()
        self.cal = cal or Calibration.load(root / "calibration.json")
        self.library = Library(root)
        self.live = None
        if live:
            from .sim import LiveSim

            self.live = LiveSim(world)
        self.listeners: list = []
        self.range_recorder = None
        self.fit_samples: list[dict] = []
        self.temp: dict[str, dict] = {}  # report id -> compiled (moves not saved)
        self._body_lock = threading.Lock()

    # ---- events -----------------------------------------------------------------------------------------------------

    def emit(self, kind: str, **data) -> None:
        event = {"event": kind, "t": time.strftime("%H:%M:%S"), **data}
        for fn in list(self.listeners):
            try:
                fn(event)
            except Exception:
                pass

    # ---- reading ----------------------------------------------------------------------------------------------------

    def joints(self) -> list[dict]:
        rows = table()
        for r in rows:
            r["limits_deg"] = self.cal.limits_deg(r["id"])
        return rows

    def body_pose(self) -> dict[int, float] | None:
        if not self.robot.available:
            return None
        raw = self.robot.joints_raw()
        if any(raw.get(s) is None for s in JOINTS):
            return None
        return {s: self.cal.to_deg(s, raw[s]) for s in JOINTS}

    def status(self) -> dict:
        out = {"robot": self.robot.available and self.robot.ping(), "calibration": self.cal.summary()}
        if out["robot"]:
            try:
                out["state"] = self.robot.state()
                pose = self.body_pose()
                out["joints_deg"] = None if pose is None else {JOINTS[s].name: round(v, 1) for s, v in pose.items()}
            except Exception as e:
                out["robot_error"] = str(e)
        if self.live:
            out["sim"] = {"status": self.live.status, "joints_deg": {JOINTS[s].name: v for s, v in self.live.joints_deg().items()}}
        return out

    # ---- simulate ---------------------------------------------------------------------------------------------------

    def start_pose(self, start) -> tuple[dict[int, float], str]:
        self.cal.refresh()
        if isinstance(start, dict):
            pose = {resolve(k).sid: float(v) for k, v in start.items()}
            if set(pose) != set(JOINTS):
                raise LabError("an explicit start pose needs all 16 joints")
            return pose, "given"
        if start in (None, "auto", "current"):
            pose = self.body_pose() if self.robot.available and self.robot.ping() else None
            if pose is not None:
                return pose, "measured body pose"
            if start == "current":
                raise LabError("no measured body pose (robot not connected or a servo did not answer)")
            start = "home"
        poses = self.library.poses()
        if start not in poses:
            raise LabError(f"unknown start pose {start!r}; known: {sorted(poses)}")
        return {int(k): float(v) for k, v in poses[start].items()}, f"pose {start}"

    def resolve_move(self, move=None, name: str | None = None) -> dict:
        if (move is None) == (name is None):
            raise LabError("give a move (JSON) or the name of a saved move")
        return validate(move) if move is not None else self.library.get(name)["move"]

    def simulate(self, move=None, name: str | None = None, start="auto", show: bool = True,
                 render: bool = False) -> dict:
        m = self.resolve_move(move, name)
        pose, source = self.start_pose(start)
        compiled = compile_move(m, self.cal, pose)
        report = {"id": uuid.uuid4().hex[:12], "t": time.strftime("%Y-%m-%dT%H:%M:%S"), "start_source": source,
                  "compiled": compiled, "digest": compiled["digest"]}
        if compiled["errors"]:
            physics = None
            rows = gate.checks(compiled, _empty_physics()) [:1]
        else:
            physics = self.world.evaluate(compiled, render=render)
            rows = gate.checks(compiled, physics)
        report.update(physics=physics or _empty_physics(), checks=rows, verdict=gate.verdict(rows))
        images = list((physics or {}).get("images") or [])
        self.library.save_report(report)
        self.library.note_sim(m["name"], report)
        if show and self.live and physics:
            self.live.play_trajectory(physics["trajectory"], f"sim {m['name']}: {report['verdict']['summary'][:60]}")
        self.emit("sim", move=m["name"], report=report["id"], passed=report["verdict"]["passed"],
                  summary=report["verdict"]["summary"])
        return self.brief(report) | ({"images_b64": images} if render else {})

    @staticmethod
    def brief(report: dict) -> dict:
        p = report["physics"]
        keys = ("max_tilt_deg", "end_tilt_deg", "min_support_margin_mm", "ground_contacts", "self_collisions",
                "torque_saturation_s", "saturated_joint", "peak_joint_speed_dps", "end_tracking_error_deg",
                "displacement_m", "yaw_deg", "sim_seconds")
        return {"report_id": report["id"], "move": report["compiled"]["move"]["name"],
                "passed": report["verdict"]["passed"], "verdict": report["verdict"]["summary"],
                "warnings": report["verdict"]["warnings"], "start": report["start_source"],
                "duration_s": report["compiled"]["duration_ms"] / 1000,
                "metrics": {k: p.get(k) for k in keys},
                "failed_checks": [r for r in report["checks"] if not r["ok"]],
                "compile_errors": report["compiled"]["errors"]}

    # ---- body -------------------------------------------------------------------------------------------------------

    def run_report(self, report_id: str) -> dict:
        """Run a passed simulation on the body (re-checked right before submission)."""
        report = self.library.report(report_id)
        self.cal.refresh()
        if not self.robot.available:
            raise RobotError("no robot connected (simulator-only mode)")
        if not self._body_lock.acquire(blocking=False):
            raise RobotError("another lab move is running")
        try:
            name = report["compiled"]["move"]["name"]
            self.emit("body", move=name, phase="start", report=report_id)
            trial = gate.run_on_body(self.robot, report["compiled"], report, self.cal)
        except Exception as e:
            self.emit("body", phase="refused", error=str(e), report=report_id)
            raise
        finally:
            self._body_lock.release()
        trial.update(move=name, report=report_id)
        self.library.note_trial(name, trial)
        self.library.attach_trial(report_id, trial)
        self.emit("body", move=name, phase="done", ok=trial["ok"], sim_to_real=trial["sim_to_real"])
        return trial

    def try_move(self, move=None, name: str | None = None, execute: bool = False, render: bool = False) -> dict:
        """Simulate from the body's current pose; if it passes and execute is set, run it on the body at once."""
        sim = self.simulate(move, name, start="current" if execute else "auto", render=render)
        if not execute:
            return {"simulation": sim, "executed": False}
        if not sim["passed"]:
            return {"simulation": sim, "executed": False, "reason": "simulation failed; the body did not move"}
        return {"simulation": sim, "executed": True, "body": self.run_report(sim["report_id"])}

    def pose_body(self, pose: dict, ms: int = 1000, hold_ms: int = 1500) -> dict:
        move = {"name": "lab_pose", "description": "direct pose from the dashboard",
                "keyframes": [{"ms": ms, "pose": pose, "hold_ms": hold_ms}]}
        return self.try_move(move, execute=True)

    def stop(self) -> dict:
        if self.robot.available:
            self.robot.stop(latch=True)
        if self.live:
            self.live.reset(self.live.joints_deg())
        self.emit("stop")
        return {"stopped": True, "latched": self.robot.available}

    # ---- library ----------------------------------------------------------------------------------------------------

    def save_move(self, move: dict, require_pass: bool = True, note: str = "") -> dict:
        m = validate(move)
        sim = None
        if require_pass:
            sim = self.simulate(m, start="home", show=False)
            if not sim["passed"]:
                raise LabError(f"not saved: the move fails in simulation from the home pose: {sim['verdict']}")
        out = self.library.save(m, note=note)
        if sim:
            self.library.note_sim(m["name"], self.library.report(sim["report_id"]))
        self.emit("library", saved=m["name"])
        return out

    def mirror(self, name: str, new_name: str) -> dict:
        return self.save_move(mirror_move(self.library.get(name)["move"], new_name), note=f"mirror of {name}")

    # ---- calibration ------------------------------------------------------------------------------------------------

    def _saved(self, note: str, result: dict) -> dict:
        self.cal.save(note)
        self.emit("calibration", note=note)
        return result | {"calibration_digest": self.cal.digest()}

    def cal_capture_zero(self, ids=None) -> dict:
        return self._saved("captured zero pose", calib.capture_zero(self.cal, self.robot, ids))

    def cal_range_start(self, ids) -> dict:
        if self.range_recorder and self.range_recorder.running:
            raise LabError("a range recording is already running")
        self.range_recorder = calib.RangeRecorder(self.cal, self.robot, ids)
        self.range_recorder.start()
        return self.range_recorder.status()

    def cal_range_status(self) -> dict:
        return self.range_recorder.status() if self.range_recorder else {"running": False}

    def cal_range_finish(self, save: bool = True) -> dict:
        if not self.range_recorder:
            raise LabError("no range recording")
        result = self.range_recorder.finish(save)
        return self._saved("recorded joint ranges", {"ranges_deg": result}) if save else {"ranges_deg": result}

    def cal_sign_check(self, joint, deg: float = 15.0) -> dict:
        with gate.robot_lock():
            return calib.sign_check(self.cal, self.robot, self.live, joint, deg)

    def cal_confirm_sign(self, joint, same_direction: bool) -> dict:
        return self._saved(f"sign of {resolve(joint).name}", calib.confirm_sign(self.cal, joint, same_direction))

    def cal_speed(self, joint) -> dict:
        with gate.robot_lock():
            return self._saved(f"speed of {resolve(joint).name}", calib.measure_speed(self.cal, self.robot, joint))

    def cal_fit_sample(self) -> dict:
        st = self.robot.state(fresh=True)
        if st.get("tilt_deg") is None or st.get("lying"):
            raise LabError("Tony must be standing with a working IMU")
        sample = {"raw": {str(k): v for k, v in self.robot.joints_raw().items()}, "tilt_deg": st["tilt_deg"]}
        if any(v is None for v in sample["raw"].values()):
            raise LabError("a servo did not answer")
        self.fit_samples.append(sample)
        return {"samples": len(self.fit_samples), "tilt_deg": st["tilt_deg"]}

    def cal_fit(self, save: bool = False, ids=None) -> dict:
        fit = calib.fit_to_simulation(self.cal, self.world, self.fit_samples, ids)
        if save:
            for sid, zero in fit["zeros"].items():
                self.cal.set_joint(sid, zero=zero)
            self.cal.data["sim_fit"] = {k: v for k, v in fit.items() if k != "zeros"} | {"t": time.strftime("%Y-%m-%dT%H:%M:%S")}
            return self._saved("MuJoCo tilt fit", fit)
        return fit

    def cal_set(self, joint, **fields) -> dict:
        return self._saved(f"manual edit of {resolve(joint).name}", self.cal.set_joint(joint, **fields))

    def cal_push_limits(self) -> dict:
        """Copy the lab's calibrated ranges into tonyd's soft limits (a second fence below the lab)."""
        return {"tonyd": self.robot.set_soft_limits(self.cal.tonyd_limits())}


def _empty_physics() -> dict:
    return {"finite": False, "max_tilt_deg": 0, "end_tilt_deg": 0, "ground_contacts": [], "self_collisions": [],
            "feet_on_ground_at_end": 0, "torque_saturation_s": 0, "saturated_joint": None, "end_tracking_error_deg": 0,
            "airborne_s": 0, "displacement_m": 0, "yaw_deg": 0, "min_support_margin_mm": None, "keyframe_lag_deg": [],
            "trajectory": [], "end_joints_deg": {}, "peak_joint_speed_dps": 0, "sim_seconds": 0}


__all__ = ["Lab", "LabError", "MoveError", "RobotError"]
