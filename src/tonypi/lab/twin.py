"""The simulator beside the body: what will this move do, and was that right?

When a move starts, tonyd publishes `moving` with its servo frames. The twin plays them ahead, much faster than the body
does, in a few dozen of the worlds Tony may be in, and publishes

    foreseen  {"job", "move", "p_fall", "in_s", "turn_deg", "tilt_deg"}     when a fall is not unlikely
    compared  {"job", "move", "expected": {...}, "real": {...}, "surprise"} when the job is over

Then the worlds that went like the real one become more likely (worlds.Belief). So every move he makes teaches him how
slippery his floor is, how strong his servos are today and how much he leans, and the gate and his dreams use that.
A surprise above 3 (standard deviations) means that no world explains it: somebody held him, a cable, a broken servo.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from tonypi.core import bus

from .joints import JOINTS
from .physics import SIDS, Program

log = logging.getLogger(__name__)
WORLDS = 32
FALL_DEG = 45  # leaning this far, he is gone
TELL = 0.25  # share of the worlds in which he falls from which on it is worth saying
TILT_SD, TURN_SD = 3.0, 6.0  # how far a right world is usually off (degrees)
KEEP = 4  # jobs


class Twin:
    def __init__(self, lab) -> None:
        self.lab, self.p, self.jobs = lab, lab.world.physics, {}
        self._sub = bus.subscribe("moving", "moved")
        threading.Thread(target=self._loop, name="twin", daemon=True).start()

    def close(self) -> None:
        self._sub.close()

    def _loop(self) -> None:
        for ev in self._sub:
            try:
                self.ahead(ev.data, ev.mono) if ev.topic == "moving" else self.after(ev.data)
            except Exception:
                log.exception("the twin lost track of %s", ev.data.get("move"))
                self.jobs.pop(ev.data.get("job"), None)

    # ---- before -----------------------------------------------------------------------------------------------------

    def _begin(self) -> dict | None:
        """The body as it is now, in many worlds. None when he is not standing: rolling on the floor is chaos."""
        body = self.lab.body()
        if body is None or body["up"] is not None:
            return None
        idx, worlds = self.lab.belief.suspects(WORLDS)
        models = [self.p.variant(w) for w in worlds]
        q = np.radians([body["held"][s] for s in SIDS])
        n = len(worlds)
        return {"idx": idx, "worlds": worlds, "models": models, "state": self.p.settle(q, worlds, models, seconds=0.2),
                "goal": np.degrees(q), "tilt": np.zeros(n), "turn": np.zeros(n)}

    def _program(self, frames: list, goal: np.ndarray) -> Program:
        """tonyd's frames ([ms, {servo: counts}], calibration trim taken out) as joint angles."""
        trim = {int(k): v for k, v in (self.lab.robot.tonyd_calibration().get("trim") or {}).items()}
        out = []
        for ms, pos in frames:
            goal = goal.copy()
            for i, v in pos.items():
                if int(i) in JOINTS:
                    goal[SIDS.index(int(i))] = self.lab.cal.to_deg(int(i), v + trim.get(int(i), 0))
            out.append({"ms": ms, "pose": dict(zip(SIDS, goal))})
        return Program.of(out, self.p.dt)

    def ahead(self, d: dict, began: float) -> None:
        job = self.jobs.get(d["job"])
        if job is None:
            job = self.jobs[d["job"]] = self._begin()
            for old in list(self.jobs)[:-KEEP]:
                del self.jobs[old]
        if job is None:
            return
        worlds = job["worlds"]
        if "gait" in d:
            from tonypi.motion import gait

            from .check import controller
            walks = [controller(gait.MOVES[d["gait"]](d["count"]), self.lab.cal) for _ in worlds]
            trace = self.p.steer(job["state"], walks, worlds, job["models"], gait.FRAME_S, settle_s=0.0)
        else:
            program = self._program(d["frames"], job["goal"])
            job["goal"] = np.degrees(program.goals[-1])
            trace = self.p.run(job["state"], [program] * len(worlds), worlds, job["models"], settle_s=0.0)
        tilt = np.nan_to_num(trace.tilt, nan=180.0)
        job["state"], job["tilt"] = trace.end, np.maximum(job["tilt"], tilt.max(1))
        job["turn"] = job["turn"] + np.nan_to_num(trace.yaw()[:, -1])
        fell = tilt.max(1) > FALL_DEG
        if fell.mean() >= TELL and not d.get("to_floor"):
            left = began + float(np.median(np.argmax(tilt[fell] > FALL_DEG, 1))) * self.p.dt - time.monotonic()
            if left > 0:
                bus.publish("foreseen", {"job": d["job"], "move": d["move"], "p_fall": round(float(fell.mean()), 2),
                                         "in_s": round(left, 2), **self._expects(job)})

    def _expects(self, job: dict) -> dict:
        w = self.lab.belief.weights[job["idx"]]
        up = job["tilt"] < FALL_DEG
        mean = lambda x: round(float(np.average(x[up], weights=w[up])), 1) if up.any() else None  # noqa: E731
        return {"turn_deg": mean(job["turn"]), "tilt_deg": mean(job["tilt"])}

    # ---- after ------------------------------------------------------------------------------------------------------

    def after(self, d: dict) -> None:
        job = self.jobs.pop(d["job"], None)
        if job is None or d.get("result") not in ("done", "failed") or d.get("max_tilt_deg") is None:
            return
        fell, real_fell = job["tilt"] > FALL_DEG, bool(d.get("recoveries")) or d["max_tilt_deg"] > FALL_DEG
        error = np.hypot((job["tilt"] - d["max_tilt_deg"]) / TILT_SD, (job["turn"] - (d.get("turn_deg") or 0.0)) / TURN_SD)
        error = np.where(fell != real_fell, 3.5, np.where(fell, 0.5, error / np.sqrt(2)))  # how he falls is chance
        expected = self._expects(job) | {"p_fall": round(float(fell.mean()), 2)}
        self.lab.belief.learn(job["idx"], error)
        bus.publish("compared", {"job": d["job"], "move": d["move"], "expected": expected, "surprise": round(float(error.min()), 1),
                                 "real": {"turn_deg": d.get("turn_deg"), "tilt_deg": d["max_tilt_deg"], "fell": real_fell}})
