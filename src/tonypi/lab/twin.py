"""The simulator beside the body: what will this move do, and was that right?

When a move starts, tonyd publishes `moving` with its servo frames. The twin plays them ahead, much faster than the body
does, in a few dozen of the worlds Tony may be in, and publishes

    foreseen  {"job", "move", "p_fall", "in_s", "turn_deg", "tilt_deg"}     when a fall is not unlikely
    compared  {"job", "move", "expected": {...}, "real": {...}, "surprise"} when the job is over

Then the worlds that went like the real one become more likely (worlds.Belief): where he leaned and turned the same way
and his joints gave way as much, moment by moment. So every move he makes teaches him how stiffly his servos hold, how
slippery his floor is and how much he leans, and the gate and his dreams use that. A surprise above 3 (standard
deviations) means that no world explains it: somebody held him, a cable, a broken servo.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from tonypi.core import bus
from tonypi.core.feed import UNKNOWN

from . import gate
from .joints import JOINTS
from .moves import balanced
from .physics import SIDS, Program

log = logging.getLogger(__name__)
WORLDS = 32
FALL_DEG = 45  # leaning this far, he is gone
TELL = 0.25  # share of the worlds in which he falls from which on it is worth saying
LEAN_SD, TURN_SD, ROCK_SD, JOINT_SD = 2.5, 6.0, 1.0, 0.4  # how far a right world is usually off (degrees)
MOMENTS = 10.0  # the course of one move is worth so many independent looks
KEEP_S = 9.0  # tonyd keeps real samples a little longer than this
KEEP = 4  # jobs


class Twin:
    def __init__(self, lab) -> None:
        self.lab, self.p, self.jobs = lab, lab.world.physics, {}
        self.every = max(1, round(0.01 / self.p.dt))  # simulation steps between two moments that are kept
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

    def _begin(self, began: float) -> dict | None:
        """The body as it was right before the move, in many worlds. By now his servos have the first frame, so asking for
        his pose would be too late. None when he was not standing: rolling on the floor is chaos."""
        rows = self.lab.feed.window(2.0)
        rows = rows[rows["mono"] <= began]
        if not len(rows) or (was := rows[-1])["tilt"] > gate.UPRIGHT_DEG:
            return None
        q = np.radians(self._degrees(np.where(was["goals"] == UNKNOWN, was["joints"], was["goals"])))
        if np.isnan(q).any():
            return None
        idx, worlds = self.lab.belief.suspects(WORLDS)
        models = [self.p.variant(w) for w in worlds]
        n = len(worlds)
        return {"idx": idx, "worlds": worlds, "models": models, "state": self.p.settle(q, worlds, models, seconds=0.2),
                "goal": np.degrees(q), "tilt": np.zeros(n), "turn": np.zeros(n), "parts": [], "down": False, "to_floor": False}

    def _poses(self, frames: list, goal: np.ndarray) -> list[dict]:
        """tonyd's frames ([ms, {servo: counts}], calibration trim taken out) as joint angles in degrees."""
        trim = {int(k): v for k, v in (self.lab.robot.tonyd_calibration().get("trim") or {}).items()}
        out = []
        for ms, pos in frames:
            goal = goal.copy()
            for i, v in pos.items():
                if int(i) in JOINTS:
                    goal[SIDS.index(int(i))] = self.lab.cal.to_deg(int(i), v + trim.get(int(i), 0))
            out.append({"ms": ms, "pose": dict(zip(SIDS, goal))})
        return out

    def ahead(self, d: dict, began: float) -> None:
        job = self.jobs.get(d["job"])
        if job is None:
            job = self.jobs[d["job"]] = self._begin(began)
            for old in list(self.jobs)[:-KEEP]:
                del self.jobs[old]
        elif (now := self.lab.feed.latest(max_age=1.0)) is not None and now.tilt > gate.UPRIGHT_DEG:
            job["down"] = True  # he fell, and now he gets up: another story
        if job is None or job["down"]:
            return
        worlds, job["to_floor"] = job["worlds"], bool(d.get("to_floor"))
        poses, begin = self._poses(d.get("frames") or [], job["goal"]), dict(zip(SIDS, job["goal"]))
        if poses:
            job["goal"] = np.array([poses[-1]["pose"][s] for s in SIDS])
        if "gait" in d or "balance" in d:
            from tonypi.motion import gait

            from .check import controller
            steered = lambda: (gait.MOVES[d["gait"]](d["count"]) if "gait" in d else  # noqa: E731
                               balanced(poses, begin, d["balance"]))
            each = [controller(steered(), self.lab.cal) for _ in worlds]
            trace = self.p.steer(job["state"], each, worlds, job["models"], gait.FRAME_S, settle_s=0.0)
        else:
            program = Program.of(poses, self.p.dt)
            trace = self.p.run(job["state"], [program] * len(worlds), worlds, job["models"], settle_s=0.0)
        tilt = np.nan_to_num(trace.tilt, nan=180.0)
        job["state"], job["tilt"] = trace.end, np.maximum(job["tilt"], tilt.max(1))
        job["turn"] = job["turn"] + np.nan_to_num(trace.yaw()[:, -1])
        fell = tilt.max(1) > FALL_DEG
        if fell.mean() >= TELL and not job["to_floor"]:
            left = began + float(np.median(np.argmax(tilt[fell] > FALL_DEG, 1))) * self.p.dt - time.monotonic()
            if left > 0:
                bus.publish("foreseen", {"job": d["job"], "move": d["move"], "p_fall": round(float(fell.mean()), 2),
                                         "in_s": round(left, 2), **self._expects(job)})
        if "gait" not in d:  # every world walks in its own rhythm: there is no moment to compare
            k = slice(None, None, self.every)
            job["parts"].append((began, trace.up[:, k], np.degrees(trace.joints[:, k])))

    def _fell(self, job: dict) -> np.ndarray:
        """In which worlds he fell. Lying down on purpose is no fall."""
        return (job["tilt"] > FALL_DEG) & (not job["to_floor"])

    def _expects(self, job: dict) -> dict:
        w = self.lab.belief.weights[job["idx"]]
        up = ~self._fell(job)
        mean = lambda x: round(float(np.average(x[up], weights=w[up])), 1) if up.any() else None  # noqa: E731
        return {"turn_deg": mean(job["turn"]), "tilt_deg": mean(job["tilt"])}

    # ---- after ------------------------------------------------------------------------------------------------------

    def after(self, d: dict) -> None:
        job = self.jobs.pop(d["job"], None)
        if job is None or d.get("result") not in ("done", "failed") or d.get("max_tilt_deg") is None:
            return
        fell = self._fell(job)
        real_fell = not job["to_floor"] and (bool(d.get("recoveries")) or d["max_tilt_deg"] > FALL_DEG)
        once = np.where(fell != real_fell, 20.0, 0.0)
        if not (real_fell or job["to_floor"]):  # how he lands is chance
            once = once + ((job["turn"] - (d.get("turn_deg") or 0.0)) / TURN_SD) ** 2
        lean, course = self._off(job)
        once, best = once + lean, float(course.min())
        # nobody knows how good the model is, so the course counts by how much worse a world is than the best one
        self.lab.belief.learn(job["idx"], np.sqrt(once + MOMENTS * (course - best) / max(best, 1.0)))
        expected = self._expects(job) | {"p_fall": round(float(fell.mean()), 2)}
        bus.publish("compared", {"job": d["job"], "move": d["move"], "expected": expected,
                                 "surprise": round(float(((once + course) / 2).min()) ** 0.5, 1),
                                 "real": {"turn_deg": d.get("turn_deg"), "tilt_deg": d["max_tilt_deg"], "fell": real_fell}})

    def _off(self, job: dict) -> tuple[np.ndarray, np.ndarray]:
        """How far every world was from what the body felt: how he leaned on average (his joints are a little off, and
        the floor slopes), and the course of the move, how his joints gave way and how he rocked. Squares, about 1 for a
        right world."""
        rows, n, dt = self.lab.feed.window(KEEP_S)[::5], len(job["worlds"]), self.every * self.p.dt
        rows = rows[rows["mono"] > job["parts"][0][0]] if job["parts"] else rows[:0]  # before that he may have got up
        fallen = np.flatnonzero(rows["tilt"] > FALL_DEG)
        rows = rows[:fallen[0]] if len(fallen) else rows
        real, leans, joints = self._degrees(rows["joints"]), [], []
        for began, up, angles in job["parts"]:
            at = np.round((rows["mono"] - began) / dt).astype(int)
            here = (at > 0) & (at < up.shape[1])
            at, row = at[here], rows[here]
            read = np.maximum(at[:, None] - np.round(row["joint_age"] / dt).astype(int), 0)  # read a moment before
            leans.append(np.degrees(up[:, at, 1:] - row["up"][:, 1:]))
            joints.append(angles[:, read, np.arange(16)] - real[here])
        if not leans or not (leans := np.concatenate(leans, 1)).shape[1]:
            return np.zeros(n), np.zeros(n)
        mean = leans.mean(1)
        rocking = ((leans - mean[:, None]) ** 2).sum(-1).mean(1) / ROCK_SD ** 2
        giving = np.nanmean(np.concatenate(joints, 1) ** 2, (1, 2)) / JOINT_SD ** 2
        return tuple(np.nan_to_num(x, nan=100.0) for x in ((mean ** 2).sum(-1) / LEAN_SD ** 2, (rocking + giving) / 2))

    def _degrees(self, counts: np.ndarray) -> np.ndarray:
        """Joint positions as in the feed (servo counts, calibration trim taken out) as angles; nan = not read yet."""
        trim, cal = self.lab.robot.tonyd_calibration().get("trim") or {}, self.lab.cal
        zero = np.array([cal.to_deg(s, trim.get(s, 0)) for s in SIDS])
        per_count = np.array([cal.to_deg(s, 1) - cal.to_deg(s, 0) for s in SIDS])
        return np.where(counts == UNKNOWN, np.nan, zero + per_count * counts)
