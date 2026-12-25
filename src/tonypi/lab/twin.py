"""The simulator beside the body: what will this move do, and was that right?

When a move starts, tonyd publishes `moving` with its servo frames. The twin plays them ahead, much faster than the body
does, in a few dozen of the worlds Tony may be in, and publishes

    foreseen  {"job", "move", "p_fall", "in_s", "turn_deg", "tilt_deg"}     when a fall is not unlikely
    compared  {"job", "move", "expected": {...}, "real": {...}, "surprise", "late_ms"}     a second after the job, or
                                                                                           when another one begins
    learned   {"what", "text", "believes", "give_or_take", "before", "unit"}     when that changed what he knows of himself

Then the worlds that went like the real one become more likely (worlds.Belief): where he leaned and turned the same way
and his joints gave way as much, moment by moment. So every move he makes teaches him how stiffly his servos hold, how
slippery his floor is, how much he leans and where his weight sits, and the gate and his dreams use that. A walk is
steered, so every world does it in its own rhythm and there are no moments to compare. But how far each joint gives way
on average while he walks says where his weight sits better than anything else: two steps on the spot are enough to know
it to 3 mm. A surprise above 3 (standard
deviations) means that no world explains it: somebody held him, a cable, a broken servo. The second after a move counts
too, because that is when a weak Tony on a soft floor tips over: slowly, with the last pose already reached.

The body is always a little later than the simulator: a command crosses the servo bus, a reading comes back over it, and
nobody knows how long a servo itself takes to start. A joint that is late looks like one that gives way, so every world
is compared at the delay that suits it best (`late_ms`), and says by how far his joints and his balance are off then.
"""

from __future__ import annotations

import ctypes
import logging
import threading
import time

import numpy as np

from tonypi.core import bus
from tonypi.core.feed import UNKNOWN, flags

from . import gate
from .gate import FALL_DEG
from .moves import balanced
from .physics import SIDS, Program
from .sim import controller

log = logging.getLogger(__name__)
WORLDS = 32
TELL = 0.25  # share of the worlds in which he falls from which on it is worth saying
LEAN_SD, TURN_SD, ROCK_SD, JOINT_SD = 2.5, 6.0, 1.0, 0.4  # how far a right world is usually off (degrees)
MOMENTS, FLOOR = 10.0, 0.4  # the course of one move is worth so many independent looks; no world fits better than this
COMMAND_S, READING_S = 0.00087, 0.002  # a frame reaches one servo after the other; a reading is older than it seems
LATE_S = np.arange(0, 0.0651, 0.005)  # how long the servos may take on top of that
KEEP_S = 9.0  # tonyd keeps real samples a little longer than this
KEEP = 4  # jobs
HELD = flags(held=True)


def give_back() -> None:
    """The memory of all those worlds, to the system. glibc keeps it otherwise: 200 MB after some walks."""
    if trim := getattr(ctypes.CDLL(None), "malloc_trim", None):
        trim(0)


def _between(x: np.ndarray, at: np.ndarray) -> np.ndarray:
    """x [world, moment, k] at the moments `at`: [rows], or [rows, k] when each of the k has its own."""
    at = np.minimum(at if at.ndim == 2 else at[:, None], x.shape[1] - 1.001)
    i, k = at.astype(int), np.arange(x.shape[2])
    return x[:, i, k] + (at - i) * (x[:, i + 1, k] - x[:, i, k])


def degrees(lab, counts: np.ndarray) -> np.ndarray:
    """Joint positions as in the feed (servo counts, calibration trim taken out) as angles; nan = not read yet."""
    trim, cal = lab.trim(), lab.cal
    zero = np.array([cal.to_deg(s, trim.get(s, 0)) for s in SIDS])
    per_count = np.array([cal.to_deg(s, 1) - cal.to_deg(s, 0) for s in SIDS])
    return np.where(counts == UNKNOWN, np.nan, zero + per_count * counts)


def play(lab, d: dict, state: np.ndarray, held: np.ndarray, worlds: list, models: list) -> tuple:
    """What a `moving` event tells his servos, done in these worlds by simulated Tonys that begin in `state` and hold
    `held` (degrees): the trace, and what they hold then. A walk and a balanced move each of them steers by himself."""
    p, begin = lab.world.physics, dict(zip(SIDS, held))
    poses = lab.in_degrees(d.get("frames") or [], begin)
    if poses:
        held = np.array([poses[-1]["pose"][s] for s in SIDS])
    if "gait" in d or "balance" in d:
        from tonypi.motion import gait

        steered = lambda: (gait.MOVES[d["gait"]](d["count"]) if "gait" in d else  # noqa: E731
                           balanced(poses, begin, d["balance"]))
        return p.steer(state, [controller(steered(), lab.cal) for _ in worlds], worlds, models, gait.FRAME_S, settle_s=0.0), held
    return p.run(state, [Program.of(poses, p.dt)] * len(worlds), worlds, models, settle_s=0.0), held


class Twin:
    def __init__(self, lab) -> None:
        self.lab, self.p, self.jobs = lab, lab.world.physics, {}
        self.over: dict | None = None  # the job that is over, for as long as he may still tip over
        self.every = max(1, round(0.01 / self.p.dt))  # simulation steps between two moments that are kept
        self._sub = bus.subscribe("moving", "moved", "falling")
        threading.Thread(target=self._loop, name="twin", daemon=True).start()

    def close(self) -> None:
        self._sub.close()

    def _loop(self) -> None:
        while not self._sub.closed:
            ev = self._sub.get(None if self.over is None else max(0.0, self.over["until"] - time.monotonic()))
            try:
                if ev is not None and ev.topic == "moving":
                    self.ahead(ev.data, ev.mono)  # first, because it is about to happen
                    self.learn(ev.mono)
                    continue
                if ev is not None and ev.topic == "falling":
                    self.learn(ev.mono)
                    self.falls(ev.mono)
                    continue
                self.learn()
                if ev is None:
                    give_back()
                else:
                    self.after(ev.data, ev.mono)
            except Exception:
                log.exception("the twin lost track of %s", ev and ev.data.get("move"))
                self.over = None
                if ev is not None:
                    self.jobs.pop(ev.data.get("job"), None)

    # ---- before -----------------------------------------------------------------------------------------------------

    def _begin(self, began: float) -> dict | None:
        """The body as it was right before the move, in many worlds. By now his servos have the first frame, so asking for
        his pose would be too late. None when he was not standing: rolling on the floor is chaos."""
        rows = self.lab.feed.window(2.0)
        rows = rows[rows["mono"] <= began]
        if not len(rows) or (was := rows[-1])["tilt"] > gate.UPRIGHT_DEG:
            return None
        q = np.radians(degrees(self.lab, np.where(was["goals"] == UNKNOWN, was["joints"], was["goals"])))
        if np.isnan(q).any():
            return None
        idx, worlds = self.lab.belief.suspects(WORLDS)
        models = [self.p.variant(w) for w in worlds]
        n = len(worlds)
        return {"idx": idx, "worlds": worlds, "models": models, "state": self.p.settle(q, worlds, models, seconds=0.2),
                "goal": np.degrees(q), "tilt": np.zeros(n), "turn": np.zeros(n), "parts": [], "walks": [], "down": False,
                "to_floor": False, "hold": None, "ends": None, "felt": None}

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
        trace, job["goal"] = play(self.lab, d, job["state"], job["goal"], worlds, job["models"])
        tilt = np.nan_to_num(trace.tilt, nan=180.0)
        job["state"], job["tilt"] = trace.end, np.maximum(job["tilt"], tilt.max(1))
        job["hold"] = trace.final_goal - np.radians([w.offsets for w in worlds])
        job["ends"] = None if "gait" in d else began + tilt.shape[1] * self.p.dt
        job["turn"] = job["turn"] + np.nan_to_num(trace.yaw()[:, -1])
        fell = tilt.max(1) > FALL_DEG
        if fell.mean() >= TELL and not job["to_floor"]:
            left = began + float(np.median(np.argmax(tilt[fell] > FALL_DEG, 1))) * self.p.dt - time.monotonic()
            if left > 0:
                bus.publish("foreseen", {"job": d["job"], "move": d["move"], "p_fall": round(float(fell.mean()), 2),
                                         "in_s": round(left, 2), **self._expects(job)})
        if "gait" in d:
            job["walks"].append((began, *self._walked(trace)))
        else:
            k = slice(None, None, self.every)
            job["parts"].append((began, trace.up[:, k], np.degrees(trace.joints[:, k])))

    def _walked(self, trace) -> tuple[np.ndarray, np.ndarray]:
        """How he leans in every world of a walk [world, 2] and how far his joints give way [world, 16], in degrees and
        on average for as long as he is upright."""
        lean, gives = [], []
        for up, q, tilt, told in zip(trace.up, trace.joints, trace.tilt, trace.programs):
            tips = np.flatnonzero(tilt[:told.ends[-1]] > gate.UPRIGHT_DEG)
            n = max(1, np.searchsorted(told.ends, tips[0])) if len(tips) else len(told.ends)  # frames
            lean.append(up[:told.ends[n - 1], 1:].mean(0))
            gives.append(q[:told.ends[n - 1]].mean(0) - told.goals[:n].mean(0))
        return np.degrees(lean), np.degrees(gives)

    def falls(self, when: float) -> None:
        """His servos have just let go. What he felt until then is what tells why, and when he is up again and the job
        is over, the feed no longer knows it."""
        job = next(reversed(self.jobs.values()), None)
        if job is not None and not job["down"] and job["felt"] is None:
            rows = self.lab.feed.window(KEEP_S)
            job["felt"] = rows[rows["mono"] <= when]

    def _fell(self, job: dict) -> np.ndarray:
        """In which worlds he fell. Lying down on purpose is no fall."""
        return (job["tilt"] > FALL_DEG) & (not job["to_floor"])

    def _expects(self, job: dict) -> dict:
        w = self.lab.belief.weights[job["idx"]]
        up = ~self._fell(job)
        mean = lambda x: round(float(np.average(x[up], weights=w[up])), 1) if up.any() else None  # noqa: E731
        return {"turn_deg": mean(job["turn"]), "tilt_deg": mean(job["tilt"])}

    # ---- after ------------------------------------------------------------------------------------------------------

    def after(self, d: dict, ended: float) -> None:
        """The job is over. If he stands, every world holds the last pose for another second."""
        job, guard = self.jobs.pop(d["job"], None), d.get("guard")
        if job is None or d.get("result") not in ("done", "failed") or d.get("max_tilt_deg") is None:
            return
        fell = not job["to_floor"] and (bool(d.get("recoveries")) or d["max_tilt_deg"] > FALL_DEG or guard == "tilt")
        if not fell and guard not in (None, "tilt"):  # heat, his battery or his cables cut it short: in no world did they
            return
        job |= {"d": d, "ended": ended, "until": ended, "still": None, "fell": fell}
        if d["result"] == "done" and not (job["fell"] or job["to_floor"] or job["down"] or job["hold"] is None):
            began = job["ends"] or ended  # nobody knows when a walk is through but he himself
            trace = self.p.run(job["state"], [Program(np.array([1]), q[None]) for q in job["hold"]], job["worlds"],
                               job["models"], settle_s=max(0.0, ended - began) + gate.SETTLES_S)
            k = slice(None, None, self.every)
            job |= {"until": ended + gate.SETTLES_S, "still": (began, np.nan_to_num(trace.tilt, nan=180.0))}
            if job["parts"]:
                job["parts"].append((began, trace.up[:, k], np.degrees(trace.joints[:, k])))
        self.over = job

    def learn(self, until: float = np.inf) -> None:
        """Compare what is over with every world. until: when something else began."""
        job, self.over = self.over, None
        if job is None:
            return
        rows = self.lab.feed.window(KEEP_S) if job["felt"] is None else job["felt"]
        rows = rows[rows["mono"] <= min(until, job["until"])]
        d, fell, real_fell, after = job["d"], self._fell(job), job["fell"], rows["mono"] > job["ended"]
        if (rows["flags"][after] & HELD).any():
            rows = rows[~after]  # somebody has picked him up: that second says nothing
        elif after.any():
            began, tilt = job["still"]
            tilt = tilt[:, :1 + int((rows["mono"][-1] - began) / self.p.dt)]
            tips = lambda x: (x.max(-1) > FALL_DEG) | (x[..., -1] > gate.UPRIGHT_DEG)  # noqa: E731
            fell, real_fell = fell | tips(tilt), bool(tips(rows["tilt"][after]))
        missed = fell != real_fell
        once = np.where(missed & ~missed.all(), 20.0, 0.0)  # when he falls in none of them, that says nothing about them
        if not (real_fell or job["to_floor"]):  # how he lands is chance
            once = once + ((job["turn"] - (d.get("turn_deg") or 0.0)) / TURN_SD) ** 2
        lean, course, late = self._off(job, rows[::5])
        once, best = once + lean, float(course.min())
        # nobody knows how good the model is, so the course counts by how much worse a world is than the best one
        self.lab.belief.learn(job["idx"], np.sqrt(once + MOMENTS * (course - best) / max(best, FLOOR)))
        for news in self.lab.belief.news():
            bus.publish("learned", news)
        expected = self._expects(job) | {"p_fall": round(float(fell.mean()), 2)}
        bus.publish("compared", {"job": d["job"], "move": d["move"], "expected": expected,
                                 "surprise": round(float(((once + 20 * missed.all() + course) / 2).min()) ** 0.5, 1),
                                 "late_ms": round(1000 * float(late[course.argmin()])),
                                 "real": {"turn_deg": d.get("turn_deg"), "tilt_deg": d["max_tilt_deg"], "fell": real_fell}})

    def _off(self, job: dict, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """How far every world was from what the body felt: how he leaned on average (his joints are a little off, and
        the floor slopes), and the course of the move, how his joints gave way and how he rocked. Squares, about 1 for a
        right world. And the delay (seconds) at which its course fits best."""
        n, starts = len(job["worlds"]), sorted(part[0] for part in job["parts"] + job["walks"])
        rows = rows[rows["mono"] > starts[0]] if starts else rows  # before that he may have got up
        fallen = np.flatnonzero(rows["tilt"] > FALL_DEG)
        rows = rows[:fallen[0]] if len(fallen) else rows
        real, dt = degrees(self.lab, rows["joints"]), self.p.dt
        looks = []  # (how many readings, lean, course, delay)
        for began, lean, gives in job["walks"]:
            here = (rows["mono"] > began) & (rows["mono"] <= min([t for t in starts if t > began], default=job["ended"]))
            tips = np.flatnonzero(here & (rows["tilt"] > gate.UPRIGHT_DEG))
            here[tips[0] if len(tips) else len(here):] = False
            gave = real[here] - degrees(self.lab, rows["goals"][here])
            if np.isfinite(gave).any(0).all():
                felt = np.degrees(rows["up"][here, 1:].mean(0))
                looks.append((here.sum(), ((lean - felt) ** 2).sum(-1) / LEAN_SD ** 2,
                              ((gives - np.nanmean(gave, 0)) ** 2).mean(-1) / JOINT_SD ** 2, np.zeros(n)))
        parts = []
        for began, up, angles in job["parts"]:
            since = rows["mono"] - began
            here = (since > 0) & (since < up.shape[1] * self.every * dt)
            read = since[here, None] - rows["joint_age"][here] - READING_S - COMMAND_S * np.arange(1, 17)
            parts.append((since[here], up[..., 1:], rows["up"][here, 1:], read, angles, real[here]))
        if many := sum(len(p[0]) for p in parts):
            looks.append((many, *self._moments(parts, n)))
        if not looks:
            return np.zeros(n), np.zeros(n), np.zeros(n)
        weights, *numbers = zip(*looks)
        return tuple(np.average(np.nan_to_num(x, nan=100.0), axis=0, weights=weights) for x in numbers)

    def _moments(self, parts: list, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The same for parts of a move that every world does in the same rhythm, moment by moment."""
        dt = self.p.dt
        moment = lambda t, late: np.maximum((t - late) / dt - 1, 0) / self.every  # noqa: E731  the first is one step in
        fits = []
        for late in LATE_S:
            leans = np.degrees(np.concatenate([_between(up, moment(t, late)) - felt for t, up, felt, *_ in parts], 1))
            joints = np.concatenate([_between(angles, moment(t, late)) - was for *_, t, angles, was in parts], 1)
            mean = leans.mean(1)
            rocking = ((leans - mean[:, None]) ** 2).sum(-1).mean(1) / ROCK_SD ** 2
            giving = np.nanmean(joints ** 2, (1, 2)) / JOINT_SD ** 2
            fits.append(((mean ** 2).sum(-1) / LEAN_SD ** 2, (rocking + giving) / 2))
        lean, course = np.nan_to_num(np.moveaxis(fits, 1, 0), nan=100.0)
        best = course.argmin(0), np.arange(n)
        return lean[best], course[best], LATE_S[best[0]]
