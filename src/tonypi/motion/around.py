"""He turns with his whole body, to look around or to somebody: his neck cannot turn, and further than 35 degrees it
never could.

    from tonypi.motion.around import face, look_around, turn_by
    got = look_around(BodyClient())           # about 25 s: ahead, 40 degrees to the left, to the right, and back
    got.wide                                  # all that in one picture (height x width x 3, BGR), 170 degrees wide
    got.why                                   # why he saw less than that, or None
    turn_by(BodyClient(), 45)                 # 45 degrees to the left, 7 s
    face(BodyClient(), look)                  # to whoever is there; look(jpeg).people says where (companion/sight.py)

The wide picture has a scale: 0 is where he looked when he began, and looks again now; "30 left" is what he faces after
turning 30 degrees to the left, two counts of `turn_left`. Straight things stay upright in it, whatever he leaned.

He turns with the everyday moves, so everything that watches over them does here too: his cable, the stop, his balance.
Whoever sends him somewhere else meanwhile, or stops him, ends it. Turns come out a little different every time; he goes
by his gyro and corrects until he is close enough.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from tonypi.core import bus
from tonypi.core.client import BodyClient, BodyError
from tonypi.core.feed import Eye
from tonypi.motion.library import REPO_DATA_DIR

STOPS = (0, 40, -40)  # degrees from where he begins, + = left
SEARCH = (0, 60, -60)  # the same when he looks for somebody: people he sees about 40 degrees to each side
NEAR_DEG = 9.0  # close enough: less than one count of a turn
TRIES, MOST = 3, 4  # turns that may miss for one goal, and counts in one turn
QUIET_S, PICTURE_S = 0.7, 3.0  # he stands still before a picture; so long he waits for one
NEXT_S = 5.0  # he keeps his knees bent so long after a turn: somebody looks at his picture, then he turns on
UPRIGHT_DEG = 20.0  # leaning more than this he gets up before he looks
PX_PER_DEG, UP_DEG, DOWN_DEG, SIDE_DEG = 6, 40, 35, 45  # of the wide picture; so far to a side his lens is good
EDGE = 1.3  # further out than this (squared, in units of the focal length) the lens data is not to be trusted
SCALE_PX, INK, PAPER = 26, (40, 40, 40), (235, 235, 235)


@dataclass
class View:
    """What he saw at one stop."""

    bgr: np.ndarray | None
    heading: float  # degrees from where he began, + = left
    up: tuple = (-1.0, 0.0, 0.0)  # which way is up for his balance sensor (x down, y right, z backward)
    tilt: float = 0.0  # of his head, degrees, + = up


LEVEL = View(None, 0.0)


@dataclass
class Around:
    views: list[View] = field(default_factory=list)
    why: str | None = None  # why he did not see everything, or is not back
    heading: float = 0.0  # where he looks now, degrees from where he began

    @property
    def wide(self) -> np.ndarray | None:
        return wide(self.views) if self.views else None


@dataclass
class Faced:
    found: bool  # somebody is there
    turned_deg: float = 0.0  # so far he turned, + = left
    why: str | None = None  # why he does not look at them now, or did not look everywhere
    person: dict | None = None  # what the look said about them


class Ended(Exception):
    """Somebody stopped him, sent him elsewhere, or he fell: nothing more of this."""


class Turning:
    """Turns by his gyro. Degrees count from where he looked at the beginning, + = left. may_turn is asked before every
    turn and raises BodyError when there is no room."""

    def __init__(self, body: BodyClient, may_turn: Callable[[], None] = lambda: None) -> None:
        self.body, self.may_turn = body, may_turn
        self.per_count = {way: measured(f"turn_{way}") for way in ("left", "right")}
        self._began, self._job, self._since = _now(body).heading, _now(body).job, time.monotonic()

    @property
    def heading(self) -> float:
        return _now(self.body).heading - self._began

    def act(self, move: str, count: int = 1) -> None:
        others = bus.recent("moved", n=1, max_age_s=time.monotonic() - self._since)
        if _now(self.body).job not in (0, self._job) or any(e.data["job"] != self._job for e in others):
            raise Ended("I was given something else to do")
        job = self.body.act(move, count, wait=True, hold_s=NEXT_S)
        self._job, self._since = job["id"], time.monotonic()
        if job["state"] != "done":
            raise Ended(job.get("error") or f"{move} was {job['state']}")

    def to(self, goal: float) -> None:
        """BodyError when he may not turn there (his cable, no room, told to stop), Ended when somebody ended it."""
        left = TRIES
        while left and abs(off := goal - self.heading) >= NEAR_DEG:
            way = "left" if off > 0 else "right"
            self.may_turn()
            count, was = max(1, round(abs(off) / self.per_count[way])), self.heading
            left -= count <= MOST  # a long way takes as many turns as it takes
            self.act(f"turn_{way}", count := min(MOST, count))
            if (went := abs(self.heading - was) / count) > 4:  # his carpet may be another one than in the simulator
                self.per_count[way] = went

    def view(self) -> View:
        """What he sees now, standing still."""
        time.sleep(QUIET_S)
        eye, since = Eye("head"), time.monotonic()
        while (frame := eye.latest()) is None or frame.mono < since or frame.meta.get("head_moving"):
            if time.monotonic() > since + PICTURE_S:
                raise BodyError("the camera in my head gives no picture")
            time.sleep(0.03)
        tilt = (frame.meta.get("head_deg") or {}).get("tilt") if frame.meta.get("head_pose_known", True) else None
        # he goes on turning a little as he settles
        return View(frame.bgr, self.heading, tuple(_now(self.body).up), float(tilt or 0.0))


def look_around(body: BodyClient, stops: Sequence[float] = STOPS,
                may_turn: Callable[[], None] = lambda: None) -> Around:
    """Stand, turn to each of `stops` and back, with a picture at each. What went wrong is in `why`; he turns back
    unless he was stopped or fell."""
    out, turning = Around(), Turning(body, may_turn)
    try:
        try:
            turning.act("ready")  # every picture from the same height
            for stop in stops:
                turning.to(stop)
                out.views.append(turning.view())
        except BodyError as e:
            out.why = str(e)
        turning.to(0.0)
    except Ended as e:
        out.why = str(e)
    except BodyError as e:
        out.why = out.why or str(e)
    out.heading = round(turning.heading, 1)
    return out


def turn_by(body: BodyClient, deg: float, may_turn: Callable[[], None] = lambda: None) -> tuple[float, str | None]:
    """Turn by so many degrees, + = left, as closely as his steps allow (NEAR_DEG). How far he turned, and why not all
    of it, or None."""
    turning, why = Turning(body, may_turn), None
    try:
        turning.to(deg)
    except (BodyError, Ended) as e:
        why = str(e)
    return round(turning.heading, 1), why


def face(body: BodyClient, look: Callable[[bytes], object], x: float | None = None,
         may_turn: Callable[[], None] = lambda: None) -> Faced:
    """Turn to somebody, best to one who looks at him. look(jpeg) says who is in the picture: `.people`, each with "x"
    from 0, left, to 1, right, and perhaps "facing" and "distance_m". Nobody ahead: he looks to the left and to the
    right, up to 40 s, and turns back when nobody is there. x: where in his picture he saw them a moment ago."""
    return find(Turning(body, may_turn), look, x)


def find(turning: Turning, look: Callable[[bytes], object], x: float | None = None) -> Faced:
    """`face`, as the beginning of something longer."""
    out, goal = Faced(x is not None), None if x is None else turning.heading + bearing(x)
    try:
        if goal is None and _now(turning.body).tilt > UPRIGHT_DEG:
            turning.act("stand")
        for stop in SEARCH if goal is None else ():
            try:
                turning.to(stop)
            except BodyError as e:  # no room on this side, perhaps on the other
                out.why = str(e)
                continue
            view = turning.view()
            if people := look(_jpeg(view)).people:
                out.person = min(people, key=lambda p: (not p.get("facing"), p.get("distance_m") or 99.0))
                out.found, out.why, goal = True, None, view.heading + bearing(out.person["x"], view)
                break
        turning.to(goal or 0.0)
    except (BodyError, Ended) as e:
        out.why = str(e)
    out.turned_deg = round(turning.heading, 1)
    return out


def _now(body: BodyClient):
    if (s := body.now()) is None:
        raise BodyError("my body does not answer")
    return s


def measured(move: str) -> float:
    """How far one count of a walk (metres) or a turn (degrees) takes him in the simulator."""
    went = json.loads((REPO_DATA_DIR / "moves" / f"{move}.json").read_text())["verified"]["travel"]
    far = abs(went["turn_deg"]) if move.startswith("turn") else math.hypot(went["forward_m"], went["left_m"])
    return far / went["steps"]


def _jpeg(view: View) -> bytes:
    import cv2

    return cv2.imencode(".jpg", view.bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


# ---- one picture of all ----------------------------------------------------------------------------------------------


def _lens() -> tuple[np.ndarray, np.ndarray]:
    data = np.load(REPO_DATA_DIR / "camera_calibration.npz")
    return data["mtx_array"], data["dist_array"].ravel()


def _axes(view: View) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ahead (level), to his right, and up, in camera axes: x right, y down, z ahead."""
    t, (down, right, back) = math.radians(view.tilt), view.up
    nod = np.array([[1, 0, 0], [0, math.cos(t), math.sin(t)], [0, -math.sin(t), math.cos(t)]])
    up = nod @ (right, down, -back)
    up = up / np.linalg.norm(up)
    ahead = nod[:, 2] - (nod[:, 2] @ up) * up
    ahead /= np.linalg.norm(ahead)
    return ahead, np.cross(ahead, up), up


def bearing(x: float, view: View | None = None, y: float = 0.5) -> float:
    """How far to the left (degrees, to the right is negative) something is that he sees there in his picture: x from
    0, left, to 1, right, y from 0, top, to 1, bottom. view: with his lean and his head's tilt; without it both are
    level."""
    import cv2

    ahead, aside, _ = _axes(view or LEVEL)
    ray = np.append(cv2.undistortPoints(np.array([[[x * 640, y * 480]]], np.float64), *_lens()).ravel(), 1.0)
    return -math.degrees(math.atan2(ray @ aside, ray @ ahead))


def pixels(view: View, left_deg: np.ndarray, up_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where in his picture he sees these directions (degrees to the left of where he began, degrees above the
    horizon): x, y, and whether he sees them at all."""
    ahead, aside, up = _axes(view)
    a, e = np.radians(left_deg - view.heading), np.radians(up_deg)
    d = (np.cos(e) * np.cos(a))[..., None] * ahead - (np.cos(e) * np.sin(a))[..., None] * aside
    d = d + np.sin(e)[..., None] * up
    z = np.maximum(d[..., 2], 1e-3)
    x, y = d[..., 0] / z, d[..., 1] / z
    ((fx, _, cx), (_, fy, cy), _), (k1, k2, p1, p2, k3) = _lens()
    r2 = x * x + y * y
    bent = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    u = fx * (x * bent + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + cx
    v = fy * (y * bent + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + cy
    height, width = view.bgr.shape[:2]
    seen = (d[..., 2] > 0.1) & (r2 < EDGE) & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
    return u, v, seen


def wide(views: list[View]) -> np.ndarray:
    """All pictures in one, left is left, with a scale in degrees on top. Where two overlap, the one that looks there
    more directly counts more."""
    import cv2

    first, last = max(v.heading for v in views) + SIDE_DEG, min(v.heading for v in views) - SIDE_DEG
    left = np.arange(first, last, -1 / PX_PER_DEG)
    left_deg, up_deg = np.meshgrid(left, np.arange(UP_DEG, -DOWN_DEG, -1 / PX_PER_DEG))
    total, weight = np.zeros((*left_deg.shape, 3), np.float32), np.zeros(left_deg.shape, np.float32)
    for view in views:
        u, v, seen = pixels(view, left_deg, up_deg)
        w = np.where(seen, np.maximum(1 - np.abs(left_deg - view.heading) / 60, 0.05) ** 6, 0).astype(np.float32)
        total += w[..., None] * cv2.remap(view.bgr, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
        weight += w
    rows = np.flatnonzero((weight > 0).mean(1) > 0.5)
    rows = slice(rows[0], rows[-1] + 1) if len(rows) else slice(None)
    out = (total[rows] / np.maximum(weight[rows], 1e-6)[..., None]).round().astype(np.uint8)
    scale = np.full((SCALE_PX, out.shape[1], 3), PAPER, np.uint8)
    for deg in range(math.ceil(last / 15) * 15, math.floor(first / 15) * 15 + 1, 15):
        x, text = round((first - deg) * PX_PER_DEG), str(abs(deg)) + (" left" if deg > 0 else " right" if deg else "")
        cv2.line(scale, (x, SCALE_PX - 7), (x, SCALE_PX), INK, 1)
        half = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0] // 2
        cv2.putText(scale, text, (x - half, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, INK, 1, cv2.LINE_AA)
    return np.concatenate([scale, out])
