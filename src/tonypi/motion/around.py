"""He looks around, or turns to somebody.

    from tonypi.motion.around import STOPS, face, look_around, turn_by
    got = look_around(BodyClient())           # about 10 s: ahead, his head to the left, to the right, and back
    got.wide                                  # all that in one picture (height x width x 3, BGR), 122 degrees wide
    got.why                                   # why he saw less than that, or None
    look_around(BodyClient(), STOPS)          # the same with his whole body: 26 s and some steps for 170 degrees
    turn_by(BodyClient(), 45)                 # 45 degrees to the left, 6 s
    face(BodyClient(), look)                  # to whoever is there; look(jpeg).people says where (companion/sight.py)

The wide picture has a scale: 0 is where he looked when he began, and looks again now; "30 left" is what he faces after
turning 30 degrees to the left, two counts of `turn_left`. Straight things stay upright in it, whatever he leaned.

His neck may turn 20 degrees to each side, or as far as he has found out, in small steps that the camera checks
(motion/neck.py), and not at all while its servo is off or locked. Then, and for anything further to the side, he
turns with his everyday moves, so everything that watches over them does here too: his cable, the stop, his balance.
Whoever sends him somewhere else meanwhile, or stops him, ends it. Turns come out a little different every time; he
goes by his gyro and corrects until he is close enough.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field

import numpy as np

from tonypi.core import bus
from tonypi.core.client import BodyClient, BodyError
from tonypi.core.feed import Eye
from tonypi.motion import neck
from tonypi.motion.library import REPO_DATA_DIR

GLANCES = (0, 16, -16)  # of his head, degrees, + = left: four of its small steps to each side, short of its limit
LOOK_S, THERE_DEG = 15.0, 3.0  # so long a look may take, and so close it has arrived
STOPS = (0, 40, -40)  # of his whole body, degrees from where he begins, + = left
SEARCH = (0, 60, -60)  # the same when he looks for somebody: people he sees about 40 degrees to each side
NEAR_DEG = 9.0  # close enough: less than one count of a turn
TRIES, MOST = 3, 4  # turns that may miss for one goal, and counts in one turn
SLIPS_DEG = 4.0  # a count that turns him by no more than this has got him nowhere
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
    heading: float  # of his eyes, degrees from where he began, + = left
    up: tuple = (-1.0, 0.0, 0.0)  # which way is up for his balance sensor (x down, y right, z backward)
    tilt: float = 0.0  # of his head, degrees, + = up
    pan: float = 0.0  # the same, + = left: his body faces heading - pan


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
    """Turns by his gyro, and looks. Degrees count from where he faced at the beginning, + = left. may_turn is asked
    before every turn and raises BodyError when there is no room."""

    def __init__(self, body: BodyClient, may_turn: Callable[[], None] = lambda: None) -> None:
        self.body, self.may_turn = body, may_turn
        self.per_count = {way: measured(f"turn_{way}") for way in ("left", "right")}
        self._began, self._job, self._since = _now(body).heading, _now(body).job, time.monotonic()
        self._asked = time.time()
        self.neck_turns = "pan" not in body.tonyd.state()["head"]["locked"]  # what is switched off counts as locked
        self._head: dict | None = None  # where he was last told to look, by this
        self.level = max(0.0, _now(body).head[1])  # so high he holds his head to see people, degrees, + = up
        self._bent = 0.0  # until then he keeps his knees bent

    @property
    def heading(self) -> float:
        return _now(self.body).heading - self._began

    @property
    def pan(self) -> float:
        """So far his head is turned, degrees, + = left. A neck that may not turn hangs straight."""
        return _now(self.body).head[0] if self.neck_turns else 0.0

    @property
    def tilt(self) -> float:
        return _now(self.body).head[1]

    def _still_mine(self) -> None:
        others = [e for e in bus.recent("moved", n=1, max_age_s=time.monotonic() - self._since)
                  if e.data["job"] != self._job  # what he did before this may be told a moment late
                  and e.data.get("t_start", self._asked) >= self._asked]
        if others or _now(self.body).job not in (0, self._job):
            raise Ended("I was given something else to do")

    def act(self, move: str, count: int = 1, hold_s: float = NEXT_S) -> dict:
        """What the job says when it is done."""
        self._still_mine()
        job = self.body.act(move, count, wait=True, hold_s=hold_s)
        self._job, self._since = job["id"], time.monotonic()
        if job["state"] != "done":
            raise Ended(job.get("error") or f"{move} was {job['state']}")
        self._bent = self._since + hold_s
        return job

    def bend(self, hold_s: float = NEXT_S) -> None:
        """He stands with his knees bent, as after every step, and for a while: every picture from the same height."""
        if self._bent - time.monotonic() < NEXT_S / 2:
            self.act("ready", hold_s=hold_s)

    def to(self, goal: float) -> None:
        """BodyError when he may not turn there (his cable, no room, told to stop) or does not get round, Ended when
        somebody ended it."""
        left = TRIES
        while left and abs(off := goal - self.heading) >= NEAR_DEG:
            way = "left" if off > 0 else "right"
            self.may_turn()
            count, was = max(1, round(abs(off) / self.per_count[way])), self.heading
            self.act(f"turn_{way}", took := min(MOST, count))
            went = (self.heading - was) / took * (1 if off > 0 else -1)
            if went > SLIPS_DEG:
                self.per_count[way] = went  # his carpet may be another one than in the simulator
            left -= count <= MOST or went <= SLIPS_DEG  # a long way takes as many turns as it takes, if he gets on
            if went < 0:  # downhill on a slippery floor
                break
        if abs(goal - self.heading) > 2 * NEAR_DEG:
            raise BodyError("my feet slip on this floor, and I don't get round")

    def view(self) -> View:
        """What he sees now, standing still."""
        time.sleep(QUIET_S)
        return self._seen()

    def glance(self, pan: float | None = None, tilt: float | None = None) -> View:
        """What he sees with his head turned so far, + = left, or held so high, + = up; the body does nothing for it.
        BodyError when his neck cannot get there, Ended when somebody else wants his head or his body meanwhile, or stops
        him."""
        self._still_mine()
        asked = {axis: deg for axis, deg in (("pan", pan), ("tilt", tilt)) if deg is not None}
        if self._head not in (None, self.body.tonyd.state()["head"]["goal_deg"]):
            raise Ended("I was told to look somewhere else")
        self._seen()  # whoever moves his head just now ends first, and without a camera his neck stays still
        with bus.subscribe("looked") as ends:
            self._head = {axis: round(deg, 1) for axis, deg in self.body.look(**asked).items()}
            end = ends.get(LOOK_S)
        if end is None:
            raise BodyError("my neck does not answer")
        if "stop" in (why := end.data["why"]):  # "stopped", or "overruled by a stop or a newer head command"
            raise Ended("I was told to stop, or to look somewhere else")
        if any(abs(end.data[axis] - deg) > THERE_DEG for axis, deg in asked.items()):
            raise BodyError(why)
        return self._seen()

    def straighten(self) -> None:
        """Somebody asked him to look aside a moment ago, or he has looked at the floor: who turns with his body looks
        ahead, and as high as before."""
        aside, low = abs(self.pan) > THERE_DEG, abs(self.tilt - self.level) > THERE_DEG
        if aside or low:
            with suppress(BodyError):
                self.glance(0.0 if aside else None, self.level if low else None)

    def _seen(self) -> View:
        eye, since = Eye("head"), time.monotonic()
        while (frame := eye.latest()) is None or frame.mono < since or frame.meta.get("head_moving"):
            if time.monotonic() > since + PICTURE_S:
                raise BodyError("the camera in my head gives no picture")
            time.sleep(0.03)
        s, pan = _now(self.body), self.pan
        return View(frame.bgr, s.heading - self._began + pan, tuple(s.up), s.head[1], pan)


def look_around(body: BodyClient, stops: Sequence[float] = (), may_turn: Callable[[], None] = lambda: None) -> Around:
    """A picture ahead, one to the left and one to the right, by his head alone. With `stops`, or while his neck may not
    turn, he turns to each of them with his whole body (STOPS), and back. What went wrong is in `why`; he looks ahead
    again unless he was stopped, fell or was given something else to do."""
    out, turning = Around(), Turning(body, may_turn)
    if turning.neck_turns and not stops:
        return _by_head(turning, out)
    try:
        try:
            turning.straighten()
            turning.bend()
            for stop in stops or STOPS:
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


def _by_head(turning: Turning, out: Around) -> Around:
    try:
        try:
            if (s := _now(turning.body)).busy or s.tilt > UPRIGHT_DEG:
                turning.act("stand")
            for pan in GLANCES:
                out.views.append(turning.glance(pan))
        except BodyError as e:
            out.why = str(e)
        turning.glance(0.0)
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
    out, goal = Faced(x is not None), None if x is None else turning.heading + turning.pan + bearing(x)
    try:
        turning.straighten()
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
    """Where he looks (level), to the right of that, and up, in camera axes: x right, y down, z ahead."""
    torso, (down, right, back), pan = neck.axes(view.pan, view.tilt).T, view.up, math.radians(view.pan)
    up = torso @ (-back, -right, -down)  # his torso's axes: ahead, left, up
    up = up / np.linalg.norm(up)
    ahead = torso[:, 0] - (torso[:, 0] @ up) * up
    ahead /= np.linalg.norm(ahead)
    ahead = math.cos(pan) * ahead - math.sin(pan) * np.cross(ahead, up)
    return ahead, np.cross(ahead, up), up


def bearing(x: float, view: View | None = None, y: float = 0.5) -> float:
    """How far to the left (degrees, to the right is negative) of where he looks something is that he sees there in his
    picture: x from 0, left, to 1, right, y from 0, top, to 1, bottom. view: with his lean and his head's tilt; without
    it both are level."""
    return sight(x, y, view or LEVEL)[0]


def sight(x: float, y: float, view: View) -> tuple[float, float]:
    """In which direction he sees that: `bearing`, and how many degrees above the horizon."""
    import cv2

    ahead, aside, up = _axes(view)
    ray = np.append(cv2.undistortPoints(np.array([[[x * 640, y * 480]]], np.float64), *_lens()).ravel(), 1.0)
    level = math.hypot(ray @ ahead, ray @ aside)
    return -math.degrees(math.atan2(ray @ aside, ray @ ahead)), math.degrees(math.atan2(ray @ up, level))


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
