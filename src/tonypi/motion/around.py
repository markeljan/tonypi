"""He looks around with his whole body: his neck cannot turn, and further than 35 degrees it never could.

    from tonypi.motion.around import look_around
    got = look_around(BodyClient())           # about 25 s: ahead, 40 degrees to the left, to the right, and back
    got.wide                                  # all that in one picture (height x width x 3, BGR), 170 degrees wide
    got.why                                   # why he saw less than that, or None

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

from tonypi.core.client import BodyClient, BodyError
from tonypi.core.feed import Eye
from tonypi.motion.library import REPO_DATA_DIR

STOPS = (0, 40, -40)  # degrees from where he begins, + = left
NEAR_DEG = 9.0  # close enough: less than one count of a turn
TRIES, MOST = 3, 4  # turns for one stop, and counts in one of them
QUIET_S, PICTURE_S = 0.7, 3.0  # he stands still before a picture; so long he waits for one
PX_PER_DEG, UP_DEG, DOWN_DEG, SIDE_DEG = 6, 40, 35, 45  # of the wide picture; so far to a side his lens is good
EDGE = 1.3  # further out than this (squared, in units of the focal length) the lens data is not to be trusted
SCALE_PX, INK, PAPER = 26, (40, 40, 40), (235, 235, 235)


@dataclass
class View:
    """What he saw at one stop."""

    bgr: np.ndarray
    heading: float  # degrees from where he began, + = left
    up: tuple = (-1.0, 0.0, 0.0)  # which way is up for his balance sensor (x down, y right, z backward)
    tilt: float = 0.0  # of his head, degrees, + = up


@dataclass
class Around:
    views: list[View] = field(default_factory=list)
    why: str | None = None  # why he did not see everything, or is not back
    heading: float = 0.0  # where he looks now, degrees from where he began

    @property
    def wide(self) -> np.ndarray | None:
        return wide(self.views) if self.views else None


def look_around(body: BodyClient, stops: Sequence[float] = STOPS,
                may_turn: Callable[[], None] = lambda: None) -> Around:
    """Stand, turn to each of `stops` and back, with a picture at each. may_turn is asked before every turn and raises
    BodyError when there is no room. What went wrong is in `why`; he turns back unless he was stopped or fell."""
    out, began, per_count = Around(), _now(body).heading, _per_count()
    turned = lambda: _now(body).heading - began  # noqa: E731

    def act(move: str, count: int = 1) -> None:
        job = body.act(move, count, wait=True)
        if job["state"] != "done":
            raise Ended(job.get("error") or f"{move} was {job['state']}")

    def turn_to(goal: float) -> None:
        for _ in range(TRIES):
            if abs(off := goal - turned()) < NEAR_DEG:
                return
            way = "left" if off > 0 else "right"
            may_turn()
            count, was = min(MOST, max(1, round(abs(off) / per_count[way]))), turned()
            act(f"turn_{way}", count)
            if (went := abs(turned() - was) / count) > 4:  # his carpet may be another one than in the simulator
                per_count[way] = went

    try:
        try:
            act("stand")  # every picture from the same height
            for stop in stops:
                turn_to(stop)
                out.views.append(_view(body, turned))
        except BodyError as e:
            out.why = str(e)
        turn_to(0.0)
    except Ended as e:
        out.why = str(e)
    except BodyError as e:
        out.why = out.why or str(e)
    out.heading = round(turned(), 1)
    return out


class Ended(Exception):
    """Somebody stopped him, sent him elsewhere, or he fell: nothing more of this."""


def _now(body: BodyClient):
    if (s := body.now()) is None:
        raise BodyError("my body does not answer")
    return s


def _per_count() -> dict[str, float]:
    """How far one count of each turn takes him in the simulator, degrees."""
    out = {}
    for way in ("left", "right"):
        went = json.loads((REPO_DATA_DIR / "moves" / f"turn_{way}.json").read_text())["verified"]["travel"]
        out[way] = abs(went["turn_deg"]) / went["steps"]
    return out


def _view(body: BodyClient, turned: Callable[[], float]) -> View:
    time.sleep(QUIET_S)
    eye, since = Eye("head"), time.monotonic()
    while (frame := eye.latest()) is None or frame.mono < since or frame.meta.get("head_moving"):
        if time.monotonic() > since + PICTURE_S:
            raise BodyError("the camera in my head gives no picture")
        time.sleep(0.03)
    tilt = (frame.meta.get("head_deg") or {}).get("tilt") if frame.meta.get("head_pose_known", True) else None
    return View(frame.bgr, turned(), tuple(_now(body).up), float(tilt or 0.0))  # he goes on turning a little as he settles


# ---- one picture of all ----------------------------------------------------------------------------------------------


def _lens() -> tuple[np.ndarray, np.ndarray]:
    data = np.load(REPO_DATA_DIR / "camera_calibration.npz")
    return data["mtx_array"], data["dist_array"].ravel()


def pixels(view: View, left_deg: np.ndarray, up_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where in his picture he sees these directions (degrees to the left of where he began, degrees above the
    horizon): x, y, and whether he sees them at all."""
    # everything in camera axes: x right, y down, z ahead
    t, (down, right, back) = math.radians(view.tilt), view.up
    nod = np.array([[1, 0, 0], [0, math.cos(t), math.sin(t)], [0, -math.sin(t), math.cos(t)]])
    up = nod @ (right, down, -back)
    up = up / np.linalg.norm(up)
    ahead = nod[:, 2] - (nod[:, 2] @ up) * up
    ahead /= np.linalg.norm(ahead)
    aside = np.cross(ahead, up)  # to his right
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
