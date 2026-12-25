"""Careful head movement: small steps, each one checked with the camera.

The head hangs on two PWM servos that report nothing back, and the pan servo can run to its end stop and stay there,
above all after a lot of travel in one direction (owner, 2026-12-22; one servo died that way on 2026-12-09). So:

- a look is a series of steps of a few degrees, one axis at a time;
- he starts only while the view holds still: somebody who carries him or stands up in front of him would make every
  step look wrong;
- after every step the camera says how far the head really turned, from how the background moved in the picture
  (`turned`), and the estimate of where the head points follows that measurement, not the command;
- in the dark, where no single point can be made out, it compares the two pictures as a whole (`likeness`). That is asked
  too before he believes that a step went wrong: grain and a dirty lens stay where they are when the head turns;
- a step that goes nowhere is tried once more, but not a small one at the end of a look: turning back, the play in the
  gears swallows up to 2 degrees, and then he is near enough. After one that looks like it went the wrong way, much too
  far or to another place, the head goes back to the last good position and shows whether it still follows (`_judge`).
  If not, or if the same happens again, that axis is locked until the owner has looked at it and says that it is free
  (`free`; `neck.json` survives a restart). Where he sees too little to know, he keeps the head still and locks nothing;
- the head may turn only so far one way before it has to rest, and it does not stay turned far to one side. Up and down,
  where the servo has never made trouble, it goes without a rest and in larger steps;
- how far it goes to the side he finds out himself (`reach`), when somebody asks him to. Until then 20 degrees hold.

    neck = Neck(send, eye, pan=False)        # pan=False: the pan servo is out of order and never gets a pulse
    look = neck.aim(pan_deg, tilt_deg)       # blocks; look.ok, look.why, look.turn_body_deg
    neck.reach(1)                            # blocks: how far does it go to the left? Then neck.range is that
    neck.free()                              # blocks: the owner says that a locked neck may move again
    neck.state()                             # commanded and seen angles, range, moving, stuck

`where` finds the head again without any memory of commands: it compares the picture with a reference picture taken
while the head was straight. `from_hand` does it with Tony's own hand as the landmark.

Angles are degrees as in tonyd: pan + = left, tilt + = up. This module sends nothing itself: tonyd hands it `send`
and `eye`, so its stop latch and its head lock stay in charge.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from tonypi.core.files import keep, kept
from tonypi.core.paths import user_dir

CHANNEL = {"tilt": 1, "pan": 2}  # PWM outputs of the controller board
CENTRE_US = {"tilt": 1500, "pan": 1466}
US_PER_DEG = 2000 / 180
STEP_DEG, NOD_DEG, STEP_MS, SETTLE_S = 4.0, 6.0, 220, 0.18  # a step aside, a step up or down
PLAY_DEG = 3.0  # a step smaller than this may get lost between the gears, so it says nothing about the servo
RANGE = {"pan": (-20.0, 20.0), "tilt": (-40.0, 25.0)}  # as long as he has not found out more (`limits`)
FURTHEST_DEG, TRY_DEG, SPARE_DEG = 40.0, 3.0, 4.0  # how far he tries, in such steps; he stays so far from the end
WENT = 0.7  # of a step: less, and something was in the way
PICTURE_S = 0.4  # wait this long for a fresh picture
BODY_MOVED_DEG = 3.0  # the body turned more than this during a step: the step says nothing about the servo
ONE_WAY_DEG, REST_S = 20.0, 1.5  # so far to one side before a rest
FAR_DEG, FAR_HOLD_S = 12.0, 8.0  # don't stay turned further than this for longer than this
ASKED_HOLD_S, EASY_DEG = 60.0, 10.0  # longer where somebody asked him to look, then back to where his neck may stay
BLIND_STEPS = 2  # steps in a row the camera may fail to confirm
STILL_S, STILL_DEG, CALM_S = 0.15, 1.0, 3.0  # a view that turns less meanwhile holds still; he waits so long for it
PROBE_DEG, PROBES = 3.0, 3  # the small step that shows whether the head still follows, and how often to try it
MIN_POINTS = 12
SAME = 0.6  # two pictures that are at least so much alike (`likeness`) show the same, below the second number something else
OTHER = 0.4
LEAD = 0.2  # and so much less alike they have to be for any turn that is not the one
CONTRAST, OVER_GRAIN = 0.05, 0.15  # what there has to be to see: a share of the brightness, and of its grain
RESTLESS = "I can't watch my neck now: somebody moves me, or something moves in front of me"
TOO_LITTLE = "I see too little to watch my neck, so I keep it still"
UNSURE = "the camera can't confirm that the head moves"
CALIBRATION = Path(__file__).resolve().parents[3] / "data" / "camera_calibration.npz"


# ---- what the camera says -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Lens:
    matrix: np.ndarray
    distortion: np.ndarray

    @classmethod
    def load(cls, path: Path = CALIBRATION) -> Lens:
        with np.load(path) as f:
            return cls(f["mtx_array"], f["dist_array"])

    def rays(self, points: np.ndarray) -> np.ndarray:
        """Pixels [n, 2] -> unit directions in the camera frame (x right, y down, z forward)."""
        import cv2

        flat = cv2.undistortPoints(np.asarray(points, np.float64).reshape(-1, 1, 2), self.matrix, self.distortion)
        rays = np.c_[flat.reshape(-1, 2), np.ones(len(flat))]
        return rays / np.linalg.norm(rays, axis=1, keepdims=True)

    def pixels(self, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The way back: pixels [n, 2], and which of them are in the picture."""
        import cv2

        p, _ = cv2.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.matrix, self.distortion)
        p = p.reshape(-1, 2).astype(np.float32)
        near = rays[:, 2] > 0.65  # further out than 49 degrees the lens is not described
        return p, near & (p >= 0).all(1) & (p[:, 0] < 640) & (p[:, 1] < 480)

    @cached_property
    def grid(self) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
        """Every second point of a picture that is `small`: which ones, and in which direction they lie."""
        y, x = (i.ravel() for i in np.mgrid[1:120:2, 1:160:2])
        rays = self.rays(np.c_[4 * x + 1.5, 4 * y + 1.5])
        near = rays[:, 2] > 0.65
        return (y[near], x[near]), rays[near]


def axes(pan: float, tilt: float) -> np.ndarray:
    """Camera axes (columns: right, down, forward) in the body frame (x forward, y left, z up)."""
    p, t = math.radians(pan), math.radians(tilt)
    forward = (math.cos(t) * math.cos(p), math.cos(t) * math.sin(p), math.sin(t))
    right = (math.sin(p), -math.cos(p), 0.0)
    return np.c_[right, np.cross(forward, right), forward]


def pan_tilt(camera: np.ndarray) -> tuple[float, float]:
    x, y, z = camera[:, 2]
    return math.degrees(math.atan2(y, x)), math.degrees(math.asin(max(-1.0, min(1.0, z))))


def attitude(up, heading_deg: float = 0.0) -> np.ndarray:
    """The torso's axes (columns forward, left, up) in a level world, from the IMU's up direction and the heading."""
    z = np.array([-up[2], -up[1], -up[0]], float)  # IMU axes: x down, y right, z backward
    z /= np.linalg.norm(z)
    x = np.array([1.0, 0.0, 0.0]) - z[0] * z
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-3 else np.array([0.0, 0.0, 1.0])
    level = np.stack([x, np.cross(z, x), z])
    c, s = math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ level


@dataclass(frozen=True)
class Turn:
    """How the camera turned between two pictures, in its own frame at the first one."""

    rotation: np.ndarray
    points: int  # background points that agree
    spread_deg: float  # how well they agree

    def applied(self, pan: float, tilt: float, body: np.ndarray | None = None) -> tuple[float, float]:
        """Where the head points now if it pointed at (pan, tilt) in the first picture. `body`: how the torso turned
        in between, as its first axes seen from its second."""
        now = axes(pan, tilt) @ self.rotation
        return pan_tilt(now if body is None else body @ now)


def _fit(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rotation R with b = R a in the least-squares sense."""
    u, _, vt = np.linalg.svd(b.T @ a)
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


def _agree(a: np.ndarray, b: np.ndarray, tolerance_deg: float = 0.5, rounds: int = 200) -> Turn | None:
    """RANSAC: the turn most points agree on, so people and hands moving in the picture don't count."""
    if len(a) < MIN_POINTS:
        return None
    rng, best, limit = np.random.default_rng(0), None, 2 * math.sin(math.radians(tolerance_deg) / 2)
    for _ in range(rounds):
        i, j = rng.choice(len(a), 2, replace=False)
        if a[i] @ a[j] > 0.9995:  # nearly the same direction says nothing about roll
            continue
        ok = np.linalg.norm(b - a @ _fit(a[[i, j]], b[[i, j]]).T, axis=1) < limit
        if best is None or ok.sum() > best.sum():
            best = ok
    if best is None or best.sum() < max(MIN_POINTS, 0.3 * len(a)):
        return None
    r = _fit(a[best], b[best])
    error = np.linalg.norm(b[best] - a[best] @ r.T, axis=1)
    return Turn(r.T, int(best.sum()), float(np.degrees(np.sqrt((error**2).mean()))))


def _gray(image: np.ndarray) -> np.ndarray:
    import cv2

    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def turned(before: np.ndarray, after: np.ndarray, lens: Lens) -> Turn | None:
    """How far the camera turned between two pictures taken a moment apart (tracks points, good to about 0.1 degree).
    None: too dark, too plain, or too different to say."""
    import cv2

    a, b = _gray(before), _gray(after)
    soft, window = cv2.GaussianBlur(a, (0, 0), 1.2).astype(np.float32), (25, 25)
    p = cv2.goodFeaturesToTrack(soft, 400, 0.01, 8)
    if p is None:
        return None
    x, y = p.reshape(-1, 2).astype(int).T
    p = p[(cv2.blur(soft * soft, window) - cv2.blur(soft, window) ** 2)[y, x] > grain(a) ** 2]  # a landmark, not grain
    if len(p) < MIN_POINTS:
        return None
    options = {"winSize": window, "maxLevel": 4}
    q, there, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **options)
    back, here, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **options)
    ok = (there.ravel() == 1) & (here.ravel() == 1) & (np.linalg.norm((p - back).reshape(-1, 2), axis=1) < 1.0)
    return _agree(lens.rays(p[ok]), lens.rays(q[ok])) if ok.sum() >= MIN_POINTS else None


def grain(gray: np.ndarray) -> float:
    """How much the brightness jumps from pixel to pixel for no reason: the deviation of white noise."""
    import cv2

    return float(np.median(np.abs(cv2.Laplacian(gray, cv2.CV_32F)))) / 3.0


def small(image: np.ndarray) -> np.ndarray:
    """All of a picture at a quarter of its size, without its grain and without what only gets darker towards the rim."""
    import cv2

    little = cv2.resize(_gray(image), (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.GaussianBlur(little, (0, 0), 1) - cv2.GaussianBlur(little, (0, 0), 10)


def plain(image: np.ndarray) -> bool:
    """Too little in it to judge a turn by: a dark room, a wall, a hand over the camera."""
    gray = _gray(image)
    return float(small(gray).std()) <= max(0.3, CONTRAST * float(gray.mean()), OVER_GRAIN * grain(gray))


def likeness(before: np.ndarray, after: np.ndarray, lens: Lens, turns: Sequence[np.ndarray]) -> np.ndarray:
    """How much the whole second picture looks like the first one, 1 is the same, whatever the light, if the camera turned
    like this in between: a number for each of `turns` (the second camera's axes seen from the first). -1: then they
    would hardly share anything."""
    import cv2

    (a, b), (at, rays), out = (small(before), small(after)), lens.grid, []
    for turn in turns:
        p, ok = lens.pixels(rays @ turn.T)
        if ok.mean() < 0.3:
            out.append(-1.0)
            continue
        x, y = cv2.remap(a, ((p[ok] - 1.5) / 4)[None], None, cv2.INTER_LINEAR).ravel(), b[at][ok]
        x, y = x - x.mean(), y - y.mean()
        out.append(float(x @ y / max(1e-6, np.linalg.norm(x) * np.linalg.norm(y))))
    return np.array(out)


def matched(reference: np.ndarray, now: np.ndarray, lens: Lens) -> Turn | None:
    """The same for pictures taken far apart in time or angle: matches landmarks by how they look."""
    import cv2

    orb = cv2.ORB_create(1500)
    (pa, da), (pb, db) = (orb.detectAndCompute(_gray(i), None) for i in (reference, now))
    if da is None or db is None or min(len(pa), len(pb)) < MIN_POINTS:
        return None
    pairs = [m[0] for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
             if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
    if len(pairs) < MIN_POINTS:
        return None
    a, b = (np.array([k[i].pt for i in ids]) for k, ids in
            ((pa, [m.queryIdx for m in pairs]), (pb, [m.trainIdx for m in pairs])))
    return _agree(lens.rays(a), lens.rays(b), tolerance_deg=1.0, rounds=500)


def moving_spot(still: np.ndarray, moved: np.ndarray, lens: Lens) -> np.ndarray | None:
    """Direction (camera frame) of the one thing that moved between two pictures from a still head: Tony's own hand
    after a small wiggle. None when nothing, or half the picture, moved."""
    import cv2

    change = cv2.absdiff(cv2.GaussianBlur(_gray(still), (7, 7), 0), cv2.GaussianBlur(_gray(moved), (7, 7), 0))
    _, mask = cv2.threshold(change, 18, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), np.ones((15, 15), np.uint8))
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    share = stats[k, cv2.CC_STAT_AREA] / mask.size
    return lens.rays(centres[k][None])[0] if 0.002 < share < 0.35 else None


def from_hand(spot: np.ndarray, hand: np.ndarray, eye: Callable[[float, float], np.ndarray]) -> tuple[float, float]:
    """Pan and tilt that put `hand` (body frame, metres, from the joint angles) in the direction `spot` of the camera.
    `eye(pan, tilt)` is where the camera sits, because it moves with the head."""
    pan = tilt = 0.0
    for _ in range(12):
        ray = np.asarray(hand, float) - eye(pan, tilt)
        ray /= np.linalg.norm(ray)
        seen = axes(pan, tilt) @ spot
        pan += math.degrees(math.atan2(ray[1], ray[0]) - math.atan2(seen[1], seen[0]))
        tilt += math.degrees(math.asin(ray[2]) - math.asin(max(-1.0, min(1.0, seen[2]))))
    return pan, tilt


# ---- moving ---------------------------------------------------------------------------------------------------------


def limits(state_file: Path | None = None) -> dict[str, tuple[float, float]]:
    """How far the head goes (degrees, low and high): `RANGE`, or what he found out. Beyond this the body turns."""
    found = (kept(state_file or user_dir() / "neck.json") or {}).get("range") or {}
    clip = lambda v: max(-FURTHEST_DEG, min(FURTHEST_DEG, float(v)))  # noqa: E731
    return RANGE | {axis: (clip(low), clip(high)) for axis, (low, high) in found.items() if axis == "pan"}


@dataclass(frozen=True)
class Glance:
    image: np.ndarray
    body: np.ndarray | None  # the torso's `attitude` when it was taken


@dataclass(kw_only=True)
class Look:
    """How a look went. `ok` means the head arrived; `seen` that the camera confirmed it."""

    ok: bool = False
    pan: float = 0.0
    tilt: float = 0.0
    seen: bool = False
    why: str = ""
    turn_body_deg: float = 0.0  # what is left for the body to turn (+ = left)
    steps: list[dict] = field(default_factory=list)

    def public(self) -> dict:
        return {k: round(v, 1) if isinstance(v, float) else v for k, v in asdict(self).items()}


def _stuck(got: float, step: float) -> bool:
    """Hardly anything of that step."""
    return abs(got) < 0.3 * abs(step) and abs(step) >= 1.5


def _odd(got: float, step: float) -> bool:
    """No step of a head that follows: hardly any, the wrong way or much too far."""
    return _stuck(got, step) or got * step < 0 and abs(got) > 1.5 or abs(got) > 2 * abs(step) + 2


class Neck:
    """`send(ms, {channel: pulse})` puts pulses on the wire. `eye()` returns the newest camera frame (`.bgr`, and
    `.mono`, its time.monotonic() capture time) or None. `pan=False` keeps channel 2 silent for good.

    Optional: `body(t)` returns the torso's `attitude` at monotonic time t, so that a push or a wave is not mistaken for
    the head turning; `at` is where the servos were last told to go (the board can be asked); `state_file` keeps locks
    across restarts. One thread moves the neck; `state()` may be read from any."""

    def __init__(self, send: Callable[[int, dict[int, int]], None], eye: Callable[[], object | None],
                 pan: bool = False, *, body: Callable[[float], np.ndarray | None] = lambda t: None,
                 at: tuple[float, float] = (0.0, 0.0), state_file: Path | None = None, lens: Lens | None = None,
                 clock=time.monotonic, sleep=time.sleep) -> None:
        self._send, self._eye, self._body, self._clock, self._sleep = send, eye, body, clock, sleep
        self.lens = lens or Lens.load()
        self.state_file = state_file
        self.command = {"pan": float(at[0]), "tilt": float(at[1])}  # what the servos were told
        self.angle = dict(self.command)  # where the head points, as far as the camera could tell
        self.seen = self.moving = False
        self.holds = {"pan": False, "tilt": False}  # whether the servo had a pulse since this program started
        self.one_way = 0.0  # so far the pan servo has gone one way since it turned back or rested, + = left
        self.last_move = self.far_until = None
        self.stays = False  # it is turned far because somebody asked him to look there
        self.reference: np.ndarray | None = None
        self.off = {} if pan else {"pan": "switched off"}
        self.locked: dict[str, str] = kept(state_file, {}).get("locked", {}) if state_file else {}
        self.range = limits(state_file) if state_file else dict(RANGE)

    def state(self) -> dict:
        angles = lambda d: {k: round(v, 1) for k, v in d.items()}  # noqa: E731
        return {"head_deg": angles(self.command), "seen_deg": angles(self.angle) if self.seen else None,
                "range_deg": {k: [round(low), round(high)] for k, (low, high) in self.range.items()},
                "moving": self.moving, "stuck": next(iter(self.locked), None), "locked": self.off | self.locked}

    # ---- locks ------------------------------------------------------------------------------------------------------

    def lock(self, axis: str, why: str) -> None:
        self.locked[axis] = why
        self._save()

    def free(self, cancelled: Callable[[], bool] = lambda: False) -> Look:
        """Nobody but the owner takes a lock off, after looking at the servo. Then each axis that was locked goes a step
        beyond the middle, and he looks ahead: what still does not follow is locked again. While the camera sees too little
        to watch that, everything stays as it is."""
        if (now := self._calm(cancelled)) is None or plain(now.image) or cancelled():
            return Look(pan=self.angle["pan"], tilt=self.angle["tilt"], why="stopped" if cancelled() else TOO_LITTLE)
        was, self.locked = self.locked, {}
        self.one_way = 0.0
        self._save()
        for axis in was:
            look = self.aim(**(self.angle | {axis: -math.copysign(STEP_DEG, self.angle[axis])}), cancelled=cancelled)
            if not look.ok:
                return look
        return self.aim(0.0, 0.0, cancelled=cancelled)

    def _save(self) -> None:
        if self.state_file:
            found = {k: v for k, v in self.range.items() if v != RANGE[k]}
            keep(self.state_file, {"locked": self.locked, "range": found, "t": time.strftime("%Y-%m-%dT%H:%M:%S")})

    # ---- looking ----------------------------------------------------------------------------------------------------

    def aim(self, pan: float, tilt: float, ms: int = 400, cancelled: Callable[[], bool] = lambda: False,
            stays: bool = False) -> Look:
        """Turn the head towards (pan, tilt) in checked steps, taking at least `ms`. Returns early when `cancelled()`.
        Never raises for a servo that misbehaves. stays: no glance, somebody asked him to look there (`rest`)."""
        out, asked, was = Look(), {"pan": float(pan), "tilt": float(tilt)}, self.angle["pan"]
        want = {k: min(self.range[k][1], max(self.range[k][0], v)) for k, v in asked.items()}
        far = max(abs(want[k] - self.angle[k]) for k in want)
        step_ms = int(max(STEP_MS, ms * STEP_DEG / max(far, STEP_DEG)))
        blocked = []
        self.moving = True
        try:
            for axis in ("tilt", "pan"):
                if why := self._blocked(axis):
                    if abs(want[axis] - self.angle[axis]) > 2:
                        blocked.append(why)
                elif not self._travel(axis, want[axis], step_ms, cancelled, out):
                    break
        finally:
            self.moving = False
        out.pan, out.tilt, out.seen = self.angle["pan"], self.angle["tilt"], self.seen
        out.why = out.why or "; ".join(blocked)
        out.ok = not out.why
        left = asked["pan"] - self.angle["pan"]
        out.turn_body_deg = left if abs(left) > 5 else 0.0
        if abs(self.angle["pan"]) < FAR_DEG:
            self.far_until = None
        elif stays or self.far_until is None or self.angle["pan"] * was < 0 or self.stays and abs(self.angle["pan"] - was) > 2:
            self.far_until, self.stays = self._clock() + (ASKED_HOLD_S if stays else FAR_HOLD_S), stays
        return out

    def reach(self, side: int, cancelled: Callable[[], bool] = lambda: False) -> Look:
        """How far does the head go to that side (1 left, -1 right)? On from the end he knows in small steps, to
        `FURTHEST_DEG` at most. Where the camera sees less of a step than it should, something was in the way: back at
        once, and from now on he stays `SPARE_DEG` short of it. Anything else that looks wrong ends it, and he knows no
        more than before. Then he looks ahead again. In what it returns `pan` is how far he may go from now on."""
        known, tilt = self.range["pan"], self.angle["tilt"]
        out = self.aim(known[side > 0], tilt, cancelled=cancelled)
        if not out.ok:
            return out
        step, far = side * TRY_DEG, None
        self.range["pan"], self.moving = (-FURTHEST_DEG, FURTHEST_DEG), True
        try:
            while far is None and not out.why:
                good = self.command["pan"]
                if abs(self.angle["pan"] + step) > FURTHEST_DEG:
                    far = self.angle["pan"]  # nothing in the way yet, but this is enough
                elif (now := self._calm(cancelled)) is None or plain(now.image) or cancelled():
                    out.why = "stopped" if cancelled() else "I see too little to try how far my neck goes"
                else:
                    self._breathe(step)
                    got, note = self._step("pan", step, STEP_MS)
                    out.steps.append({"axis": "pan", "asked": step, "got": None if got is None else round(got, 1)}
                                     | ({"note": note} if note else {}))
                    if note not in ("", "stuck"):
                        out.why = f"the camera could not follow the head ({note})"
                        if note == "runaway":
                            self.lock("pan", f"ran away at {self.angle['pan']:+.0f} degrees, trying how far it goes")
                        break
                    self.angle["pan"] += got
                    if got * side < WENT * TRY_DEG:
                        far, self.command["pan"] = self.angle["pan"] - side * SPARE_DEG, good
                        back, _ = self._step("pan", -step, STEP_MS)
                        self.angle["pan"] += -step if back is None else back
        finally:
            low, high = known if far is None else (known[0], max(0.0, far)) if side > 0 else (min(0.0, far), known[1])
            self.range["pan"], self.moving = (low, high), False
        if far is not None:
            self._save()
        ahead = self.aim(0.0, tilt, cancelled=cancelled)
        out.pan, out.why, out.turn_body_deg = self.range["pan"][side > 0], out.why or ahead.why, 0.0
        out.ok = not out.why
        return out

    def easier(self) -> float | None:
        """Where the head has to go back to by now, because it has been turned far for too long. None: it may stay."""
        if self.far_until is None or self._clock() < self.far_until:
            return None
        return math.copysign(EASY_DEG, self.angle["pan"]) if self.stays else 0.0

    def rest(self, cancelled: Callable[[], bool] = lambda: False) -> Look | None:
        """Call this now and then: brings the head back when it is time (`easier`)."""
        pan = self.easier()
        return None if pan is None else self.aim(pan, self.angle["tilt"], cancelled=cancelled)

    def swing(self, axis: str = "tilt", times: int = 2, deg: float = 7.0, ms: int = 260,
              cancelled: Callable[[], bool] = lambda: False) -> Look:
        """A nod (tilt) or a head shake (pan): small swings back and forth that end where they began, checked there."""
        out = Look(pan=self.angle["pan"], tilt=self.angle["tilt"], why=self._blocked(axis) or "")
        if out.why:
            return out
        start, before = self.command[axis], self._glance(self._clock() - 0.2)
        size = min(abs(deg), 10.0)
        self.moving = True
        try:
            for k in range(2 * max(1, min(4, times))):
                if cancelled():
                    out.why = "stopped"
                    break
                self._pulse(axis, start + (-size if k % 2 == 0 else size * 0.6), ms)
                self._sleep(ms / 1000)
            self._pulse(axis, start, ms)
            self._sleep(ms / 1000 + SETTLE_S)
        finally:
            self.moving = False
        self.last_move, self.one_way = self._clock(), 0.0
        _, went = self._between(before, self._glance(self._clock()))
        out.seen = went is not None and max(map(abs, went.values())) < STEP_DEG  # more than that is not the nod
        if out.seen:
            self.angle, self.seen = {k: self.angle[k] + went[k] for k in went}, True
        out.pan, out.tilt, out.ok = self.angle["pan"], self.angle["tilt"], not out.why
        return out

    def _blocked(self, axis: str) -> str | None:
        why = self.off.get(axis) or self.locked.get(axis)
        return why and f"{axis} is locked: {why}"

    def _pulse(self, axis: str, deg: float, ms: int) -> None:
        self.command[axis] = min(self.range[axis][1] + 5, max(self.range[axis][0] - 5, deg))
        self._send(int(ms), {CHANNEL[axis]: round(CENTRE_US[axis] + self.command[axis] * US_PER_DEG)})

    def _picture(self, after: float) -> np.ndarray | None:
        """The newest picture, waiting a moment if it was taken before `after`."""
        end = self._clock() + PICTURE_S
        while True:
            frame = self._eye()
            if frame is not None and frame.mono >= after:
                self._seen_at = frame.mono
                return frame.bgr
            if self._clock() >= end:
                return None
            self._sleep(0.02)

    def _glance(self, after: float) -> Glance | None:
        image = self._picture(after)
        return None if image is None else Glance(image, self._body(self._seen_at))

    def _between(self, a: Glance | None, b: Glance | None, axis: str = "", step: float = 0.0
                 ) -> tuple[str, dict[str, float] | None]:
        """What the head did on the body between two glances: "" and the degrees of each axis. Or why nobody can say:
        "blind" (no picture, too dark, too plain, or he was pushed) or "elsewhere" (another view). axis, step: what it was
        told to do; without them it should have rested."""
        if a is None or b is None:
            return "blind", None
        swung = None if a.body is None or b.body is None else b.body.T @ a.body
        if swung is not None and np.trace(swung) < 1 + 2 * math.cos(math.radians(BODY_MOVED_DEG)):
            return "blind", None  # he was pushed, or he is walking: no verdict on the servo
        went = None
        if turn := turned(a.image, b.image, self.lens) or matched(a.image, b.image, self.lens):
            pan, tilt = turn.applied(self.angle["pan"], self.angle["tilt"], swung)
            went = {"pan": pan - self.angle["pan"], "tilt": tilt - self.angle["tilt"]}
            if not axis or not _odd(went[axis], step):
                return "", went
        why, whole = self._overall(a, b, swung, axis, step)
        if why and went and (not _stuck(went[axis], step) or whole and _stuck(whole[axis], step)):
            return "", went
        return why, None if why else whole

    def _overall(self, a: Glance, b: Glance, swung: np.ndarray | None, axis: str, step: float
                 ) -> tuple[str, dict[str, float] | None]:
        """The same from the whole pictures: which turn makes them most alike, from one step the wrong way to two and a half
        the right way? Where little in the picture tells them apart, along a wall, say, that is a guess ("blind")."""
        if plain(a.image) or plain(b.image):
            return "blind", None
        ways = [{axis: k * step} for k in np.arange(-1, 2.51, 0.25)] if axis else [{}] + [
            {k: d} for k in self.angle for d in (-PROBE_DEG, PROBE_DEG)]
        first, back = axes(**self.angle), np.eye(3) if swung is None else swung.T
        then = [axes(**{k: v + way.get(k, 0.0) for k, v in self.angle.items()}) for way in ways]
        like = likeness(a.image, b.image, self.lens, [first.T @ back @ t for t in then])
        best = int(like.argmax())
        if like[best] < SAME:
            return "elsewhere" if like[best] < OTHER else "blind", None
        if not axis:
            return ("", {"pan": 0.0, "tilt": 0.0}) if best == 0 else ("blind", None)
        sure = like[best] - like[abs(np.arange(len(ways)) - best) > 2].max() >= LEAD
        l, c, r = like[max(0, best - 1)], like[best], like[min(len(ways) - 1, best + 1)]
        more = 0.125 * (l - r) / (l - 2 * c + r) if l - 2 * c + r < 0 else 0.0  # the top lies between them
        return "" if sure else "blind", {"pan": 0.0, "tilt": 0.0} | {axis: ways[best][axis] + more * step}

    def _calm(self, cancelled: Callable[[], bool] = lambda: False) -> Glance | None:
        """A glance while the head rests and the view holds still. None: it does not, so no step could be judged."""
        end, was = self._clock() + CALM_S, self._glance(self._clock() - 0.2)
        while was is not None and self._clock() < end and not cancelled():
            self._sleep(STILL_S)
            now = self._glance(self._clock() - 0.05)
            _, went = self._between(was, now)
            if went and max(map(abs, went.values())) < STILL_DEG or now is not None and plain(now.image):
                return now  # with nothing to see the steps are blind, and those are counted
            was = now
        return None

    def _travel(self, axis: str, target: float, ms: int, cancelled: Callable[[], bool], out: Look) -> bool:
        if abs(target - self.angle[axis]) < 1.0:
            return True
        if not self.holds[axis]:  # it may have hung down without a pulse: the first one brings it where we think it is
            self._pulse(axis, self.command[axis], 2 * ms)
            self._sleep(2 * ms / 1000 + SETTLE_S)
            self.holds[axis] = True
        if self._glance(self._clock() - 0.2) and not self._calm(cancelled) and not cancelled():
            out.why = RESTLESS
            return False
        blind = stuck = leapt = 0
        for _ in range(60):
            left = target - self.angle[axis]
            if abs(left) < 1.0:
                return True
            if cancelled():
                out.why = "stopped"
                return False
            step = math.copysign(min(abs(left), STEP_DEG if axis == "pan" else NOD_DEG), left)
            if axis == "pan":
                self._breathe(step)
            got, note = self._step(axis, step, ms)
            out.steps.append({"axis": axis, "asked": round(step, 1), "got": None if got is None else round(got, 1)}
                             | ({"note": note} if note else {}))
            if note in ("restless", "unsure"):
                out.why = RESTLESS if note == "restless" else UNSURE
                return False
            if note == "moved" or note == "leapt" and not leapt:  # the head is where it was, so once more
                leapt += note == "leapt"
                continue
            if note in ("leapt", "runaway"):
                self.seen, self.angle[axis] = False, self.command[axis]
                self.lock(axis, f"ran away: asked for {step:+.0f} degrees, the camera saw "
                                + ("another place" if got is None else f"{got:+.0f}"))
                out.why = self._blocked(axis)
                return False
            if got is None:
                blind += 1
                self.seen = False
                self.angle[axis] += step  # all we have is the command
                if blind > BLIND_STEPS:
                    out.why = UNSURE
                    return False
                continue
            blind = 0
            self.angle[axis] += got
            self.seen = True
            if note == "stuck" and abs(step) < PLAY_DEG:
                return True
            stuck = stuck + 1 if note == "stuck" else 0
            if stuck > 1:
                self.lock(axis, f"stuck: asked for {step:+.0f} degrees twice, the camera saw {got:+.1f}")
                out.why = self._blocked(axis)
                return False
        out.why = "did not arrive"
        return False

    def _breathe(self, step: float) -> None:
        """Rest before the pan servo has gone too far one way without turning back."""
        if step * self.one_way < 0:
            self.one_way = 0.0
        if abs(self.one_way + step) > ONE_WAY_DEG:
            idle = self._clock() - self.last_move if self.last_move is not None else REST_S
            self._sleep(max(0.0, REST_S - idle))
            self.one_way = 0.0
        self.one_way += step

    def _step(self, axis: str, step: float, ms: int) -> tuple[float | None, str]:
        """One small command and what the camera saw of it."""
        before, good = self._glance(self._clock() - 0.2), self.command[axis]
        self._pulse(axis, good + step, ms)
        self._sleep(ms / 1000 + SETTLE_S)
        after = self._glance(self._clock())
        why, went = self._between(before, after, axis, step)
        self.last_move = self._clock()
        if why == "elsewhere" and self._between(after, self._glance(self._clock() + 0.03))[1] is None:
            why = "blind"  # not even the same picture twice from a head that rests: that is grain
        if why == "blind":
            return None, why
        got = None if went is None else went[axis]
        if got is not None and _stuck(got, step):
            self.command[axis] = good  # ask for the same again, not for more: a servo that comes loose must not leap
            return got, "stuck"
        return got, "" if got is not None and not _odd(got, step) else self._judge(axis, good, step, before)

    def _judge(self, axis: str, good: float, step: float, before: Glance) -> str:
        """That step looked wrong. The servo, or somebody who moves him or stands up in front of him? Back to the last
        good position. "leapt": the old view is back, so it was the head (or somebody who came and went). When it is
        not, a small step the other way shows whether the head still follows: "moved" (he was, not the head) or
        "runaway". Nobody can say while the view does not hold still ("restless") or shows too little ("unsure")."""

        def turn(to: float) -> None:
            self._pulse(axis, to, STEP_MS)
            self._sleep(STEP_MS / 1000 + SETTLE_S)

        probe, stays = -math.copysign(PROBE_DEG, step), False
        turn(good)
        for _ in range(PROBES):
            now = self._calm()
            if now is None:
                return "restless"
            _, went = self._between(before, now)
            if went and math.hypot(*went.values()) < 2:
                return "leapt"
            turn(good + probe)
            _, went = self._between(now, self._glance(self._clock()), axis, probe)
            turn(good)
            if went and 0.3 <= went[axis] / probe <= 2:
                return "moved"
            stays = stays or went is not None
        return "runaway" if stays else "unsure"

    # ---- where does the head point? ---------------------------------------------------------------------------------

    def straight(self, image: np.ndarray) -> None:
        """Remember this picture as "head straight". Valid until the body moves."""
        self.reference = _gray(image).copy()

    def where(self, image: np.ndarray) -> tuple[float, float] | None:
        """Pan and tilt from the picture alone, against the reference; also corrects the running estimate."""
        turn = matched(self.reference, image, self.lens) if self.reference is not None else None
        if turn is None:
            return None
        pan, tilt = turn.applied(0.0, 0.0)
        self.angle, self.seen = {"pan": pan, "tilt": tilt}, True
        return pan, tilt
