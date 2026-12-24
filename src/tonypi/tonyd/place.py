"""He sees where he stands. Every step and every turn carries him a little further or less far than the last one, so what
`leash.py` reckons gets less sure with each. The carpet stays where it is: when he stands still after a move, he takes the
floor out of the picture in front of him, as if seen from straight above, and compares it with how it looked from places he
knows. The first of them is where nothing was known yet: where his cables were laid out, or somebody set him down.

In drawn rooms he is right within 2 cm (docs/CORE.md). On a carpet without any pattern, when it is quite dark or with
somebody in front of him he recognizes little or nothing, and the reckoning goes on alone. Nothing here moves him.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tonypi.motion import gait, neck
from tonypi.tonyd.leash import DOUBT_M, At, Leash

# metres, from the model: from the axis his hips roll about to the one his head nods about (ahead, left, up), and from
# there to the lens (right, down, ahead as the head looks)
NECK, EYE = (0.009, 0.0, 0.125), (0.0, -0.013, 0.028)
CELL = 0.005  # metres of floor per pixel of the picture from above
NEAR, FAR, ASIDE = 0.3, 1.7, 1.0  # metres from the lens; further out a pixel of his camera is too much floor
EDGE = 1.3  # further out than this (squared, in focal lengths) the lens data is not to be trusted
POINTS, PATCH = 2000, 31  # places on the floor to remember, and pixels around each that say what it looks like
ENOUGH, SURE = 25, 80  # points that have to agree, and so many are beyond doubt
WEAK = 50  # so few from close by: the light has changed, or something lies there now
SAME_M = 0.015  # a point is where it should be
TURN_OK = 10.0  # degrees; the gyro knows better than that how far he has turned
LEAN_DEG = 0.6  # and the balance sensor how he leans
OFF_M = 0.08  # the reckoning may be off by this and twice its doubt, or he has mistaken the place; four times when SURE
REACH_M, REACH_DEG = 0.35, 60.0  # from further away the two pictures share too little floor
CLOSE_M, CLOSE_DEG = 0.08, 12.0  # one picture is enough for places this close together
SIGHT = 1.0  # doubt (in steps) that one comparison adds
TRIES, MISSES, KEEP = 4, 4, 40  # places to compare with at once, times in a row he misses one that count, places to remember
BRIGHT, MOST = 60, 12  # brightness (of 255) at which one picture is enough, and how many he takes at most when it is less
BRIGHTER = 6.0  # so many times brighter he makes what he has got then
DARK = 8  # below this not even that helps
SWAY_DEG = 0.25  # pictures between which he has leaned no more than this show the same
PAUSE_S = 0.6  # and longer ago he may have been anywhere


@dataclass(frozen=True)
class Floor:
    """Points on the floor in front of him (metres ahead of the middle between his feet, and to its left) and how they
    look."""

    at: np.ndarray
    looks: np.ndarray
    lens: np.ndarray  # where he saw them from: ahead and to the left as above, and metres above the floor


@dataclass
class Place:
    at: At
    floor: Floor
    doubt: float  # as the leash counts it
    missed: int = 0  # times in a row that he did not recognize it


class Places:
    def __init__(self, leash: Leash) -> None:
        self.leash, self.laid = leash, leash.laid
        self.known: list[Place] = []
        self.last: At | None = None  # where he was after the last look

    @property
    def due(self) -> bool:
        """He has walked or turned since the last look, or somebody set him down."""
        return self.last is None or self.laid != self.leash.laid or _far(self.leash.at, self.last, 0.005, 3.0)

    def blind(self) -> None:
        """There is no picture, so it stays with the reckoning."""
        self._anew()
        self.last = self.leash.at

    def _anew(self) -> None:
        if self.laid != self.leash.laid:
            self.known, self.last, self.laid = [], None, self.leash.laid

    def look(self, bgr: np.ndarray, up, pan: float = 0.0, tilt: float = 0.0, joints: dict | None = None,
             pushed: bool = False) -> dict | None:
        """This is what he sees now, standing still: up as his balance sensor has it, the angles of his head and of his
        joints in degrees. pushed: he has done nothing since the last look, but something has shaken him, so he may be
        anywhere. Puts the reckoning right and says where he is, or None when he recognizes nothing."""
        self._anew()
        leash = self.leash
        was, walked, now, got = leash.at, leash.walked, floor(bgr, up, pan, tilt, joints), None
        far = lambda p: math.dist(was[:2], p.at[:2]) / REACH_M + abs(was.turned - p.at.turned) / REACH_DEG  # noqa: E731
        near = sorted((p for p in self.known if far(p) < 1.2), key=lambda p: p.doubt + 5 * p.missed + 3 * far(p))
        for p in near[:TRIES] if now else ():
            if got := self._recognized(p, now, was, walked, pushed):
                break
            p.missed = min(MISSES, p.missed + (far(p) < 0.5))
        if self.laid != leash.laid:  # set down somewhere else meanwhile
            return None
        (at, points), doubt = got or (was, 0), walked
        if got:
            p.missed, doubt = 0, min(walked, p.doubt + SIGHT)
            leash.placed(was, at, walked - doubt)
        if got and points < WEAK and not _far(at, p.at, CLOSE_M, CLOSE_DEG):
            p.at, p.floor, p.doubt = at, now, max(p.doubt, doubt)
        elif now and (not got or all(_far(at, q.at, CLOSE_M, CLOSE_DEG) for q in self.known)):
            self.known = [*sorted(self.known, key=lambda q: q.doubt + 5 * q.missed)[:KEEP], Place(at, now, doubt)]
        self.last = leash.at
        return got and {"ahead_cm": round(100 * at.x, 1), "left_cm": round(100 * at.y, 1), "turned_deg": round(at.turned, 1),
                        "off_cm": round(100 * math.dist(at[:2], was[:2]), 1), "points": points}

    @staticmethod
    def _recognized(p: Place, now: Floor, was: At, doubt: float, pushed: bool) -> tuple[At, int] | None:
        got = between(p.floor, now, was.turned - p.at.turned)
        if got is None:
            return None
        at, points = p.at.then(got[0]), got[1]
        may = math.inf if pushed and points >= SURE else (OFF_M + 2 * DOUBT_M * doubt) * (2 if points >= SURE else 1)
        return None if math.dist(at[:2], was[:2]) > may else (at, points)


def _far(a: At, b: At, metres: float, degrees: float) -> bool:
    return math.dist(a[:2], b[:2]) > metres or abs(a.turned - b.turned) > degrees


# ---- pictures ---------------------------------------------------------------------------------------------------------


def seen_from(up, pan: float = 0.0, tilt: float = 0.0, joints: dict | None = None) -> np.ndarray:
    """Where his lens is: metres ahead of the middle between his soles, to its left, and above the floor. With straight
    knees that is a centimetre higher and two or three further back than with bent ones. Joints unknown: bent ones."""
    if not joints or None in joints.values():
        joints = gait.stand()
    legs = []
    for side in ("left", "right"):
        hip, knee, ankle = np.radians([joints[f"{side}_{j}"] for j in ("hip_pitch", "knee", "ankle_pitch")])
        foot = hip + knee + ankle
        links = np.array([(gait.HIP_LINK, 0), (gait.THIGH, hip), (gait.SHANK, hip + knee), (gait.FOOT_LINK + gait.SOLE_DOWN, foot),
                          (gait.SOLE_BACK, foot + math.pi / 2)])  # mm, and how far each points backward instead of down
        legs.append((links[:, 0] @ np.sin(links[:, 1]), 0.0, links[:, 0] @ np.cos(links[:, 1])))
    return neck.attitude(up) @ (np.mean(legs, 0) / 1000 + NECK + neck.axes(pan, tilt) @ EYE)


class Exposure:
    """In the dark a picture is mostly noise. But he stands still, so he lays several on top of each other until the carpet
    comes out: 4 at brightness 30, 12 of them (two seconds, because his camera slows down then) from 17 on down."""

    def __init__(self) -> None:
        self.sum, self.n, self.seq, self.t, self.up, self.head = None, 0, None, 0.0, None, None

    def add(self, frame, up) -> np.ndarray | None:
        """What he has seen so far in grey, as soon as that is enough. He begins anew when he or his head has moved."""
        import cv2

        if frame.seq == self.seq:
            return None
        grey, head = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), frame.meta.get("head_deg")
        if (not self.n or head != self.head or frame.mono - self.t > PAUSE_S
                or math.degrees(math.dist(up, self.up)) > SWAY_DEG):
            self.sum, self.n, self.up, self.head = np.zeros_like(grey), 0, up, head
        self.sum += grey
        self.n, self.seq, self.t = self.n + 1, frame.seq, frame.mono
        light = max(1.0, float(self.sum[len(grey) // 2:].mean()) / self.n)  # below is where the floor is
        if self.n < min(MOST, (BRIGHT / light) ** 2):
            return None
        seen, self.n = self.sum / self.n, 0
        return seen


def floor(picture: np.ndarray, up, pan: float = 0.0, tilt: float = 0.0, joints: dict | None = None) -> Floor | None:
    """The floor in this picture (bgr, or grey from `Exposure`). None when there is too little to see on it."""
    import cv2

    lens, stands, here = neck.Lens.load(), neck.attitude(up), seen_from(up, pan, tilt, joints)
    size = round(2 * ASIDE / CELL), round((FAR - NEAR) / CELL)  # columns from his left to his right, rows from far to near
    from_above = [[0, -CELL, FAR], [-CELL, 0, ASIDE], [0, 0, -here[2]]]  # column, row, 1 -> metres ahead, left, up of the lens
    sees = (stands @ neck.axes(pan, tilt)).T @ from_above  # the same, but right, down, ahead as the lens looks
    u, v = cv2.initUndistortRectifyMap(lens.matrix, lens.distortion, np.linalg.inv(sees), np.eye(3), size, cv2.CV_32FC1)
    col, row = np.meshgrid(*map(np.arange, size), sparse=True)
    right, down, ahead = (a * col + b * row + c for a, b, c in sees)
    height, width = picture.shape[:2]
    seen = ((ahead > 0.05) & (right**2 + down**2 < EDGE * ahead**2)
            & (u > 0) & (u < width - 1) & (v > 0) & (v < height - 1))
    above = cv2.remap(picture if picture.ndim == 2 else cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), u, v, cv2.INTER_LINEAR)
    if (light := cv2.mean(above, seen.astype(np.uint8))[0]) < DARK:
        return None
    if above.dtype != np.uint8:
        above = cv2.convertScaleAbs(above, alpha=max(1.0, min(BRIGHTER, 2 * BRIGHT / light)))
    above = cv2.createCLAHE(4.0, (8, 8)).apply(above)  # a plain carpet has little contrast
    whole = cv2.erode(seen.astype(np.uint8), np.ones((PATCH, PATCH), np.uint8))
    orb = cv2.ORB_create(POINTS, nlevels=1, edgeThreshold=PATCH // 2 + 1, patchSize=PATCH, fastThreshold=5)
    keys, looks = orb.detectAndCompute(above, whole)
    if len(keys) < ENOUGH:
        return None
    col, row = np.array([k.pt for k in keys]).T
    return Floor(np.stack([FAR - row * CELL + here[0], ASIDE - col * CELL + here[1]], 1), looks, here)


def between(a: Floor, b: Floor, turned: float) -> tuple[At, int] | None:
    """Where he stood when he saw b, reckoned from where he saw a, and how many points say so. turned: the same in
    degrees as the gyro has it. None when he does not recognize one in the other."""
    import cv2

    pairs = [m[0] for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a.looks, b.looks, k=2)
             if len(m) == 2 and m[0].distance < 0.85 * m[1].distance]
    if len(pairs) < ENOUGH:
        return None
    lens, a, b = b.lens, a.at[[m.queryIdx for m in pairs]], b.at[[m.trainIdx for m in pairs]]
    # every two pairs say how he stood; the one most others agree with is it
    i, j = np.random.default_rng(0).integers(0, len(a), (2, 1000))
    da, db = a[j] - a[i], b[j] - b[i]
    turn, apart = np.degrees(np.arctan2(da[:, 1], da[:, 0]) - np.arctan2(db[:, 1], db[:, 0])), np.hypot(*da.T)
    more = (turn - turned + 180) % 360 - 180
    ok = (apart > 10 * SAME_M) & (abs(apart - np.hypot(*db.T)) < 2 * SAME_M) & (abs(more) < TURN_OK)
    if not ok.any():
        return None
    turn = np.radians(turned + more)
    ways = np.c_[a[i] - _turned(b[i], turn), turn][ok]
    off = _turned(b[None], ways[:, 2:]) + ways[:, None, :2] - a
    return _fit(a, b, ways[((off**2).sum(-1) < SAME_M**2).sum(1).argmax()], lens)


def _fit(a: np.ndarray, b: np.ndarray, way: np.ndarray, lens: np.ndarray) -> tuple[At, int] | None:
    """The way to stand that suits all points best which agree with this one. His balance sensor is a few tenths of a
    degree off, and that shifts the far end of the floor by centimetres: so his lean may differ a little too."""
    d, y, h = b[:, 0] - lens[0], b[:, 1] - lens[1], lens[2]
    tips = np.stack([-(d * d + h * h), -d * y, d * y, y * y + h * h], 1).reshape(-1, 2, 2) / h  # by nodding, by rolling
    x, weight = np.r_[way, 0.0, 0.0], 1 / np.hypot(1, (d / 0.8) ** 2)  # far away a pixel is more floor
    for _ in range(4):
        p = _turned(b + x[3] * tips[:, 0] + x[4] * tips[:, 1], x[2])
        off = a - p - x[:2]
        same = (off**2).sum(1) < SAME_M**2
        if same.sum() < ENOUGH:
            return None
        rows = np.stack([np.tile([1.0, 0.0], (len(b), 1)), np.tile([0.0, 1.0], (len(b), 1)), np.c_[-p[:, 1], p[:, 0]],
                         _turned(tips[:, 0], x[2]), _turned(tips[:, 1], x[2])], -1) * weight[:, None, None]
        rows, off = rows[same].reshape(-1, 5), (off * weight[:, None])[same].ravel()
        hold = np.diag([0, 0, 0, 1, 1]) * SAME_M / 2 / math.radians(LEAN_DEG)
        x = x + np.linalg.solve(rows.T @ rows + hold @ hold, rows.T @ off - hold @ hold @ x)
    return At(float(x[0]), float(x[1]), math.degrees(x[2])), int(same.sum())


def _turned(p: np.ndarray, by: np.ndarray | float) -> np.ndarray:
    """Points [..., 2] turned to the left by so many radians."""
    c, s = np.cos(by), np.sin(by)
    return np.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], -1)
