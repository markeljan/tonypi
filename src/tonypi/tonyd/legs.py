"""How far his own legs have carried him.

The foot that carries him stays where it is. So his joints and his balance say how the rest of him moves over it, and that
adds up to the way he goes, whatever a carpet makes of his steps. In 24 simulated worlds, with his joints and his balance
2 degrees off, five steps forward took him 5 cm further or less far than five of his usual steps (at worst 16), and his
legs knew it within 1.3 (at worst 7). A foot that slides they cannot feel: after a turn they are 5 to 7 cm off, one who
counts his usual turn 7 to 8.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable

from tonypi.motion.gait import FOOT_LINK, HIP_LINK, HIP_OUT, SHANK, THIGH

from .leash import At

log = logging.getLogger("tonypi.tonyd")
SERVOS = (2, 3, 4, 5, 10, 11, 12, 13)
PARTS = ("hip_roll", "hip_pitch", "knee", "ankle_pitch")
OTHER_MM = 1.0  # the other foot carries him as soon as it is lower by so much
LONGEST_S = 0.5  # after a longer gap between two readings of a joint nobody knows what his leg did meanwhile
OVER = math.cos(math.radians(45))  # leaning further than this no foot carries him


def ankle(side: int, roll: float, pitch: float, knee: float, foot: float) -> tuple[float, float, float]:
    """The axis his foot rolls about, seen from the middle between his hips: mm ahead, to the left, up. Takes radians, and
    is the way back from `gait.leg`. `side` is +1 for the left leg."""
    shank = pitch + knee
    foot += shank
    back = THIGH * math.sin(pitch) + SHANK * math.sin(shank) + FOOT_LINK * math.sin(foot)
    down = HIP_LINK + THIGH * math.cos(pitch) + SHANK * math.cos(shank) + FOOT_LINK * math.cos(foot)
    return -back, side * HIP_OUT - down * math.sin(roll), -down * math.cos(roll)


def upright(at: tuple, up, heading: float) -> tuple[float, float, float]:
    """The same for somebody who stands upright beside him and faces heading 0. up: as in `Senses`, heading: degrees."""
    n = -up[2], -up[1], -up[0]
    flat = math.hypot(n[1], n[2])
    ahead = flat * at[0] - n[0] * (n[1] * at[1] + n[2] * at[2]) / flat
    left = (n[2] * at[1] - n[1] * at[2]) / flat
    c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
    return c * ahead - s * left, s * ahead + c * left, sum(a * b for a, b in zip(n, at))


class Legs:
    """`at`: where he stands, his feet left and right of it, seen from where he stood when this began."""

    def __init__(self, senses, degrees: Callable[[dict], dict], rising: Callable[[], bool] = lambda: False) -> None:
        """degrees: angles by joint name from servo counts. rising: on his way up from the floor nothing is counted."""
        self.senses, self.degrees, self.rising = senses, degrees, rising
        self.at = At()
        self.lost_t = 0.0  # when he last did not know what his legs did
        self._read: dict[int, tuple] = {}  # the round before: when each joint was read, and where it was
        self._feet: list | None = None  # where they were then, seen from the middle between his hips
        self._hips = (0.0, 0.0)  # mm
        self._on, self._level = 0, 0.0  # the foot that carries him; how much higher the left one seems when both do
        senses.on_round.append(self.reads)

    def reads(self, began: float) -> None:
        """All his joints have been read once more, one after the other, since `began`. A leg moves by a centimetre
        meanwhile, so where was each of them at that moment?"""
        s, was = self.senses, self._read
        self._read = {i: (s.raw_t[i], s.raw[i]) for i in SERVOS}
        if not was:  # the first round: nothing has been missed
            return
        attitude = s.attitude_at(began)
        if attitude is None or any(p is None or began - t > LONGEST_S for t, p in was.values()):
            self._feet, self.lost_t = None, began
            return
        up, heading = attitude
        if self.rising() or -up[0] < OVER:
            self._feet = None
            return
        angle = self.degrees({i: p if (now := self._read[i])[0] <= t or now[1] is None else
                              p + (now[1] - p) * (began - t) / (now[0] - t) for i, (t, p) in was.items()})
        feet = [upright(ankle(side, *(math.radians(angle[f"{name}_{part}"]) for part in PARTS)), up, heading)
                for name, side in (("left", 1), ("right", -1))]
        higher = feet[0][2] - feet[1][2]
        if self._feet is None or not s.moving:
            self._level = higher
        if (higher - self._level) * (1, -1)[self._on] > OTHER_MM:
            self._on = 1 - self._on
        middle = [(left + right) / 2 for left, right in zip(*feet)]
        if self._feet is None:  # he goes on from where he was
            self._hips = 1000 * self.at.x - middle[0], 1000 * self.at.y - middle[1]
        else:
            self._hips = tuple(h + a - b for h, a, b in zip(self._hips, self._feet[self._on], feet[self._on]))
        self._feet = feet
        self.at = At((self._hips[0] + middle[0]) / 1000, (self._hips[1] + middle[1]) / 1000, heading)
