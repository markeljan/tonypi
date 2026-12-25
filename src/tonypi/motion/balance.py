"""Keeping his balance in a pose: the ankles he stands on answer what the balance sensor says.

`Balanced` plays the frames of a move (lab/moves.py) like any other, and on top of them the ankle of the leg that
carries him takes off what he leans away from the pose. A move file asks for it with `"balance": "left"`, "right" or
"both".

On one leg on his carpet nothing else holds him: it gives way like a spring, and he swings on it. In the simulator he
ends on the floor in 42 to 45 of 192 worlds without this, and in one with it. On both feet he needs it when he has just
got up: he used to reach his feet and tip back over, in one of ten falls.
It answers how fast he tips more than how far. From the sensor to the ankle takes a tenth of a second, so a strong
answer to the angle comes when he is on his way back already: that threw him over twice on 24 December 2026
(docs/MOVES.md).

Which way: one degree more of either ankle joint takes one degree off his lean, forward and to the left, on both legs.
That is so in the model (tests/test_motion_balance.py) and in the recordings of those two falls.

It has `start`, `step` and `done` like `gait.Walk`, so it runs wherever a walk runs.
"""

from __future__ import annotations

import bisect
import math

PER_DEG, PER_DPS, PER_DEG_S = 0.4, 0.2, 0.6  # degrees of ankle per degree off, per degree/s, and per degree and second
# On both feet he needs only so much of the first two. His sensor knows how fast he tips forward only in steps of 15.6
# degrees/s, so with all of it his ankles jerk by 3 degrees at a time: in the disco dance that made his feet slip round.
BOTH = 0.5
MOST, FASTEST = 8.0, 200.0  # degrees, and degrees/s, that the ankle goes away from the pose
NEAR, FAR = 20.0, 40.0  # degrees off: up to the first the ankle does what it can, from the second on nothing: he falls
EASE_S = 0.4  # it begins and ends gently; before and after the move he stands on both feet
LEGS = {"left": ("left",), "right": ("right",), "both": ("left", "right")}


def felt(state) -> tuple[float, float, float, float] | None:
    """How he leans forward and to the left (degrees), and how fast (degrees/s). None without a balance sensor."""
    get = state.get if isinstance(state, dict) else lambda k: getattr(state, k, None)
    if state is None or (up := get("up")) is None:
        return None
    # IMU axes: x down, y right, z backward (upright: up = (-1, 0, 0))
    gyro = (0.0, 0.0, 0.0) if (g := get("gyro")) is None else g
    return math.degrees(math.atan2(up[2], -up[0])), math.degrees(math.atan2(up[1], -up[0])), -gyro[1], gyro[2]


def lean(pose: dict[str, float], leg: str) -> tuple[float, float]:
    """How far the torso leans forward and to the left (degrees) while the sole of that leg is flat on the floor."""
    hip, bend, ankle = (math.radians(d) for d in (
        pose[f"{leg}_hip_roll"], pose[f"{leg}_hip_pitch"] + pose[f"{leg}_knee"] + pose[f"{leg}_ankle_pitch"],
        pose[f"{leg}_ankle_roll"]))
    # what is up for the sole, turned through the ankle, the knee and the hip into the torso: x left, y back, z up
    x, y, z = math.sin(ankle), -math.cos(ankle) * math.sin(bend), math.cos(ankle) * math.cos(bend)
    x, z = x * math.cos(hip) + z * math.sin(hip), z * math.cos(hip) - x * math.sin(hip)
    return math.degrees(math.atan2(y, z)), math.degrees(math.atan2(-x, z))


class Balanced:
    """`frames`: [(ms, joint name -> degrees)], the first pose with 0 ms. `leg`: the one that carries him, or both."""

    def __init__(self, frames: list[tuple[float, dict[str, float]]], leg: str) -> None:
        self.poses, self.legs, self.ends = [pose for _, pose in frames], LEGS[leg], []
        for ms, _ in frames:
            self.ends.append(ms / 1000 + (self.ends[-1] if self.ends else 0.0))
        self.start()

    def start(self, state=None) -> dict[str, float]:
        self.time, self.held, self.fix, self.done = 0.0, [0.0, 0.0], [0.0, 0.0], False
        return self.pose()

    def pose(self) -> dict[str, float]:
        """What the move alone wants now."""
        k = min(max(1, bisect.bisect_left(self.ends, self.time)), len(self.ends) - 1)
        a, b, t = self.poses[k - 1], self.poses[k], self.ends[k] - self.ends[k - 1]
        share = min(1.0, max(0.0, (self.time - self.ends[k - 1]) / t)) if t else 1.0
        return {joint: a[joint] + (deg - a[joint]) * share for joint, deg in b.items()}

    def step(self, state, dt: float) -> dict[str, float]:
        """The pose to be in `dt` seconds from now."""
        got, pose, fix = felt(state), self.pose(), [0.0, 0.0]
        per_deg, per_dps = (BOTH * PER_DEG, BOTH * PER_DPS) if len(self.legs) == 2 else (PER_DEG, PER_DPS)
        if got is not None:
            pitch, roll, dpitch, droll = got
            want = [sum(both) / len(self.legs) for both in zip(*(lean(pose, leg) for leg in self.legs))]
            off, rate = (pitch - want[0], roll - want[1]), (dpitch, droll)
            near = max(0.0, min(1.0, (FAR - math.hypot(*off)) / (FAR - NEAR)))
            self.held = [_clip(h + near * PER_DEG_S * o * dt, MOST) for h, o in zip(self.held, off)]
            fix = [near * _clip(per_deg * o + per_dps * r + h, MOST) for o, r, h in zip(off, rate, self.held)]
        self.fix = [f + _clip(x - f, FASTEST * dt) for f, x in zip(self.fix, fix)]
        self.time += dt
        self.done = self.time > self.ends[-1] - 1e-6
        ease = max(0.0, min(1.0, self.time / EASE_S, (self.ends[-1] - self.time) / EASE_S))
        pose = self.pose()
        for leg in self.legs:
            pose[f"{leg}_ankle_pitch"] += ease * self.fix[0]
            if len(self.legs) == 1:  # both feet stand wide enough apart to keep him from going over sideways
                pose[f"{leg}_ankle_roll"] += ease * self.fix[1]
        return pose


def _clip(x: float, most: float) -> float:
    return max(-most, min(most, x))
