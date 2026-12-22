"""Which get-up fits the way Tony is lying.

tonyd notices the fall, lets the body go limp and still, and asks `recovery(state)`. This module only chooses the
moves: it commands nothing, and tonyd does not ask while the stop latch is set, so a stopped robot stays down.

`state` needs `up` (the world's up direction in IMU axes, any length) or `acc` (the accelerometer at rest, which reads
the same direction), and `attempt`, the number of get-ups already tried since this fall.

IMU axes, from readings on the robot: standing gives acc = (-1, 0, 0) g and lying on the back (0, 0, -1) g. The y axis
follows from the right-hand rule (+1 g on the left side) and has not been read on the robot, so nothing here depends
on its sign.
"""

from __future__ import annotations

import math

FRONT, BACK = ("get_up_front",), ("get_up_back",)
TRIES = 4
UPRIGHT_DEG = 35.0  # leaning less than this is standing, not lying
SIDE_LEAN = 0.35  # |z| below this (within 20 degrees of flat on the side): no clear front or back


def _field(state, name, default=None):
    return state.get(name, default) if isinstance(state, dict) else getattr(state, name, default)


def _up(state) -> tuple[float, float, float] | None:
    got = _field(state, "up")
    got = _field(state, "acc") if got is None else got
    if got is None or len(got) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in got):
        return None
    size = math.sqrt(sum(v * v for v in got))
    return tuple(v / size for v in got) if size > 0.3 else None  # near 0 g is free fall, not a direction


def lying(state) -> str | None:
    """"upright", "front", "back", "left", "right", "head" (upside down), or None when the IMU gives no direction."""
    up = _up(state)
    if up is None:
        return None
    x, y, z = up
    if -x > math.cos(math.radians(UPRIGHT_DEG)):
        return "upright"
    if x > 0.8:
        return "head"
    if abs(z) >= SIDE_LEAN and abs(z) >= 0.5 * abs(y):
        return "front" if z > 0 else "back"
    return "left" if y > 0 else "right"


def recovery(state) -> list[str] | None:
    """Move names to play now, in order, or None: already up, no IMU, or out of tries."""
    side, attempt = lying(state), int(_field(state, "attempt", 0) or 0)
    if side in (None, "upright") or attempt >= TRIES:
        return None
    if side in ("front", "back"):
        return list(FRONT if side == "front" else BACK)
    # On a side (or on the head) either get-up also rolls him over. Take the one he already leans towards, and the
    # other one on the next try.
    towards_front = _up(state)[2] > 0
    return list(FRONT if towards_front != bool(attempt % 2) else BACK)
