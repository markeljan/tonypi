"""Feeling hands: while he is not moving himself, every change of tilt, heading, acceleration or joints came from
outside. No model, just thresholds on what the senses already have, looked at ten times a second.

`feed` returns (kind, data) pairs that tonyd publishes as `felt.<kind>`: lifted, tilted, turned, limb_moved, set_down.
"""

from __future__ import annotations

ACCEL_DEG = 10  # the accelerometer alone disagrees this much with the fused tilt: he is lifted or shaken
TILT_DEG, TURN_DEG, JOINT_COUNTS = 15, 25, 30
SETTLE_S = 2.0  # still this long = put down again
AFTER_MOVE_S = 2.0  # his own move is still ringing
PARTS = {**dict.fromkeys((1, 2, 3, 4, 5), "left leg"), **dict.fromkeys((6, 7, 8), "left arm"),
         **dict.fromkeys((9, 10, 11, 12, 13), "right leg"), **dict.fromkeys((14, 15, 16), "right arm")}


class Touch:
    def __init__(self) -> None:
        self.held = False
        self._rest: tuple[float, float, dict] | None = None  # tilt, heading, joints when he was last left alone
        self._moved_t = -1e9  # his own last move
        self._still_since: float | None = None
        self._shaken = 0
        self._tilt = 0.0
        self._told: tuple[set[str], float] = (set(), -1e9)  # the limbs reported lately, and when

    def feed(self, now: float, moving: bool, tilt: float | None, tilt_raw: float | None, heading: float,
             joints: dict[int, int | None]) -> list[tuple[str, dict]]:
        if moving:
            self._moved_t, self._rest, self.held = now, None, False
        if tilt is None or now - self._moved_t < AFTER_MOVE_S:
            return []
        if self._rest is None:
            self._rest, self._tilt = (tilt, heading, dict(joints)), tilt
            return []
        tilt0, heading0, joints0 = self._rest
        out: list[tuple[str, dict]] = []
        handled = abs(tilt - self._tilt) > 2  # still going on
        self._tilt = tilt
        self._shaken = self._shaken + 1 if tilt_raw is not None and abs(tilt_raw - tilt) >= ACCEL_DEG else 0
        turned = (heading - heading0 + 180) % 360 - 180
        if self._shaken >= 2:
            handled = True
            if not self.held:
                out.append(("lifted", {"text": "Someone picked me up or is shaking me."}))
        elif abs(tilt - tilt0) >= TILT_DEG and not self.held:
            out.append(("tilted", {"text": "Someone tilted me.", "deg": round(tilt - tilt0)}))
        elif abs(turned) >= TURN_DEG and not self.held:
            out.append(("turned", {"text": f"Someone turned me {abs(turned):.0f} degrees to the "
                                           f"{'left' if turned > 0 else 'right'}.", "deg": round(turned)}))
        parts = sorted({PARTS[i] for i, v in joints.items() if v is not None and joints0.get(i) is not None
                        and abs(v - joints0[i]) >= JOINT_COUNTS})
        if parts:
            told = self._told[0] if now - self._told[1] < 2 else set()  # going on and on is told now and then
            if not handled and set(parts) - told:  # limbs swing by themselves while he is shaken or tilted
                out.append(("limb_moved", {"text": f"Someone is moving my {' and '.join(parts)}.", "parts": parts}))
                self._told = (told | set(parts), now)
            handled = True
            self._rest = (tilt0, heading0, dict(joints))
        elif any(v is not None and joints0.get(i) is None for i, v in joints.items()):
            joints0.update({i: v for i, v in joints.items() if joints0.get(i) is None})
        self.held = self.held or bool(out)
        if not self.held or handled or out:
            self._still_since = None
        elif self._still_since is None:
            self._still_since = now
        elif now - self._still_since >= SETTLE_S:
            out.append(("set_down", {"text": "I've been put down and I'm still again."}))
            self.held, self._rest = False, (tilt, heading, dict(joints))
        return out
