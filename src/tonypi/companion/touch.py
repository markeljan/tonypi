"""Feeling being handled: tonyd's IMU and joint readings while Tony himself is not moving.

When no job runs, any change in tilt, heading, linear acceleration or joint positions came from outside: someone
picked Tony up, turned him, laid him down or moved his arm. No model; thresholds on tonyd `state` (and optionally
`joints`) samples. Events: "lifted", "turned", "tilted", "limb_moved", "set_down".
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

# servo id -> body part (CLAUDE.md joint map: L/R 1/9 ankle roll ... 8/16 shoulder pitch)
PARTS = {**{i: "left leg" for i in (1, 2, 3, 4, 5)}, **{i: "left arm" for i in (6, 7, 8)},
         **{i: "right leg" for i in (9, 10, 11, 12, 13)}, **{i: "right arm" for i in (14, 15, 16)}}


@dataclass
class TouchEvent:
    kind: str  # lifted | turned | tilted | limb_moved | set_down
    detail: str = ""
    parts: list[str] = field(default_factory=list)
    t: float = 0.0

    def say(self) -> str:
        return {
            "lifted": "Someone picked me up or is shaking me.",
            "turned": f"Someone turned me around{(' ' + self.detail) if self.detail else ''}.",
            "tilted": f"Someone tilted me{(' ' + self.detail) if self.detail else ''}.",
            "limb_moved": f"Someone is moving my {' and '.join(self.parts) or 'limbs'}.",
            "set_down": "I've been put down and I'm still again.",
        }.get(self.kind, self.kind)


class HandlingDetector:
    """feed(state) with tonyd `state` dicts (and joints when available); returns TouchEvents."""

    def __init__(self, accel_deg: float = 10.0, tilt_deg: float = 15.0, turn_deg: float = 25.0,
                 joint_counts: int = 30, settle_s: float = 2.0, after_job_s: float = 2.0, clock=time.monotonic) -> None:
        self.accel_deg, self.tilt_deg, self.turn_deg = accel_deg, tilt_deg, turn_deg
        self.joint_counts, self.settle_s, self.after_job_s = joint_counts, settle_s, after_job_s
        self.clock = clock
        self.rest: dict | None = None  # tilt / heading / joints when Tony was last still
        self.handled = False
        self.handled_t = -1e9
        self.still_since: float | None = None
        self.job_end_t = -1e9
        self._accel_n = 0
        self._last_tilt: float | None = None

    def reset(self) -> None:
        self.rest, self.handled, self.still_since = None, False, None

    def feed(self, st: dict, joints: dict | None = None) -> list[TouchEvent]:
        now = self.clock()
        if st.get("busy"):
            self.job_end_t = now
            self.reset()  # Tony moves himself: the rest pose is whatever he ends in
            return []
        if now - self.job_end_t < self.after_job_s:
            return []  # still settling after his own move
        tilt, raw, heading = st.get("tilt_deg"), st.get("tilt_raw_deg"), st.get("heading_deg")
        if tilt is None:
            return []
        if self.rest is None:
            self.rest = {"tilt": tilt, "heading": heading, "joints": dict(joints or {})}
            self._last_tilt = tilt
            return []
        events: list[TouchEvent] = []
        # linear acceleration: the accelerometer-only tilt leaves the fused one when he is lifted / shaken
        moving = False
        if raw is not None and abs(raw - tilt) >= self.accel_deg:
            self._accel_n += 1
            if self._accel_n >= 2:
                moving = True
                if not self.handled:
                    events.append(TouchEvent("lifted", t=now))
        else:
            self._accel_n = 0
        dtilt = tilt - self.rest["tilt"]
        if abs(dtilt) >= self.tilt_deg and not any(e.kind == "lifted" for e in events) and not self.handled:
            how = "onto my back" if tilt > 150 else "face down" if tilt < 30 and self.rest["tilt"] > 60 else ""
            events.append(TouchEvent("tilted", how, t=now))
        if heading is not None and self.rest.get("heading") is not None:
            dh = (heading - self.rest["heading"] + 180) % 360 - 180
            if abs(dh) >= self.turn_deg and not self.handled:
                events.append(TouchEvent("turned", f"{abs(dh):.0f} degrees to the {'left' if dh > 0 else 'right'}",
                                         t=now))
                moving = True
        if joints and not self.rest.get("joints"):
            self.rest["joints"] = dict(joints)  # the first joint reading since he was last still
        elif joints:
            moved = sorted({PARTS.get(int(k), f"servo {k}") for k, v in joints.items()
                            if k in self.rest["joints"] and v is not None and self.rest["joints"][k] is not None
                            and abs(v - self.rest["joints"][k]) >= self.joint_counts})
            if moved:
                events.append(TouchEvent("limb_moved", parts=moved, t=now))
                self.rest["joints"] = dict(joints)  # report each new movement once
                moving = True
        if self._last_tilt is not None and abs(tilt - self._last_tilt) > 2.0:
            moving = True
        self._last_tilt = tilt
        if events:
            self.handled, self.handled_t, self.still_since = True, now, None
        if self.handled:
            if moving:
                self.still_since, self.handled_t = None, now
            elif self.still_since is None:
                self.still_since = now
            elif now - self.still_since >= self.settle_s:
                events.append(TouchEvent("set_down", t=now))
                self.handled = False
                self.rest = {"tilt": tilt, "heading": heading, "joints": dict(joints or self.rest.get("joints") or {})}
        return events
