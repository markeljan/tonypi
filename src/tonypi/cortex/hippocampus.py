"""Hippocampus: where am I, what is where, what happened, and offline replay.

- Path integration (grid/head-direction cell analogue): heading from the IMU when tonyd reports it (differences
  only: it drifts), otherwise from the cerebellum's predicted yaw; position from the cerebellum's predicted
  displacement. This estimate is what the cortical columns use as "location", so its drift is measurable.
- Cognitive map (place memory): last allocentric location of every recognised object, with a confidence that fades.
- Episodic memory: a bounded list of (context, action, outcome, reward, surprise) episodes, optionally appended to
  a JSONL file so experiments and the real robot keep a record.
- Replay ("sleep"): re-present the most surprising episodes to the cerebellum and basal ganglia at a reduced
  learning rate, the way sharp-wave ripples replay experience to cortex during rest.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Episode:
    t: float
    context: str
    action: str
    job: dict[str, Any]
    reward: float
    surprise: float
    pose: tuple[float, float, float]


@dataclass
class Place:
    x: float
    y: float
    t: float
    confidence: float
    seen: int = 1


@dataclass
class Hippocampus:
    capacity: int = 2000
    log_path: Path | None = None
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    places: dict[str, Place] = field(default_factory=dict)
    episodes: deque = field(default_factory=lambda: deque(maxlen=2000))
    _imu_heading0: float | None = None
    _imu_offset: float = 0.0

    name = "hippocampus"

    def __post_init__(self) -> None:
        self.episodes = deque(self.episodes, maxlen=self.capacity)

    def integrate(self, yaw_deg: float, forward_m: float, lateral_m: float, imu_heading: float | None = None) -> None:
        """Update the pose after a movement. ``imu_heading`` (absolute, drifting) wins over predicted yaw."""
        if imu_heading is not None:
            self.heading = _wrap(imu_heading + self._imu_offset)
        else:
            self.heading = _wrap(self.heading + yaw_deg)
        rad = math.radians(self.heading)
        self.x += forward_m * math.cos(rad) - lateral_m * math.sin(rad)
        self.y += forward_m * math.sin(rad) + lateral_m * math.cos(rad)

    def calibrate_imu(self, imu_heading: float | None) -> None:
        """Anchor IMU heading to the current estimate (called once at start)."""
        if imu_heading is not None:
            self._imu_offset = _wrap(self.heading - imu_heading)

    def remember_place(self, name: str, x: float, y: float, t: float, confidence: float) -> float:
        """Store an object location. Returns how far it moved from where we thought it was (a prediction error)."""
        old = self.places.get(name)
        if old is None:
            self.places[name] = Place(x, y, t, confidence)
            return float("inf")
        moved = math.hypot(x - old.x, y - old.y)
        w = max(0.3, confidence / (confidence + old.confidence))  # recency matters: things (and I) move
        old.x, old.y = old.x + w * (x - old.x), old.y + w * (y - old.y)
        old.t, old.seen = t, old.seen + 1
        old.confidence = min(2.0, old.confidence + confidence)
        return moved

    def fade(self, dt: float, half_life_s: float = 120.0) -> None:
        k = 0.5 ** (dt / half_life_s)
        for p in self.places.values():
            p.confidence *= k

    def egocentric(self, name: str) -> tuple[float, float] | None:
        """(bearing deg, distance m) to a remembered place from the current pose estimate."""
        p = self.places.get(name)
        if p is None:
            return None
        dx, dy = p.x - self.x, p.y - self.y
        return _wrap(math.degrees(math.atan2(dy, dx)) - self.heading), math.hypot(dx, dy)

    def record(self, ep: Episode) -> None:
        self.episodes.append(ep)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(ep), default=str) + "\n")

    def replay(self, cerebellum, basal_ganglia, n: int = 20, lr_scale: float = 0.3) -> int:
        """Consolidate: re-learn from the n most surprising episodes at a reduced learning rate."""
        top = sorted(self.episodes, key=lambda e: -e.surprise)[:n]
        lr, cerebellum.lr = cerebellum.lr, cerebellum.lr * lr_scale
        alpha, basal_ganglia.alpha = basal_ganglia.alpha, basal_ganglia.alpha * lr_scale
        ws, cerebellum.ws = cerebellum.ws, None
        try:
            for ep in top:
                if ep.job:
                    cerebellum.update(ep.job)
                basal_ganglia.learn(ep.context, ep.action, ep.reward, post=False)
        finally:
            cerebellum.lr, basal_ganglia.alpha, cerebellum.ws = lr, alpha, ws
        return len(top)


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0
