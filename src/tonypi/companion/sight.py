"""Seeing all the time: a cheap motion detector on the head camera, and a flagship cloud look when something changes.

The camera frame is compared with the last one (small grayscale, no model). Motion, a new scene or a covered lens
triggers a look by a cloud vision model (tonypi.mind.models, "look") that says who is there, whether they face Tony and
what they do. Looks are rate-limited; a still room costs nothing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from tonypi.mind.models import ask
from tonypi.motion import around


@dataclass
class Motion:
    fraction: float  # share of the frame that changed
    cx: float  # centre of the change, 0..1 (left..right)
    cy: float
    dark: bool = False  # the frame went dark (lens covered, lights off)
    brightness: float = 0.0


@dataclass
class Percept:
    """What a look saw."""
    people: list[dict] = field(default_factory=list)  # {"facing": bool, "x": 0..1, "distance_m": float|None, "gesture": str}
    summary: str = ""
    notable: str = ""  # one of NOTABLE ("" = nothing)
    t: float = 0.0
    head_pan: float = 0.0

    @property
    def facing(self) -> bool:
        return any(p.get("facing") for p in self.people)

    @property
    def gesture(self) -> str:
        for p in self.people:
            g = (p.get("gesture") or "").lower()
            if g and g != "none":
                return g
        return ""


class MotionDetector:
    """feed(gray) with small grayscale frames (uint8 2-D); returns Motion or None (first frame, head moving)."""

    def __init__(self, pixel_delta: int = 25, dark_level: float = 18.0) -> None:
        self.pixel_delta, self.dark_level = pixel_delta, dark_level
        self.prev: np.ndarray | None = None

    def reset(self) -> None:
        self.prev = None

    def feed(self, gray: np.ndarray, head_moving: bool = False) -> Motion | None:
        gray = gray.astype(np.int16)
        prev, self.prev = self.prev, gray
        if prev is None or head_moving or prev.shape != gray.shape:
            return None
        diff = np.abs(gray - prev) > self.pixel_delta
        frac = float(diff.mean())
        bright = float(gray.mean())
        if diff.any():
            ys, xs = np.nonzero(diff)
            cx, cy = float(xs.mean()) / gray.shape[1], float(ys.mean()) / gray.shape[0]
        else:
            cx = cy = 0.5
        dark = bright < self.dark_level and float(prev.mean()) >= 3 * self.dark_level
        return Motion(frac, cx, cy, dark, bright)


# What he speaks up about without being asked. In words of its own the model found everybody notable who walked through the
# room, and he remarked on them three times in two minutes (2026-12-23).
NOTABLE = ("an animal is here", "something fell over or broke", "somebody is in danger", "somebody holds something up to me")
LOOK_SCHEMA = {
    "type": "object",
    "properties": {
        "people": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "facing": {"type": "boolean", "description": "looking at the camera / towards the robot"},
                "x": {"type": "number", "description": "horizontal centre in the image, 0 left .. 1 right"},
                "distance_m": {"type": ["number", "null"]},
                "gesture": {"type": "string", "enum": ["none", "waving", "pointing", "beckoning"],
                            "description": "at the robot, not at somebody else"},
            },
            "required": ["facing", "x", "distance_m", "gesture"], "additionalProperties": False}},
        "summary": {"type": "string", "description": "one short sentence: what the robot sees"},
        "notable": {"type": "string", "enum": ["nothing", *NOTABLE],
                    "description": "nothing, when people only come, go, sit, work or talk"},
    },
    "required": ["people", "summary", "notable"], "additionalProperties": False,
}
MODEST = " If somebody is not fully dressed, say no more than that somebody is there."
LOOK_PROMPT = ("You are the eyes of Tony, a small humanoid robot that lives on the floor with its owner. This is its "
               "head camera now{why}. List the people you see (are they facing the robot, where, how far, any "
               "gesture at it), say in one short sentence what you see, and whether there is something that a companion "
               "animal would call out about. Mostly there is nothing." + MODEST)


def look(jpeg: bytes, why: str = "") -> Percept:
    """What is there? Blocks for a few seconds; raises when no model can be reached."""
    d = ask(LOOK_PROMPT.format(why=f" ({why})" if why else ""), [jpeg], LOOK_SCHEMA, job="look", timeout=20)
    return Percept(d["people"], d["summary"], d["notable"] if d["notable"] in NOTABLE else "", time.monotonic())


def bearing(head_pan: float, x: float) -> float:
    """Head pan (deg, + = left) that centres image position x."""
    return max(-60.0, min(60.0, head_pan + around.bearing(x)))
