"""Seeing all the time: a cheap motion detector on the head camera, and a flagship cloud look when something changes.

The camera frame is compared with the last one (small grayscale, no model). Motion, a new scene or a covered lens
triggers a look by a cloud vision model (Claude Opus 5.5 by default, owner's model policy) that says who is there,
whether they face Tony and what they do. Looks are rate-limited; a still room costs nothing.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger("tonypi.companion.sight")

HFOV_DEG = 60.0
VISION_MODEL = os.environ.get("TONYPI_SIGHT_MODEL", "claude-opus-5-5")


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
    notable: str = ""  # something a companion would react to ("" = nothing)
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


def decode_gray(jpeg: bytes, size: tuple[int, int] = (80, 60)) -> np.ndarray | None:
    """A JPEG to a small grayscale array (Pillow, else OpenCV); None if neither is installed."""
    try:
        import io

        from PIL import Image

        return np.asarray(Image.open(io.BytesIO(jpeg)).convert("L").resize(size))
    except ImportError:
        pass
    try:
        import cv2

        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        return None if img is None else cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    except ImportError:
        return None


LOOK_SCHEMA = {
    "type": "object",
    "properties": {
        "people": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "facing": {"type": "boolean", "description": "looking at the camera / towards the robot"},
                "x": {"type": "number", "description": "horizontal centre in the image, 0 left .. 1 right"},
                "distance_m": {"type": ["number", "null"]},
                "gesture": {"type": "string", "description": "none, waving, pointing, beckoning, talking, ..."},
            },
            "required": ["facing", "x", "distance_m", "gesture"], "additionalProperties": False}},
        "summary": {"type": "string", "description": "one short sentence: what the robot sees"},
        "notable": {"type": "string", "description": "something a pet or companion would react to, else ''"},
    },
    "required": ["people", "summary", "notable"], "additionalProperties": False,
}
LOOK_PROMPT = ("You are the eyes of Tony, a small humanoid robot that lives on the floor with its owner. This is its "
               "head camera now{why}. List the people you see (are they facing the robot, where, how far, any "
               "gesture at it), say in one short sentence what you see, and name anything a companion animal would "
               "react to (someone arriving, waving, calling it over, a pet, something falling); '' if nothing.")


def claude_look(model: str = VISION_MODEL, effort: str = "low", client=None):
    """A look function (jpeg bytes, why) -> Percept, using the Anthropic API (ANTHROPIC_API_KEY)."""
    if client is None:
        import anthropic

        client = anthropic.Anthropic()

    def look(jpeg: bytes, why: str = "") -> Percept:
        r = client.messages.create(
            model=model, max_tokens=1500,
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": LOOK_SCHEMA}},
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": base64.b64encode(jpeg).decode()}},
                {"type": "text", "text": LOOK_PROMPT.format(why=f" ({why})" if why else "")}]}])
        if getattr(r, "stop_reason", None) == "refusal":
            return Percept(summary="(no answer)", t=time.monotonic())
        text = "".join(getattr(b, "text", "") for b in r.content if getattr(b, "type", "") == "text")
        d = json.loads(text)
        return Percept(people=d.get("people") or [], summary=d.get("summary", ""), notable=d.get("notable", ""),
                       t=time.monotonic())
    return look


def bearing(head_pan: float, x: float) -> float:
    """Head pan (deg, + = left) that centres image position x."""
    return max(-60.0, min(60.0, head_pan + (0.5 - x) * HFOV_DEG))
