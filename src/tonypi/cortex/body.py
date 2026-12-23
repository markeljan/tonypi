"""Body ports: the only way the cortex touches the world.

``SimBody``   a small, deterministic (seeded) kinematic world for tests and preset experiments. It copies the real
              robot's quirks that matter to a brain: asymmetric turns (turn_left ~9 deg/step, turn_right ~2 deg/step,
              measured on the living-room rug 2026-10-29), falls during gaits, servo heating, battery drain, a stop
              latch that only the owner clears, and a camera with a ~60 deg field of view on a pan/tilt head.
``TonydBody`` the real robot. Motion goes only through tonyd's everyday ``execute`` op (the same path as the MCP
              everyday tools), so the curated catalog, temperature/battery refusals, the stop latch and idle torque
              reflexes all still apply. Observe-only unless ``allow_motion`` and the shared robot lock is free.

Observations are feature-at-location tuples, which is what the Thousand-Brains columns consume.
"""

from __future__ import annotations

import fcntl
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from tonypi.core import paths
from tonypi.motion.around import bearing

HFOV_DEG = 91.0  # his head camera, from edge to edge
ROBOT_LOCK = str(paths.robot_lock())

# The everyday motor vocabulary -> tonyd skill names (mirrors mcp_server.move/posture/gesture).
MOVE_SKILLS = {"forward": "walk_forward", "backward": "walk_backward", "turn_left": "turn_left",
               "turn_right": "turn_right", "side_left": "step_left", "side_right": "step_right"}
POSTURE_SKILLS = {"stand": "stand", "squat": "squat", "rest": "lie_down"}
GESTURES = ("wave", "bow", "arms_up", "flap_wings", "kick_left", "kick_right")
EVERYDAY_SKILLS = frozenset(MOVE_SKILLS.values()) | frozenset(POSTURE_SKILLS.values()) | frozenset(GESTURES) | {
    "get_up", "settle", "nod", "shake_head"}


@dataclass
class Observation:
    """A sensed feature. bearing is robot-relative (deg, + = left) including head pan; distance in metres."""

    modality: str  # vision | touch | imu | audio
    feature: str
    bearing_deg: float
    distance_m: float
    confidence: float = 1.0


class BodyPort(Protocol):
    def clock(self) -> float: ...
    def advance(self, dt: float) -> None: ...
    def state(self) -> dict[str, Any]: ...
    def execute(self, skill: str, count: int = 1) -> dict[str, Any]: ...
    def head(self, pan_deg: float, tilt_deg: float) -> dict[str, float]: ...
    def observe(self) -> list[Observation]: ...
    def stop(self) -> None: ...
    def available(self) -> set[str]: ...


# ---- simulation ---------------------------------------------------------------------------------------------------

@dataclass
class SimObject:
    """An object made of features at offsets in its own reference frame (metres)."""

    name: str
    x: float
    y: float
    features: list[tuple[str, float, float]] = field(default_factory=list)  # (feature, dx, dy)

    def points(self) -> list[tuple[str, float, float]]:
        return [(f, self.x + dx, self.y + dy) for f, dx, dy in (self.features or [(self.name, 0.0, 0.0)])]


@dataclass
class SkillPhysics:
    forward_m: float = 0.0
    lateral_m: float = 0.0
    yaw_deg: float = 0.0
    seconds: float = 2.0
    fall_p: float = 0.0
    heat_c: float = 0.15
    noise: float = 0.25  # relative


SIM_SKILLS: dict[str, SkillPhysics] = {
    "walk_forward": SkillPhysics(forward_m=0.045, seconds=1.6, fall_p=0.015, heat_c=0.2),
    "walk_backward": SkillPhysics(forward_m=-0.03, seconds=1.8, fall_p=0.03, heat_c=0.2),
    "turn_left": SkillPhysics(yaw_deg=9.0, seconds=1.5, fall_p=0.01, heat_c=0.175),
    "turn_right": SkillPhysics(yaw_deg=-2.0, seconds=1.5, fall_p=0.01, heat_c=0.175),
    "step_left": SkillPhysics(lateral_m=0.03, seconds=1.4, fall_p=0.02, heat_c=0.15),
    "step_right": SkillPhysics(lateral_m=-0.03, seconds=1.4, fall_p=0.02, heat_c=0.15),
    "stand": SkillPhysics(seconds=1.0, heat_c=0.05),
    "settle": SkillPhysics(seconds=0.8, heat_c=0.025),
    "squat": SkillPhysics(seconds=2.5, heat_c=0.25),
    "lie_down": SkillPhysics(seconds=3.0, heat_c=0.075),
    "get_up": SkillPhysics(seconds=6.0, heat_c=0.5),
    "wave": SkillPhysics(seconds=3.0, heat_c=0.125),
    "bow": SkillPhysics(seconds=3.0, heat_c=0.125),
    "arms_up": SkillPhysics(seconds=2.0, heat_c=0.1),
    "flap_wings": SkillPhysics(seconds=4.0, heat_c=0.2),
    "kick_left": SkillPhysics(seconds=2.5, fall_p=0.08, heat_c=0.25),
    "kick_right": SkillPhysics(seconds=2.5, fall_p=0.08, heat_c=0.25),
    "nod": SkillPhysics(seconds=1.0, heat_c=0.0),
    "shake_head": SkillPhysics(seconds=1.0, heat_c=0.0),
}


class SimBody:
    """Seeded kinematic world. Time only moves when the brain acts or calls ``advance``."""

    def __init__(self, objects: list[SimObject] | None = None, seed: int = 0, battery_v: float = 12.3,
                 hottest_c: float = 40.0, x: float = 0.0, y: float = 0.0, heading_deg: float = 0.0,
                 fall_scale: float = 1.0, view_range_m: float = 3.0, hallucination_rate: float = 0.0) -> None:
        self.rng = random.Random(seed)
        self.objects = list(objects or [])
        self.t = 0.0
        self.x, self.y, self.heading = x, y, heading_deg
        self.pan, self.tilt = 0.0, 0.0
        self.battery_v = battery_v
        self.hottest_c = hottest_c
        self.lying = False
        self.stop_latched = False
        self.fall_scale = fall_scale
        self.view_range_m = view_range_m
        self.hallucination_rate = hallucination_rate  # spurious features per look (a corrupted sensor patch)
        self.jobs: list[dict] = []
        self.calls: list[str] = []
        self._ids = 0

    # time ----------------------------------------------------------------------------------------------------
    def clock(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt
        self.hottest_c = max(35.0, self.hottest_c - 0.05 * dt)  # passive cooling, torque off when idle
        self.battery_v -= 0.00002 * dt

    # senses --------------------------------------------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        return {"busy": False, "tilt_deg": 90.0 if self.lying else round(self.rng.gauss(0, 1.5), 1),
                "heading_deg": round(self.heading + self.rng.gauss(0, 0.3), 1), "lying": self.lying,
                "asleep": False, "battery_mv": int(self.battery_v * 1000), "hottest": [7, round(self.hottest_c, 1)],
                "head_deg": {"pan": self.pan, "tilt": self.tilt}, "stop_latched": self.stop_latched,
                "camera": {"ok": True}}

    def observe(self) -> list[Observation]:
        if self.lying:
            return []
        out = []
        gaze = self.heading + self.pan
        for obj in self.objects:
            for feat, ox, oy in obj.points():
                dx, dy = ox - self.x, oy - self.y
                dist = math.hypot(dx, dy)
                if dist > self.view_range_m or dist < 0.05:
                    continue
                world_bearing = math.degrees(math.atan2(dy, dx))
                rel_gaze = _wrap(world_bearing - gaze)
                if abs(rel_gaze) > HFOV_DEG / 2:
                    continue
                rel = _wrap(world_bearing - self.heading)
                out.append(Observation("vision", feat, round(rel + self.rng.gauss(0, 1.5), 1),
                                       round(max(0.05, dist * (1 + self.rng.gauss(0, 0.08))), 3),
                                       confidence=max(0.2, 1 - dist / (self.view_range_m * 1.2))))
        feats = sorted({f for o in self.objects for f, _, _ in o.points()})
        if feats and self.rng.random() < self.hallucination_rate:
            out.append(Observation("vision", self.rng.choice(feats), round(self.pan + self.rng.uniform(-30, 30), 1),
                                   round(self.rng.uniform(0.3, 2.5), 2), confidence=0.6))
        return out

    def available(self) -> set[str]:
        return set(SIM_SKILLS)

    # acting --------------------------------------------------------------------------------------------------
    def head(self, pan_deg: float, tilt_deg: float) -> dict[str, float]:
        self.pan = max(-60.0, min(60.0, pan_deg))
        self.tilt = max(-40.0, min(25.0, tilt_deg))
        self.advance(0.4)
        self.calls.append(f"head({self.pan:.0f},{self.tilt:.0f})")
        return {"pan": self.pan, "tilt": self.tilt}

    def stop(self) -> None:
        self.calls.append("stop")

    def latch(self) -> None:  # the owner said "stop": only the owner clears it
        self.stop_latched = True

    def execute(self, skill: str, count: int = 1) -> dict[str, Any]:
        self._ids += 1
        self.calls.append(f"{skill}x{count}")
        job: dict[str, Any] = {"id": self._ids, "skill": skill, "count": count, "state": "done", "said": []}
        if skill not in SIM_SKILLS:
            job.update(state="failed", said=[f"unknown skill {skill}"])
            return self._finish(job)
        if self.stop_latched:
            job.update(state="failed", said=["stop latched: waiting for the owner"])
            return self._finish(job)
        if self.battery_v < 10.9 or self.hottest_c >= 81:
            job.update(state="failed", said=["refused: battery or temperature"])
            return self._finish(job)
        if self.lying and skill not in ("get_up", "lie_down"):
            job.update(state="failed", said=["lying: get up first"])
            return self._finish(job)
        p = SIM_SKILLS[skill]
        h0 = self.heading
        max_tilt = 0.0
        for _ in range(count):
            n = lambda: 1 + self.rng.gauss(0, p.noise)  # noqa: E731
            self.heading = _wrap(self.heading + p.yaw_deg * n())
            rad = math.radians(self.heading)
            fwd, lat = p.forward_m * n(), p.lateral_m * n()
            self.x += fwd * math.cos(rad) - lat * math.sin(rad)
            self.y += fwd * math.sin(rad) + lat * math.cos(rad)
            self.advance(p.seconds)
            self.hottest_c += p.heat_c
            self.battery_v -= 0.002
            max_tilt = max(max_tilt, abs(self.rng.gauss(4 if p.fall_p else 1, 2)))
            heat_risk = max(0.0, (self.hottest_c - 60) / 20)
            if self.rng.random() < (p.fall_p * self.fall_scale) * (1 + heat_risk):
                self.lying = True
                max_tilt = 88.0
                job.update(state="failed", said=["fell"])
                break
        if skill == "get_up":
            ok = self.rng.random() < 0.9
            self.lying = not ok
            if not ok:
                job.update(state="failed", said=["get_up did not finish"])
        if skill == "lie_down":
            self.lying = True
        job.update(yaw_deg=round(_wrap(self.heading - h0), 1), max_tilt_deg=round(max_tilt, 1),
                   lying_after=self.lying, duration_s=round(p.seconds * count, 2))
        return self._finish(job)

    def _finish(self, job: dict) -> dict:
        job.setdefault("yaw_deg", 0.0)
        job.setdefault("max_tilt_deg", 0.0)
        job.setdefault("lying_after", self.lying)
        job["hottest_after"] = round(self.hottest_c, 1)
        job["battery_mv"] = int(self.battery_v * 1000)
        self.jobs.append(job)
        return job

    # ground truth for experiments --------------------------------------------------------------------------------
    def distance_to(self, name: str) -> float:
        obj = next(o for o in self.objects if o.name == name)
        return math.hypot(obj.x - self.x, obj.y - self.y)

    def bearing_to(self, name: str) -> float:
        obj = next(o for o in self.objects if o.name == name)
        return _wrap(math.degrees(math.atan2(obj.y - self.y, obj.x - self.x)) - self.heading)


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


# ---- the real robot -----------------------------------------------------------------------------------------------

class MotionRefused(RuntimeError):
    pass


class TonydBody:
    """tonyd through its socket. Observe-only by default."""

    def __init__(self, client=None, allow_motion: bool = False, vision=None, lock_path: str = ROBOT_LOCK,
                 observe_every_s: float = 4.0) -> None:
        self.observe_every_s = observe_every_s  # cloud vision is slow and billed: reuse a look until something moves
        self._seen: tuple[float, list] | None = None
        if client is None:
            from tonypi.tonyd.client import TonydClient
            client = TonydClient()
        self.client = client
        self.allow_motion = allow_motion
        self.vision = vision
        self._lock_fd: int | None = None
        if allow_motion:
            self._take_lock(lock_path)

    def _take_lock(self, path: str) -> None:
        """The shared robot lock (learning runner, autonomy, Claude Code sessions all respect it)."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise MotionRefused(f"the robot is reserved ({path} is held): run observe-only or wait")
        os.ftruncate(fd, 0)
        os.write(fd, f"cortex {os.getpid()}\n".encode())
        self._lock_fd = fd

    def close(self) -> None:
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None

    def clock(self) -> float:
        return time.monotonic()

    def advance(self, dt: float) -> None:
        time.sleep(dt)

    def state(self) -> dict[str, Any]:
        return self.client.state()

    def available(self) -> set[str]:
        try:
            cat = self.client.call("catalog")["skills"]
        except Exception:
            return set()
        return {name for name, e in cat.items() if e.get("available", True)} & EVERYDAY_SKILLS

    def execute(self, skill: str, count: int = 1) -> dict[str, Any]:
        if not self.allow_motion:
            raise MotionRefused("observe-only: start the cortex with --allow-motion to move")
        if skill not in EVERYDAY_SKILLS:
            raise MotionRefused(f"{skill} is not an everyday library action")
        self._seen = None
        return self.client.call("execute", timeout=185, skill=skill, count=max(1, min(5, int(count))),
                                wait=True, wait_s=180)["job"]

    def head(self, pan_deg: float, tilt_deg: float) -> dict[str, float]:
        self._seen = None
        return self.client.head(pan_deg=pan_deg, tilt_deg=tilt_deg)

    def stop(self) -> None:
        self.client.stop(latch=False)

    def observe(self) -> list[Observation]:
        if self.vision is None:
            return []
        now = time.monotonic()
        if self._seen is not None and now - self._seen[0] < self.observe_every_s:
            return list(self._seen[1])
        shot = self.client.snapshot()
        head = shot.get("head_deg") or {}
        obs = self.vision(shot["path"], float(head.get("pan", 0.0)))
        self._seen = (now, obs)
        return list(obs)


def lab_color_vision(colors_path: Path | None = None, min_area: int = 400):
    """Colour-blob detector over data/lab_colors.yaml (needs the ``vision`` extra). Bearing from the blob's image
    column (motion/around.py knows the lens); distance is a rough apparent-size guess (confidence reflects that)."""
    import cv2  # noqa: PLC0415 - optional extra
    import numpy as np
    import yaml

    path = colors_path or Path(__file__).resolve().parents[3] / "data" / "lab_colors.yaml"
    ranges = yaml.safe_load(path.read_text())

    def detect(image_path: str, pan_deg: float) -> list[Observation]:
        img = cv2.imread(image_path)
        if img is None:
            return []
        lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB)
        h, w = img.shape[:2]
        out = []
        for name, r in ranges.items():
            if name in ("black", "white"):
                continue
            mask = cv2.inRange(lab, np.array(r["min"]), np.array(r["max"]))
            n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
            for i in range(1, n):
                area = stats[i, cv2.CC_STAT_AREA]
                if area < min_area:
                    continue
                cx = cents[i][0]
                dist = max(0.1, 0.25 * math.sqrt((w * h) / area) / 4)
                out.append(Observation("vision", name, round(pan_deg + bearing(cx / w), 1), round(dist, 2), confidence=0.5))
        return out

    return detect


VISION_SCHEMA = {
    "type": "object",
    "properties": {"objects": {"type": "array", "items": {
        "type": "object",
        "properties": {"label": {"type": "string"}, "x_center": {"type": "number"},
                       "distance_m": {"type": ["number", "null"]}, "confidence": {"type": "number"}},
        "required": ["label", "x_center", "distance_m", "confidence"], "additionalProperties": False}}},
    "required": ["objects"],
    "additionalProperties": False,
}

VISION_PROMPT = (
    "This is the head camera of Tony, a 35 cm humanoid robot standing on the floor (640x480, ~60 deg horizontal "
    "field of view). List the distinct objects and people you can see, at most 12. For each: label (short snake_case "
    "noun, the same word every time for the same kind of thing, e.g. red_ball, chair, person, door), x_center (0 = "
    "left edge, 1 = right edge, the object's horizontal centre), distance_m (your estimate of the floor distance "
    "from the robot in metres, null if you cannot tell) and confidence (0..1).")


def claude_vision(model: str = "claude-opus-5-6", effort: str = "low", client=None):
    """Perception on the flagship cloud model (owner, 2026-12-09: flagship models over wifi, nothing local).
    Returns labelled objects with a bearing from the image column and the model's distance estimate."""
    import base64

    if client is None:
        import anthropic

        client = anthropic.Anthropic()

    def detect(image_path: str, pan_deg: float) -> list[Observation]:
        data = base64.standard_b64encode(Path(image_path).read_bytes()).decode()
        response = client.beta.messages.create(
            model=model,
            max_tokens=4096,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": VISION_SCHEMA}},
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
                {"type": "text", "text": VISION_PROMPT}]}],
        )
        if response.stop_reason != "end_turn":  # declined, cut off, or it never fitted the schema
            return []
        import json

        text = next((b.text for b in response.content if b.type == "text"), "")
        out = []
        for o in (json.loads(text).get("objects") if text else []) or []:
            x = max(0.0, min(1.0, float(o["x_center"])))
            dist = o.get("distance_m")
            out.append(Observation("vision", str(o["label"]).strip().lower().replace(" ", "_"),
                                   round(pan_deg + bearing(x), 1),
                                   round(float(dist), 2) if dist else 1.5,
                                   confidence=max(0.1, min(1.0, float(o.get("confidence", 0.5)))
                                                  * (1.0 if dist else 0.5))))
        return out

    return detect
