"""Tony's body in MuJoCo: the pinned PAB47 model plus the corrections that make it agree with the OEM moves.

Every simulator of Tony should load the model here, so a move that passes in one passes in all of them:

    model = body_model.load_model(repository() / "model" / "scene.xml")

Three corrections, the first two found by replaying Hiwonder's own action groups (docs/MOVES.md):

1. Joint ranges. The pinned model stops the hip at -62 degrees, but 45 of the 116 OEM moves drive it as far as -107,
   and the OEM front get-up can only stand up when it gets there. `RANGE_DEG` is the pinned range widened to what the
   OEM files command. A commanded angle is not a measured one: once the joints have been read at these angles on the
   real body, those numbers belong here.
2. Floor contact. The pinned collision shapes are shrunk so neighbouring parts don't touch each other, which leaves the
   torso 30 mm too thin when Tony lies down. The CAD outline of every part (except the soles, which were measured on a
   real robot) is added as a shape that touches the floor and nothing else.
3. Hands. The pinned model carries a 57 g gripper servo in each hand. Tony has fixed hands, no servos 17 and 18.
"""

from __future__ import annotations

import math
from pathlib import Path

# Degrees in the model's joint frame. "l"/"r" where a joint is mirrored.
RANGE_DEG: dict[str, tuple[float, float] | dict[str, tuple[float, float]]] = {
    "ankle_roll": (-125.0, 125.0),
    "ankle_pitch": (-88.0, 112.8),
    "knee": (-120.0, 160.0),
    "hip_pitch": (-110.0, 114.0),
    "hip_roll": {"l": (-125.0, 62.0), "r": (-62.0, 125.0)},
    "elbow": {"l": (-118.0, 125.0), "r": (-125.0, 118.0)},
    "shoulder_roll": {"l": (-101.0, 180.0), "r": (-180.0, 101.0)},
    "shoulder_pitch": (-174.0, 75.0),
}
FLOOR_ONLY = 2  # contact bit shared by the floor and the outlines, and by nothing else
OUTLINE_FRICTION = (0.7, 0.005, 0.0001)  # painted aluminium and plastic, less grip than the rubber soles


def range_deg(joint: str) -> tuple[float, float] | None:
    """Allowed angles of a model joint such as "l_hip_pitch"; None for the head and the grippers."""
    side, _, part = joint.partition("_")
    got = RANGE_DEG.get(part) if side in ("l", "r") else None
    return got[side] if isinstance(got, dict) else got


def load_spec(path: Path | str):
    """The corrected model as an editable MjSpec."""
    import mujoco as mj

    spec = mj.MjSpec.from_file(str(path))
    ranges = {}
    for joint in spec.joints:
        limits = range_deg(joint.name)
        if limits:
            ranges[joint.name] = joint.range = [math.radians(v) for v in limits]
    for actuator in spec.actuators:
        if actuator.name in ranges:
            actuator.ctrlrange = ranges[actuator.name]
    for side in "lr":
        if (servo := spec.geom(f"{side}_gripper_servo")) is not None:
            servo.mass = 1e-4
    for geom in list(spec.geoms):
        if geom.type != mj.mjtGeom.mjGEOM_MESH or not geom.name.endswith("_vis") or "ankle_roll" in geom.name:
            continue
        outline = geom.parent.add_geom()
        outline.name = geom.name.removesuffix("_vis") + "_outline"
        outline.type, outline.meshname = mj.mjtGeom.mjGEOM_MESH, geom.meshname
        outline.pos, outline.quat = geom.pos, geom.quat
        outline.contype, outline.conaffinity, outline.condim = FLOOR_ONLY, 0, 3
        outline.friction, outline.priority = OUTLINE_FRICTION, 1
        outline.group, outline.density, outline.mass = 5, 0, 0
    spec.geom("floor").conaffinity |= FLOOR_ONLY
    return spec


def load_model(path: Path | str):
    return load_spec(path).compile()
