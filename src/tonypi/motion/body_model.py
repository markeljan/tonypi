"""Tony's body in MuJoCo: the pinned PAB47 model plus the corrections that make it do what the real Tony did.

Every simulator of Tony should load the model here, so a move that passes in one passes in all of them:

    model = body_model.load_model(repository() / "model" / "scene.xml")

The pinned model is the CAD of a TonyPi Pro. What does not fit Tony was found by replaying Hiwonder's own moves and
recordings of the real Tony: getting up from the back (four times, and once with an arm that got stuck), getting up from
the front, and leaning sideways until he fell (docs/MOVES.md). Which servo count is which angle belongs to
lab/calibration.py; that was the largest error of all.

1. Joint ranges. The pinned model stops the hip at -62 degrees, but Hiwonder's moves drive it as far as -85. `RANGE_DEG`
   is the pinned range widened to what their files command. A commanded angle is not a measured one: once the joints
   have been read at these angles on the real body, those numbers belong here, as they do for the ankles.
2. Floor contact. The pinned collision shapes are shrunk so neighbouring parts don't touch each other, which leaves the
   torso 30 mm too thin when Tony lies down. The CAD outline of every part above the ankle is added as a shape that
   touches the floor and nothing else.
3. Feet. The servo that rolls the ankle is screwed to the foot plate and rolls with it. In the pinned model it hangs
   from the shank, where it pushed a tilted foot off the floor. `SOLE` is the plate as measured on photos of Tony.
4. Hands. Tony has fixed hands, no servos 17 and 18, and they end 11 mm earlier.
5. Weight. The battery sits in the middle; in the pinned model it is 15 mm to the left.
"""

from __future__ import annotations

import math
from pathlib import Path

# Degrees in the model's joint frame. "l"/"r" where a joint is mirrored.
RANGE_DEG: dict[str, tuple[float, float] | dict[str, tuple[float, float]]] = {
    "ankle_roll": {"l": (-28.5, 125.0), "r": (-125.0, 28.5)},  # outward: where the real ankles stop
    "ankle_pitch": (-106.0, 112.8),
    "knee": (-120.0, 158.0),
    "hip_pitch": (-85.0, 114.0),
    "hip_roll": {"l": (-125.0, 58.0), "r": (-58.0, 125.0)},
    "elbow": {"l": (-115.0, 125.0), "r": (-125.0, 115.0)},
    "shoulder_roll": {"l": (-101.0, 180.0), "r": (-180.0, 101.0)},
    "shoulder_pitch": (-174.0, 63.0),
}
# The foot plate in mm from the axis of the ankle.
SOLE = {"out": 60.0, "in": 27.0, "back": 50.0, "front": 59.0}
HAND_SHORTER, FINGERTIP = 0.011, 0.005  # m: how much shorter than the CAD, and the radius of what touches the floor
FLOOR_ONLY = 2  # contact bit shared by the floor and the outlines, and by nothing else
OUTLINE_FRICTION = (0.7, 0.005, 0.0001)  # painted aluminium and plastic, less grip than the rubber soles


def range_deg(joint: str) -> tuple[float, float] | None:
    """Allowed angles of a model joint such as "l_hip_pitch"; None for the head and the grippers."""
    side, _, part = joint.partition("_")
    got = RANGE_DEG.get(part) if side in ("l", "r") else None
    return got[side] if isinstance(got, dict) else got


def _foot(spec, side: str, sign: int) -> None:
    """The plate as measured, with the servo that rolls it on top."""
    foot, servo = spec.body(f"{side}_ankle_roll"), spec.geom(f"{side}_ankle_roll_servo")
    moved = foot.add_geom()
    moved.name, moved.type, moved.size, moved.quat = f"{side}_foot_servo", servo.type, servo.size, servo.quat
    moved.pos = [a - b for a, b in zip(servo.pos, foot.pos)]
    moved.mass, moved.contype, moved.conaffinity, moved.group = servo.mass, 0, 0, servo.group
    spec.delete(servo)
    out, inner, back, front = (SOLE[k] / 1000 for k in ("out", "in", "back", "front"))
    for plate in (spec.geom(f"{side}_ankle_roll_sole"), spec.site(f"{side}_ankle_roll_site")):
        plate.pos = [sign * (out - inner) / 2, (back - front) / 2, plate.pos[2]]
        plate.size = [(out + inner) / 2, (back + front) / 2, plate.size[2]]


def _hand(spec, side: str) -> None:
    for n in (1, 2, 3):
        tip = spec.geom(f"{side}_gripper_pad{n}")
        tip.pos, tip.size = [tip.pos[0], tip.pos[1], tip.pos[2] + HAND_SHORTER], [FINGERTIP, 0, 0]
    hand = spec.geom(f"{side}_gripper_col")
    hand.fromto = [*hand.fromto[:2], hand.fromto[2] + HAND_SHORTER, *hand.fromto[3:]]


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
    battery = spec.geom("torso_battery")
    battery.pos = [0.0, *battery.pos[1:]]
    for side, sign in (("l", 1), ("r", -1)):
        if (servo := spec.geom(f"{side}_gripper_servo")) is not None:
            servo.mass = 1e-4
        _foot(spec, side, sign)
        _hand(spec, side)
    for geom in list(spec.geoms):
        if geom.type != mj.mjtGeom.mjGEOM_MESH or not geom.name.endswith("_vis") or "_ankle_" in geom.name:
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
