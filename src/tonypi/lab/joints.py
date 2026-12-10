"""Tony's 16 body joints in one table.

Angles in the lab are **degrees in the simulator's joint frame** (MuJoCo model joints, 0 = the model's straight
standing "home" pose). Servo counts are converted through a per-joint calibration (`calibration.py`).

Mirror rule (derived from the model's joint axes, robot facing -y with x lateral): pitch joints and knees rotate about
the lateral axis, which a left/right reflection keeps, so the mirrored angle is the same; roll joints and elbows rotate
about the forward axis, which the reflection flips, so the mirrored angle is negated.
"""

from __future__ import annotations

from dataclasses import dataclass

PART_NAMES = ("ankle_roll", "ankle_pitch", "knee", "hip_pitch", "hip_roll", "elbow", "shoulder_roll", "shoulder_pitch")


@dataclass(frozen=True)
class Joint:
    sid: int  # bus servo id 1..16
    name: str  # Tony's name, e.g. left_shoulder_pitch
    sim: str  # MuJoCo joint/actuator name, e.g. l_shoulder_pitch
    side: str  # left | right
    part: str  # shoulder_pitch, ...
    group: str  # arm | leg
    mirror_sid: int
    mirror_sign: int  # angle on the mirrored joint = mirror_sign * angle


def _build() -> dict[int, Joint]:
    out = {}
    for base, side, prefix in ((0, "left", "l"), (8, "right", "r")):
        for i, part in enumerate(PART_NAMES):
            sid = base + i + 1
            mirror = sid + 8 if side == "left" else sid - 8
            sign = 1 if part.endswith("pitch") or part == "knee" else -1
            out[sid] = Joint(sid, f"{side}_{part}", f"{prefix}_{part}", side, part,
                             "arm" if part in ("elbow", "shoulder_roll", "shoulder_pitch") else "leg", mirror, sign)
    return out


JOINTS: dict[int, Joint] = _build()
BY_NAME: dict[str, Joint] = {j.name: j for j in JOINTS.values()} | {j.sim: j for j in JOINTS.values()}
ARMS = [j.sid for j in JOINTS.values() if j.group == "arm"]
LEGS = [j.sid for j in JOINTS.values() if j.group == "leg"]

# What a positive angle means, measured in the model at the home pose (robot faces -y, z up, +x = robot's left).
# Written for the LLM: it must know which way is up before inventing a pose. All verified by forward kinematics.
MEANING = {
    "shoulder_pitch": "negative swings the arm forward and up (-90 = arm straight forward, about -160..-170 = up, model limit -174); "
                      "positive swings it backward",
    "shoulder_roll": "lifts the arm out sideways: left positive, right negative (mirror rule negates roll)",
    "elbow": "arm hanging: swings the forearm outward, left positive / right negative; the other sign swings it "
             "in toward the body (collision risk)",
    "hip_pitch": "negative swings the thigh forward (knee up); positive swings the leg back",
    "hip_roll": "swings the leg out sideways: left negative, right positive",
    "knee": "positive bends the knee (foot goes back); keep 0..120",
    "ankle_pitch": "positive points the toe down. Feet stay flat while hip_pitch + knee + ankle_pitch = 0 on each "
                   "leg (e.g. crouch: hip -a, knee +2a, ankle -a)",
    "ankle_roll": "rolls the foot sideways; ankle_roll = -hip_roll keeps the sole flat",
}


def resolve(key) -> Joint:
    """Accept a servo id (int or "8"), Tony's name or the simulator name."""
    if isinstance(key, int) or (isinstance(key, str) and key.isdigit()):
        sid = int(key)
        if sid not in JOINTS:
            raise ValueError(f"no body servo {sid}; ids are 1..16")
        return JOINTS[sid]
    joint = BY_NAME.get(str(key))
    if joint is None:
        raise ValueError(f"unknown joint {key!r}; use one of {sorted(j.name for j in JOINTS.values())}")
    return joint


def table() -> list[dict]:
    return [{"id": j.sid, "name": j.name, "sim": j.sim, "side": j.side, "group": j.group,
             "mirror": JOINTS[j.mirror_sid].name, "mirror_sign": j.mirror_sign, "meaning": MEANING[j.part]}
            for j in JOINTS.values()]


def mirror(pose: dict[int, float]) -> dict[int, float]:
    """Swap left and right: the same motion on the other side of the body."""
    return {JOINTS[sid].mirror_sid: JOINTS[sid].mirror_sign * deg for sid, deg in pose.items()}
