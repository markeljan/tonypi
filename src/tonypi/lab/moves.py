"""The move format: what an LLM (or a person) writes, and how it becomes servo frames.

A move is JSON, angles in simulator degrees per named joint (see joints.MEANING for directions):

    {"name": "left_arm_up", "description": "raise the left arm straight up, then lower it",
     "keyframes": [{"ms": 900, "pose": {"left_shoulder_pitch": -170}, "ease": "smooth", "hold_ms": 600}],
     "return_to_start": true}

- `pose` names any of the 16 joints (Tony's name, simulator name or servo id). Unnamed joints keep their previous
  target, starting from the start pose. Every compiled frame drives all 16 joints, so the body holds exactly what the
  simulator held (tonyd turns torque off when idle; a half-commanded body would not match the simulation).
- `relative: true` adds the angles to the start pose instead of setting them.
- `ease`: "linear" (one servo frame; the servo interpolates) or "smooth" (cosine in/out, expanded into 60 ms steps).
- `hold_ms` keeps the pose after reaching it. `return_to_start` appends a smooth return over `return_ms`.
- `symmetric: true` copies every left/right joint to its mirror (both arms up); `mirror_of` names a saved move to
  reflect (left_arm_up -> right_arm_up), see `mirror_move`.
- `balance`: "left", "right" or "both", the legs that carry him: their ankles answer the balance sensor while the move
  runs (motion/balance.py). On a carpet he can hardly stand on one leg without it. For getting up too, where
  `balance_from` says with which keyframe (counted from 0) his feet begin to carry him.
- `limits`: what the simulation gate accepts: `max_tilt_deg` (default 20, up to 45), `allow_ground_contact`
  (kneeling, sitting, lying), `locomotion` (feet may travel; refused while tethered), `objective`: "recover" for a
  get-up, which starts on the floor, may roll and push off anywhere, and has to end standing; "lie_down" for the way
  to the floor, which starts standing and has to end lying, without a drop; "posture" for the way to his knees or his
  seat, where he has to end upright and still.
- `after`: the move that leads to where this get-up begins ("kneel"). Without it a get-up begins lying.

Compilation never clamps: an angle outside the calibrated range or a step faster than the servo is an error (half a
degree over is taken as rounding).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from tonypi.core.files import kept
from tonypi.motion import balance
from tonypi.motion.recovery import posture

from .calibration import Calibration
from .joints import JOINTS, mirror, resolve

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
MAX_SECONDS = 60
MAX_FRAMES = 400
SMOOTH_STEP_MS = 60
SPEC_SPEED_DPS = 300.0  # LX-824HV no-load ~0.2 s / 60 deg; a measured speed_dps overrides it
ROUNDING_DEG = 0.5
OBJECTIVES = ("stable", "recover", "lie_down", "posture")


class MoveError(ValueError):
    pass


def _pose(raw: dict, where: str) -> dict[int, float]:
    if not isinstance(raw, dict) or not raw:
        raise MoveError(f"{where}: pose must be a non-empty object of joint -> degrees")
    out = {}
    for key, deg in raw.items():
        try:
            sid = resolve(key).sid
        except ValueError as e:
            raise MoveError(f"{where}: {e}") from None
        if not isinstance(deg, (int, float)) or isinstance(deg, bool) or not math.isfinite(deg):
            raise MoveError(f"{where}: {key} needs a number of degrees")
        out[sid] = float(deg)
    return out


def validate(move: dict) -> dict:
    """Normalise a move dict (raises MoveError with a message an LLM can act on)."""
    if not isinstance(move, dict):
        raise MoveError("a move is a JSON object")
    name = move.get("name", "untitled")
    if not NAME_RE.match(str(name)):
        raise MoveError("name: lowercase letters, digits and _, starting with a letter (<= 48 chars)")
    kfs = move.get("keyframes")
    if not isinstance(kfs, list) or not 1 <= len(kfs) <= 100:
        raise MoveError("keyframes: a list of 1..100 {ms, pose, ease?, hold_ms?}")
    norm = []
    for i, k in enumerate(kfs):
        if not isinstance(k, dict):
            raise MoveError(f"keyframe {i}: must be an object")
        ms = k.get("ms")
        if not isinstance(ms, (int, float)) or not 20 <= ms <= 10000:
            raise MoveError(f"keyframe {i}: ms (time to reach the pose) must be 20..10000")
        hold = k.get("hold_ms", 0)
        if not isinstance(hold, (int, float)) or not 0 <= hold <= 10000:
            raise MoveError(f"keyframe {i}: hold_ms must be 0..10000")
        ease = k.get("ease", "smooth")
        if ease not in ("linear", "smooth"):
            raise MoveError(f"keyframe {i}: ease is linear or smooth")
        norm.append({"ms": int(ms), "pose": {JOINTS[s].name: v for s, v in _pose(k.get("pose"), f"keyframe {i}").items()},
                     "ease": ease, "hold_ms": int(hold)})
    limits = dict(move.get("limits") or {})
    tilt = limits.get("max_tilt_deg", 20)
    if not isinstance(tilt, (int, float)) or not 5 <= tilt <= 45:
        raise MoveError("limits.max_tilt_deg must be 5..45")
    objective = limits.get("objective", "stable")
    if objective not in OBJECTIVES:
        raise MoveError(f"limits.objective is one of {', '.join(OBJECTIVES)}")
    leg, begin = move.get("balance"), move.get("balance_from", 0)
    if leg not in (None, *balance.LEGS):
        raise MoveError("balance: left, right or both, the legs that carry him; their ankles answer the balance sensor")
    getting_up = leg is not None and objective == "recover"
    if type(begin) is not int or not 0 <= begin < len(kfs) or (begin > 0) != getting_up:
        raise MoveError("balance_from: the keyframe (1 or later) of a get-up with balance in which his feet carry him")
    if (after := move.get("after")) is not None and not (objective == "recover" and NAME_RE.match(str(after))):
        raise MoveError("after: the name of the move that leads to where this get-up (objective recover) begins")
    ret_ms = move.get("return_ms", 900)
    if not isinstance(ret_ms, (int, float)) or not 100 <= ret_ms <= 5000:
        raise MoveError("return_ms must be 100..5000")
    return {"name": name, "description": str(move.get("description", ""))[:500], "keyframes": norm,
            "relative": bool(move.get("relative", False)), "symmetric": bool(move.get("symmetric", False)),
            "return_to_start": bool(move.get("return_to_start", False)), "return_ms": int(ret_ms),
            "limits": {"max_tilt_deg": float(tilt), "allow_ground_contact": bool(limits.get("allow_ground_contact", False)),
                       "locomotion": bool(limits.get("locomotion", False)),
                       **({"objective": objective} if objective != "stable" else {})},
            **({"balance": leg} if leg else {}), **({"balance_from": begin} if begin else {}),
            **({"after": after} if after else {}),
            "tags": [str(t)[:30] for t in (move.get("tags") or [])][:10],
            "author": str(move.get("author", ""))[:80]}


def move_digest(move: dict) -> str:
    """Identifies what a move does (not its name or description): `verified.digest` in a move file says which exact
    move was checked."""
    m = validate(move)
    what = {k: m[k] for k in ("keyframes", "relative", "symmetric", "return_to_start", "return_ms", "limits")}
    if "balance" in m:
        what["balance"] = [m["balance"], m.get("balance_from", 0), Path(balance.__file__).read_text()]
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()[:20]


# ---- move files: data/moves/*.json, ~/.local/share/tonypi/moves/*.json -----------------------------------------------
# {"move": {...}}                                       keyframes, as above; "balance" steers them: motion/balance.py
# {"sequence": ["walk_start", "*walk_step", ...]}       other files of the same folder, "*" = repeated by count
# {"gait": "walk_forward"}                              steered while it runs: motion/gait.py MOVES[name](count)
# and beside it "verified": {"digest": ...}, "description".


def read_file(path: Path) -> dict:
    """What a move file says; nothing when it is missing or damaged."""
    row = kept(Path(path), {})
    if not row or any(k in row for k in ("move", "sequence", "gait")):
        return row
    return {"move": row, **{k: row[k] for k in ("verified", "description") if k in row}}


def file_digest(path: Path, read=read_file) -> str:
    """Of everything that decides what he does: the angles, the parts of a sequence, the code of a gait."""
    row = read(path)
    if "move" in row:
        if not (after := row["move"].get("after")):
            return move_digest(row["move"])
        what = [move_digest(row["move"]), file_digest(path.with_name(f"{after}.json"), read)]
    elif "gait" in row:
        from tonypi.motion import body_model, gait

        what = [row["gait"], *(Path(m.__file__).read_text() for m in (gait, balance, body_model))]
    else:
        what = [row["sequence"], [file_digest(path.with_name(n.lstrip("*") + ".json"), read) for n in row["sequence"]]]
    return hashlib.sha256(json.dumps(what).encode()).hexdigest()[:20]


def standing() -> dict[int, float]:
    """The pose every walk and every checked move begins in (motion/gait.py), by servo."""
    from tonypi.motion import gait

    return {resolve(joint).sid: deg for joint, deg in gait.stand().items()}


def balanced(frames: list[dict], start: dict[int, float], leg: str) -> balance.Balanced:
    """Frames ({"ms", "pose"} by servo, degrees) as something to steer while it runs."""
    named = lambda pose: {JOINTS[s].name: float(deg) for s, deg in pose.items()}  # noqa: E731
    return balance.Balanced([(0, named(start))] + [(f["ms"], named(f["pose"])) for f in frames], leg)


def steering(c: dict) -> tuple[int, balance.Balanced | None]:
    """A compiled move as tonyd plays it: so many of its frames as they are, and the rest as something to steer."""
    m, frames = c["move"], c["frames_deg"]
    if "balance" not in m:
        return len(frames), None
    ends = [i + 1 for i, f in enumerate(frames) if f["key"]]
    before = sum(1 + bool(k["hold_ms"]) for k in m["keyframes"][:m.get("balance_from", 0)])
    k = ends[before - 1] if before else 0
    return k, balanced(frames[k:], frames[k - 1]["pose"] if k else c["start_deg"], m["balance"])


def objective_of(move: dict) -> str:
    return (move.get("limits") or {}).get("objective", "stable")


def ends(move: dict) -> str:
    """How he is after a move: "standing", "lying", "kneeling" or "sitting"."""
    if objective_of(move) == "posture":
        joints = {JOINTS[s].name: deg for s, deg in full_pose(move, -1).items()}
        return posture({"up": (-1, 0, 0), "joints": joints})
    return "lying" if objective_of(move) == "lie_down" else "standing"


def from_anywhere(move: dict) -> bool:
    """It names every joint at once and does not go back to where it began, like `stand` and the get-ups: it begins
    where the joints are. Every other move begins standing."""
    named = len(move["keyframes"][0]["pose"]) * (2 if move.get("symmetric") else 1)
    return (objective_of(move) not in ("lie_down", "posture") and named >= len(JOINTS)
            and not move.get("return_to_start") and not move.get("relative"))


def full_pose(move: dict, k: int = 0) -> dict[int, float]:
    """Keyframe k of a move that names every joint there, by servo."""
    pose = _pose(move["keyframes"][k]["pose"], f"keyframe {k}")
    return {**mirror(pose), **pose} if move.get("symmetric") else pose


def mirror_move(move: dict, name: str) -> dict:
    m = validate(move)
    out = json.loads(json.dumps(m))
    out["name"] = name
    out["description"] = f"mirror of {m['name']}: {m['description']}"[:500]
    if "balance" in m:
        out["balance"] = {"left": "right", "right": "left"}.get(m["balance"], "both")
    for k in out["keyframes"]:
        k["pose"] = {JOINTS[s].name: v for s, v in mirror(_pose(k["pose"], "mirror")).items()}
    return out


def eased(a: dict[int, float], b: dict[int, float], ms: int, kind: str = "smooth") -> list[tuple[int, dict[int, float]]]:
    """The way from a to b as servo frames: (ms, targets)."""
    if kind == "linear" or ms < 2 * SMOOTH_STEP_MS:
        return [(ms, dict(b))]
    n = max(2, round(ms / SMOOTH_STEP_MS))
    steps, used = [], 0
    for i in range(1, n + 1):
        f = 0.5 - 0.5 * math.cos(math.pi * i / n)
        t = round(ms * i / n)
        steps.append((t - used, {s: a[s] + (b[s] - a[s]) * f for s in b}))
        used = t
    return steps


def compile_move(move: dict, cal: Calibration, start_deg: dict[int, float]) -> dict:
    """Expand a validated move into full 16-joint target frames (degrees and raw counts) from `start_deg`.

    Returns errors instead of clamping: an unrunnable move is reported, never silently changed."""
    m = validate(move)
    if set(start_deg) != set(JOINTS) or any(v is None for v in start_deg.values()):
        raise MoveError("the start pose needs all 16 joints (is every servo answering?)")
    start = {s: float(v) for s, v in start_deg.items()}
    current = dict(start)
    targets: list[tuple[int, dict[int, float], str]] = []
    for i, k in enumerate(m["keyframes"]):
        pose = _pose(k["pose"], f"keyframe {i}")
        if m["symmetric"]:
            pose = mirror({s: v for s, v in pose.items() if JOINTS[s].side == "left"}) | pose
        nxt = dict(current)
        for s, v in pose.items():
            nxt[s] = start[s] + v if m["relative"] else v
        targets.append((k["ms"], nxt, k["ease"]))
        if k["hold_ms"]:
            targets.append((k["hold_ms"], dict(nxt), "linear"))
        current = nxt
    if m["return_to_start"]:
        targets.append((m["return_ms"], dict(start), "smooth"))

    if m["limits"].get("objective") == "recover":  # he may have fallen while waving: the first step waits for every joint
        ms, pose, ease = targets[0]
        need = max(abs(v - start[s]) / (cal.joint(s).get("speed_dps") or SPEC_SPEED_DPS) for s, v in pose.items())
        targets[0] = (max(ms, round(need / 0.8 * (1.6 if ease == "smooth" else 1.0) * 1000)), pose, ease)

    errors, frames_deg = [], []
    ranges = {s: cal.limits_deg(s) for s in JOINTS}
    prev = dict(start)
    for i, (ms, pose, ease) in enumerate(targets):
        for s, v in list(pose.items()):
            if v != start[s]:  # where a joint already is, it may stay
                lo, hi = ranges[s]
                if not lo - ROUNDING_DEG <= v <= hi + ROUNDING_DEG:
                    errors.append(f"step {i}: {JOINTS[s].name} = {v:.1f} deg is outside its calibrated range "
                                  f"[{lo:.1f}, {hi:.1f}]")
                v = pose[s] = min(hi, max(lo, v))
            speed = cal.joint(s).get("speed_dps") or SPEC_SPEED_DPS
            need = abs(v - prev[s]) / (ms / 1000) * (1.6 if ease == "smooth" else 1.0)  # cosine peak = pi/2 x mean
            if need > 0.9 * speed and abs(v - prev[s]) > 2:
                errors.append(f"step {i}: {JOINTS[s].name} must move {abs(v - prev[s]):.0f} deg in {ms} ms "
                              f"({need:.0f} deg/s at its fastest), too close to the {speed:.0f} deg/s of the servo; give it more time")
        steps = eased(prev, pose, ms, ease)
        frames_deg.extend((t, p, j == len(steps) - 1) for j, (t, p) in enumerate(steps))
        prev = pose
    if len(frames_deg) > MAX_FRAMES:
        errors.append(f"{len(frames_deg)} servo frames; the limit is {MAX_FRAMES} (fewer or linear keyframes)")
    total = sum(ms for ms, _, _ in frames_deg)
    if total > MAX_SECONDS * 1000:
        errors.append(f"{total / 1000:.1f} s long; the limit is {MAX_SECONDS} s")
    raw = [{"ms": max(20, ms), "pos": {s: cal.to_pulse(s, d) for s, d in sorted(p.items())}} for ms, p, _ in frames_deg]
    for n, f in enumerate(raw):
        bad = {s: v for s, v in f["pos"].items() if not 0 <= v <= 1000}
        if bad:
            errors.append(f"frame {n}: servo counts outside 0..1000: {bad}")
            break
    start_raw = {s: cal.to_pulse(s, v) for s, v in start.items()}
    digest = hashlib.sha256(json.dumps({"frames": raw, "start": start_raw, "cal": cal.digest()},
                                       sort_keys=True).encode()).hexdigest()[:20]
    return {"move": m, "errors": errors, "frames_deg": [{"ms": ms, "pose": {s: round(d, 2) for s, d in p.items()},
                                                         "key": key} for ms, p, key in frames_deg],
            "raw_frames": raw, "start_deg": start, "start_raw": start_raw, "duration_ms": total,
            "calibration": cal.digest(), "digest": digest}
