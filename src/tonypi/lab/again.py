"""Watch again: one of his last moves as his body really did it, and beside it how he had imagined it.

recorder.py keeps what he felt: his joints, which way was up, how far he had turned. Where he is nobody measures, so his
lower foot stays where it is for as long as he is on his feet: that finds his way again to within 1 or 2 cm. The other Tony
is his twin (twin.py): he begins as the real one stood, his servos are told the same, and his world is the one the real one
takes for his own by now.
"""

from __future__ import annotations

import math
import re
import time
from pathlib import Path

import numpy as np

from tonypi.core.feed import UNKNOWN

from . import gate
from .physics import Program
from .recorder import read
from .sim import SAMPLE_HZ, torso_up
from .twin import degrees, play

NAME = re.compile(r"(\d{8}T\d{6})-(.+?)(-fell)?\.npz")  # recorder.py
LONGER_S, BEFORE_FALL_S = 1.5, 4.0  # so much of what came after it, and before a fall out of nothing
OTHER_FOOT_M = 0.001  # it carries him as soon as it is lower by so much


def recordings(folder: Path, most: int = 12) -> list[dict]:
    """His last moves, the newest first: {"name", "t" (when, in seconds), "move", "fell"}. That he went back into his
    stance is not worth a look, unless he fell."""
    rows = [(path.name, NAME.fullmatch(path.name)) for path in sorted(folder.glob("*.npz"), reverse=True)]
    return [{"name": name, "t": time.mktime(time.strptime(m[1], "%Y%m%dT%H%M%S")), "move": m[2], "fell": bool(m[3])}
            for name, m in rows if m and (m[3] or m[2] != "stand")][:most]


def watch(lab, path: Path) -> dict:
    """{"real", "imagined"}: rows for LiveSim (World.trajectory), the second None when he had nothing to expect; and "text",
    what he said about his fall."""
    rows, about = read(path)
    told = about["told"]
    fell = [e for e in told if e["topic"] == "fell"]
    rows = rows[rows["mono"] <= max(e["mono"] for e in told) + LONGER_S]
    if told[0] in fell:
        rows = rows[rows["mono"] >= told[0]["mono"] - BEFORE_FALL_S]
    return {"imagined": _imagined(lab, rows, told), "real": _course(lab, rows),
            "text": fell[-1].get("text", "I fell over.") if fell else ""}


def _course(lab, rows: np.ndarray) -> list[list[float]]:
    p, q, t = lab.world.physics, degrees(lab, rows["joints"]), rows["mono"] - rows["mono"][0]
    asked = t[:, None] - rows["joint_age"]
    for j in range(q.shape[1]):  # his servos answer one after the other: where was each of them at the same moment?
        new = np.r_[True, np.diff(asked[:, j]) > 0.002] & ~np.isnan(q[:, j])
        q[:, j] = np.interp(t, asked[new, j], q[new, j]) if new.any() else 0.0
    some = np.r_[True, np.diff(np.floor(t * SAMPLE_HZ)) > 0]
    d, feet = p.mj.MjData(p.model), [p.model.site(f"{side}_ankle_roll_site").id for side in "lr"]
    out, went, before, carries = [], np.zeros(2), None, 0
    for now, row, joints in zip(t[some], rows[some], np.radians(q[some])):
        p.place(d, joints, torso_up(row["up"]))
        half, turned = math.radians(row["heading"] - rows["heading"][0]) / 2, np.zeros(4)
        p.mj.mju_mulQuat(turned, np.array([math.cos(half), 0, 0, math.sin(half)]), d.qpos[3:7].copy())
        d.qpos[3:7] = turned
        p.mj.mj_kinematics(p.model, d)
        at = d.site_xpos[feet].copy()
        if at[1 - carries, 2] < at[carries, 2] - OTHER_FOOT_M:
            carries = 1 - carries
        if before is not None and row["tilt"] < gate.FALL_DEG:
            went += (before - at)[carries, :2]
        before = at
        out.append([float(now), *(d.qpos[:2] + went), *d.qpos[2:7], *joints])
    return out


def _imagined(lab, rows: np.ndarray, told: list[dict]) -> list[list[float]] | None:
    """Until he fell: what came then he had not imagined. None when nobody had told him to move, or he was not standing."""
    p, begin = lab.world.physics, rows["mono"][0]
    fell = next((e["mono"] for e in told if e["topic"] == "fell"), math.inf)
    parts = [e for e in told if e["topic"] == "moving" and e["mono"] < fell]
    was = rows[rows["mono"] <= parts[0]["mono"]][-1:] if parts else rows[:0]
    if not len(was) or was["tilt"][0] > gate.UPRIGHT_DEG:
        return None
    held = degrees(lab, np.where(was["goals"] == UNKNOWN, was["joints"], was["goals"]))[0]
    if np.isnan(held).any():
        return None
    worlds = [lab.belief.typical()]
    models = [p.variant(w) for w in worlds]
    state, out = p.settle(np.radians(held), worlds, models, seconds=0.2), []
    for e, until in zip(parts, [*(e["mono"] for e in parts[1:]), math.inf]):
        trace, held = play(lab, e, state, held, worlds, models)
        state = trace.end
        out += [[t + e["mono"] - begin, *rest] for t, *rest in lab.world.trajectory(trace, 0) if t + e["mono"] < until]
    after = p.run(state, [Program(np.array([1]), np.radians(held)[None])], worlds, models, settle_s=LONGER_S)
    over = out[-1][0]
    return [[0.0, *out[0][1:]], *out, *([t + over, *rest] for t, *rest in lab.world.trajectory(after, 0))]
