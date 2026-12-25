#!/usr/bin/env python3
"""Tony's simulator as a web page that needs no robot: his MuJoCo body and all his moves, running in the browser.

    uv run python tools/browser_sim/build.py OUT            # writes the whole page into the folder OUT
    uv run python tools/browser_sim/build.py OUT --check    # and plays every move in Python and in the page's code (node)

Everything in it comes from the lab: the body (lab/physics.py `build`), the worlds (lab/worlds.py), the moves (data/moves),
what he dreamed up (data/dreams.json), the numbers of the gait and of his balance (motion/gait.py, motion/balance.py,
lab/feel.py). Run it again after any of these changed. tony.js is the page's copy of the servo rule, the gait, his balance
and the get-up reflex; `--check` says when it no longer does the same as Python. MuJoCo itself is its official build for
browsers, fetched from npm in the version Python has here.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import importlib.metadata
import io
import json
import math
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from tonypi.hal.proto import GYRO_STEP
from tonypi.lab import check, dream, feel, worlds
from tonypi.lab import moves as lab_moves
from tonypi.lab.calibration import Calibration
from tonypi.lab.joints import JOINTS
from tonypi.lab.physics import BOARD_MM, LIMP_FRICTION, LYING, SIDS, TWIST, Physics, Program, Variant, build
from tonypi.lab.sim import World, model_path
from tonypi.lab.worlds import TYPICAL
from tonypi.motion import balance, gait
from tonypi.motion.library import ORIGINAL_DIR, REPO_DATA_DIR
from tonypi.motion.recovery import OFF_HIS_SOLES_DEG, SIDE_LEAN, TRIES, UPRIGHT_DEG
from tonypi.motion.tunes import RATE, Tunes
from tonypi.tonyd import senses

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAGE = ("index.html", "page.css", "page.js", "tony.js")
VENDOR = ROOT / "src/tonypi/lab/web/vendor"
BALLS, BALL_R, BALL_KG = 3, 0.033, 0.11
CREASE = math.cos(math.radians(35))  # edges sharper than this stay sharp in the picture
DOWN = {"kneeling": "kneel", "sitting": "sit_down"}  # how he can be, and the move that takes him there
BEGINS = {"get_up_back": "on_back", "get_up_front": "face_down", "get_up_kneeling": "kneeling", "get_up_sitting": "sitting",
          "stand_up_back": "on_back", "stand_up_front": "face_down"}  # every other move begins standing


# ---- the body -------------------------------------------------------------------------------------------------------


def body_spec(path: Path):
    """The lab's body and a few balls to throw at him, which hang below the floor until then."""
    import mujoco as mj

    spec = build(path)
    spec.memory = 4 << 20  # bytes of working memory per simulated Tony: the page has nine of them
    for i in range(BALLS):
        ball = spec.worldbody.add_body(name=f"ball{i}", pos=[i, 0, -1], gravcomp=1)
        ball.add_freejoint(name=f"ball{i}")
        ball.add_geom(name=f"ball{i}", type=mj.mjtGeom.mjGEOM_SPHERE, size=[BALL_R, 0, 0], mass=BALL_KG, condim=4,
                      friction=[0.8, 0.002, 0.0005], solref=[0.012, 0.35])
    for key in list(spec.keys):  # made for a body without balls
        spec.delete(key)
    return spec


def settled(physics: Physics, model, how: str | None = None) -> np.ndarray:
    """His state after a second of rest in the typical world: standing, or as in BEGINS."""
    pose = lab_moves.standing()
    if how in DOWN:
        pose = lab_moves.full_pose(lab_moves.read_file(REPO_DATA_DIR / "moves" / f"{DOWN[how]}.json")["move"], -1)
    return physics.settle(np.radians([pose[s] for s in SIDS]), [TYPICAL], [model], up=LYING.get(how), seconds=1.0)


def starts(physics: Physics) -> dict:
    """Where he can begin."""
    model = physics.variant(TYPICAL)
    return {name: [round(float(v), 5) for v in settled(physics, model, name)[0][physics.q0:physics.v0]]
            for name in ("stand", *sorted(set(BEGINS.values())))}


def carpet(physics: Physics) -> dict:
    """How `Physics.variant` makes a floor soft: the impedance, and pad by pad the time constant when he sinks in by a
    millimetre and the floor only gives way. It grows with the root of the softness, and a floor that swings divides it.
    twist: how firmly it holds a foot that twists, for a millimetre too."""
    soft = physics.variant(Variant(soft=1.0, damping=1.0))
    return {"springy": float(soft.geom_solimp[physics.pads[0, 0], 0]), "give": soft.geom_solref[physics.pads, 0].tolist(),
            "twist": TWIST, "board": BOARD_MM}


def body_facts(physics: Physics, model) -> dict:
    """What the page's code must know to drive the compiled model."""
    import mujoco as mj

    ids = lambda kind, names: [mj.mj_name2id(model, kind, n) for n in names]  # noqa: E731
    joints = ids(mj.mjtObj.mjOBJ_JOINT, [JOINTS[s].sim for s in SIDS])
    sensors = {model.sensor(i).name: int(model.sensor_adr[i]) for i in range(model.nsensor)}
    head, cal = ids(mj.mjtObj.mjOBJ_ACTUATOR, ["head_pan", "head_tilt"]), Calibration()
    return {
        "counts": [[cal.to_deg(s, 0), cal.to_deg(s, 1) - cal.to_deg(s, 0)] for s in SIDS],
        "joints": [JOINTS[s].name for s in SIDS], "act": ids(mj.mjtObj.mjOBJ_ACTUATOR, [JOINTS[s].sim for s in SIDS]),
        "qadr": [int(model.jnt_qposadr[j]) for j in joints], "dadr": [int(model.jnt_dofadr[j]) for j in joints],
        "head": head, "torso": ids(mj.mjtObj.mjOBJ_BODY, ["torso"])[0], "floor": ids(mj.mjtObj.mjOBJ_GEOM, ["floor"])[0],
        "balls": [{"body": model.body(f"ball{i}").id, "geom": model.geom(f"ball{i}").id,
                   "q": int(model.jnt_qposadr[model.joint(f"ball{i}").id]), "v": int(model.jnt_dofadr[model.joint(f"ball{i}").id])}
                  for i in range(BALLS)],
        "ball_radius": BALL_R, "sensors": sensors, "nq": physics.model.nq, "sole_half": physics.sole_half[:2].tolist(),
        "pads": [ids(mj.mjtObj.mjOBJ_GEOM, [physics.model.geom(int(g)).name for g in foot]) for foot in physics.pads],
        "twists": ids(mj.mjtObj.mjOBJ_JOINT, [physics.model.joint(int(j)).name for j in physics.twists]), "carpet": carpet(physics),
        "limp_friction": LIMP_FRICTION, "starts": starts(physics),
    }


# ---- what he looks like ---------------------------------------------------------------------------------------------


def _solids(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Which of the separate solids each face belongs to: the CAD has every servo, bracket and screw in one mesh."""
    _, weld = np.unique(np.round(v * 1e5).astype(int), axis=0, return_inverse=True)
    weld, parent = weld.ravel(), None
    parent = np.arange(weld.max() + 1)

    def root(a):
        while parent[a] != a:
            parent[a] = a = parent[parent[a]]
        return a

    for a, b, c in weld[f]:
        parent[root(b)] = root(a)
        parent[root(c)] = root(a)
    return np.array([root(weld[a]) for a in f[:, 0]])


def _material(body: str, faces: int, volume_cm3: float, rank: int) -> str | None:
    """Servos are dark, their horns bright, brackets are in his colour. None: a screw nobody sees."""
    if body == "head_tilt":
        return "lens" if faces == 152 else "servo" if faces == 28 else "shell"
    if body == "torso":
        return "shell" if rank == 0 else "plate" if volume_cm3 > 20 else "servo" if volume_cm3 > 0.25 else None
    if faces in (308, 296, 188, 200, 136):
        return "servo"
    if faces in (680, 352):
        return "horn"
    return None if volume_cm3 < 0.25 else "horn" if volume_cm3 < 1 else "shell" if volume_cm3 > 50 else "plate"


def _shaded(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Corners with normals: smooth over round parts, split at sharp edges. (positions, normals, faces)"""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    flat = np.cross(b - a, c - a)
    area = np.linalg.norm(flat, axis=1, keepdims=True)
    unit = flat / np.maximum(area, 1e-12)
    _, weld = np.unique(np.round(v * 1e5).astype(int), axis=0, return_inverse=True)
    corner = weld.ravel()[f]
    around: dict[int, list[int]] = {}
    for i, tri in enumerate(corner):
        for w in tri:
            around.setdefault(int(w), []).append(i)
    rows, out, seen = [], np.zeros_like(f), {}
    for i, tri in enumerate(f):
        for k, at in enumerate(tri):
            near = [j for j in around[int(corner[i, k])] if unit[j] @ unit[i] > CREASE]
            n = flat[near].sum(0)
            n = n / max(np.linalg.norm(n), 1e-12)
            key = (int(corner[i, k]), *np.round(n * 60).astype(int))
            if key not in seen:
                seen[key] = len(rows)
                rows.append((*v[at], *n))
            out[i, k] = seen[key]
    table = np.array(rows)
    return table[:, :3], table[:, 3:], out


def looks(world: World, model) -> dict:
    """The meshes as the browser draws them: per body and material, corners in the body's own frame."""
    mj, m, parts = world.mj, world.looks, {}
    for g in world.visual:
        mid, body = int(m.geom_dataid[g]), mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
        v = m.mesh_vert[m.mesh_vertadr[mid]:][:m.mesh_vertnum[mid]].astype(float)
        f = m.mesh_face[m.mesh_faceadr[mid]:][:m.mesh_facenum[mid]]
        turn = np.zeros(9)
        mj.mju_quat2Mat(turn, m.geom_quat[g])
        v, solid = v @ turn.reshape(3, 3).T + m.geom_pos[g], _solids(v, f)
        rows = []
        for i in np.unique(solid):
            fs = f[solid == i]
            p = v[fs] - v[fs[0, 0]]
            rows.append((abs(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum()) / 6 * 1e6, fs))
        for rank, (volume, fs) in enumerate(sorted(rows, key=lambda r: -r[0])):
            kind = _material(body, len(fs), volume, rank)
            if kind:
                parts.setdefault((body, kind), []).append((v, fs))
    out = []
    for (body, kind), solids in parts.items():
        shaded, base = [_shaded(*s) for s in solids], 0
        faces = []
        for p, _, f in shaded:
            faces.append(f + base)
            base += len(p)
        text = lambda a: base64.b64encode(a.tobytes()).decode()  # noqa: E731
        out.append({"body": int(model.body(body).id), "material": kind,
                    "corners": text((np.concatenate([p for p, _, _ in shaded]) * 1e5).round().astype("<i2")),  # 0.01 mm
                    "normals": text((np.concatenate([n for _, n, _ in shaded]) * 127).round().astype("<i1")),
                    "faces": text(np.concatenate(faces).astype("<u2"))})
    return out


# ---- what he can do -------------------------------------------------------------------------------------------------


def targets(move: dict) -> list:
    """[ms, eased?, 16 angles] one after the other, as moves.compile_move plans them from the stand."""
    m, start = lab_moves.validate(move), lab_moves.standing()
    now, out = dict(start), []
    row = lambda ms, pose, ease: [ms, int(ease == "smooth"), [round(pose[s], 2) for s in SIDS]]  # noqa: E731
    for i, k in enumerate(m["keyframes"]):
        pose = lab_moves._pose(k["pose"], f"keyframe {i}")
        if m["symmetric"]:
            pose = lab_moves.mirror({s: v for s, v in pose.items() if JOINTS[s].side == "left"}) | pose
        now = now | {s: start[s] + v if m["relative"] else v for s, v in pose.items()}
        out.append(row(k["ms"], now, k["ease"]))
        if k["hold_ms"]:
            out.append(row(k["hold_ms"], now, "linear"))
    if m["return_to_start"]:
        out.append(row(m["return_ms"], start, "smooth"))
    return out


def for_the_page(path: Path) -> dict:
    """A move file as keyframes, as a gait, or as a sequence of others."""
    row = lab_moves.read_file(path)
    seen = row.get("verified") or {}
    out = {"name": path.stem, "says": row.get("description") or row.get("move", {}).get("description", ""),
           "held": [seen.get("passed"), seen.get("worlds")]}
    if "move" in row:
        move = row["move"]
        out |= {"tags": move.get("tags") or [], "keys": targets(move)}
        if move.get("balance"):
            out["balance"] = move["balance"]
        if move.get("balance_from"):  # so many of its keys come before his feet carry him
            out["from"] = sum(1 + bool(k.get("hold_ms")) for k in move["keyframes"][:move["balance_from"]])
        if lab_moves.from_anywhere(move):
            out["anywhere"] = 1
        if path.stem in BEGINS:
            out |= {"to": "up", "begins": BEGINS[path.stem]}
        elif (end := lab_moves.ends(move)) != "standing":
            out["to"] = end
    elif "gait" in row:
        out |= {"tags": ["walk"], "gait": row["gait"]}
    else:
        out |= {"tags": [], "parts": row["sequence"]}
    return out


def everyday() -> list[dict]:
    return [for_the_page(path) for path in sorted((REPO_DATA_DIR / "moves").glob("*.json"))]


def dreamed(folder: Path) -> list[dict]:
    """Of what he dreamed up (data/dreams.json) the farthest he gets with each thing he dreams about: the lowest crouch, the
    highest foot, the liveliest dance. Leaves them in the folder as move files."""
    rows, best = [], {}
    for r in json.loads(dream.GIVEN.read_text())["dreams"]:  # they stand there in this order, his dances as he made them up
        if not dream.EFFECTS[r["effect"]].composed or r["quality"] > best.get(r["effect"], {"quality": 0})["quality"]:
            best[r["effect"]] = r
    for r in best.values():
        path, n = folder / f"{r['move']['name']}.json", dream.FINAL_WORLDS
        path.write_text(json.dumps({"move": r["move"], "verified": {"passed": round(r["share"] * n), "worlds": n}}))
        rows.append(for_the_page(path))
    return rows


def tunes(names: list[str], dreams: Path) -> dict:
    """The sound of those he dances to, half as many samples of 8 bits each, the quiet ones finer: a megabyte for 40 s."""
    ready, sound = Tunes(dreams), {}
    ready.write()
    for name in names:
        if (pcm := ready.get(name)) is not None:
            v = pcm[:len(pcm) // 2 * 2].reshape(-1, 2).mean(1) / 32768
            sound[name] = base64.b64encode((np.sign(v) * np.sqrt(np.abs(v)) * 127 + 128).round().astype(np.uint8).tobytes()).decode()
    return {"rate": RATE // 2, "sound": sound}


def originals() -> list[dict]:
    """Hiwonder's 116 recordings, in degrees, with how many of 24 worlds they end on his feet in."""
    cal, tried = Calibration(), json.loads((REPO_DATA_DIR / "original_moves.json").read_text())
    return [{"name": name, "held": [int(n) for n in row["stays_up"].split("/")], "seconds": row["seconds"],
             **({"to": "up", "begins": BEGINS[name]} if name in BEGINS else {"to": "lying"} if name == "lie_down" else {}),
             "keys": [[f["ms"], 0, [round(cal.to_deg(s, f["pos"][str(s)]), 2) for s in SIDS]]
                      for f in json.loads((ORIGINAL_DIR / f"{name}.json").read_text())["frames"]]}
            for name, row in tried.items()]


def walking() -> dict:
    """The numbers of motion/gait.py, for the page's copy of `Walk`."""
    keep = ("HIP_OUT", "HIP_LINK", "THIGH", "SHANK", "FOOT_LINK", "SOLE_OUT", "SOLE_BACK", "SOLE_DOWN", "HEADING_GAIN",
            "STRAIGHT_GAIN", "STRAIGHT_DPS", "HEADING_OK", "LEVEL_MAX", "SIDE_MAX", "SIDE_S", "ANKLE_MAX", "STILL_DPS", "STILL_S", "SETTLE_S", "TURN_TRIES",
            "TURN_AGAIN", "STUCK_DEG", "STUCK_S", "FRAME_S")
    return {k: getattr(gait, k) for k in keep} | {k: dataclasses.asdict(getattr(gait, k)) for k in ("WALK", "SPIN", "STAND")} | {
        "STAND_ARMS": gait.STAND_ARMS}


def gaits() -> dict:
    """What one count of every everyday walk asks for: mm/s, and degrees or seconds."""
    return {name: {"forward": walk.want[0], "side": walk.want[1], "heading": walk.heading, "seconds": walk.seconds}
            for name, make in gait.MOVES.items() for walk in [make(1)]}


def balancing() -> tuple[dict, dict]:
    """The numbers of his balance sensor and of the ankle that answers it, for the page's copies of both."""
    take = lambda module, names: {k: getattr(module, k) for k in names.split()}  # noqa: E731
    return (take(feel, "IMU_S LATE_S CROOKED_DEG ZERO_DPS") | {"GYRO_STEP": GYRO_STEP} | take(
        senses, "GYRO_BIAS0 TILT_K TILT_K_JOLT TILT_K_REST COARSE_K ZERO_K OFF_MAX ZERO_MAX REST_S SURE_S CALM_G CALM_DPS"),
        take(balance, "PER_DEG PER_DPS PER_DEG_S BOTH MOST FASTEST NEAR FAR EASE_S"))


# ---- does the page do the same as the lab? --------------------------------------------------------------------------


def in_python(physics: Physics, name: str, path: Path) -> dict:
    """The same move from the same start in the same world, as the lab plays it. path: its file, if it is no original."""
    model = physics.variant(TYPICAL)
    begin = settled(physics, model, BEGINS.get(name.removeprefix("original/")))
    row = lab_moves.read_file(path)
    played, steered, trace = [], None, None
    if "gait" in row:
        steered = gait.MOVES[row["gait"]](2)
    elif path.exists():
        now = dict(zip(SIDS, np.degrees(begin[0, physics.q0 + physics.qadr])))
        files = [path.with_name(n.lstrip("*") + ".json") for n in row.get("sequence", [path.name.removesuffix(".json")])]
        for m in [lab_moves.read_file(f)["move"] for f in files]:
            here = lab_moves.from_anywhere(m) and ("balance" not in m or "balance_from" in m)
            c = lab_moves.compile_move(m, Calibration(), now if here else lab_moves.standing())
            plain, steered = lab_moves.steering(c)
            played += c["frames_deg"][:plain]
    else:
        played = [{"ms": f["ms"], "pose": {s: Calibration().to_deg(s, f["pos"][str(s)]) for s in SIDS}}
                  for f in json.loads((ORIGINAL_DIR / f"{name.removeprefix('original/')}.json").read_text())["frames"]]
    if played:
        trace = physics.run(begin, [Program.of(played, physics.dt)], [TYPICAL], [model], settle_s=0.0 if steered else 1.0)
    if steered:
        trace = physics.steer(begin if trace is None else trace.end, [check.controller(steered, Calibration())], [TYPICAL],
                              [model], gait.FRAME_S, before=trace)
    m = {k: float(v[0]) for k, v in trace.measures().items()}
    x, y = trace.qpos[0, -1, :2] - begin[0, physics.q0:][:2]
    return {"tilt": m["max_tilt_deg"], "end": m["end_tilt_deg"], "forward": -float(y), "left": float(x), "turn": m["yaw_deg"],
            "seconds": len(trace.qpos[0]) * physics.dt, "steps": "gait" in row}


def compare(out: Path, dreams: Path) -> int:
    """Prints where the page and the lab differ. Rolling over the floor is chaotic: there only the end counts. Walking is a
    little: from joints a ten-thousandth of a degree elsewhere the lab's own turn_left ends anywhere from 26 to 33 degrees."""
    got = json.loads(subprocess.run(["node", str(HERE / "check.mjs"), str(out)], stdout=subprocess.PIPE, check=True).stdout)
    physics, wrong = Physics(model_path()), 0
    for name, js in got.items():
        path = REPO_DATA_DIR / "moves" / f"{name}.json"
        py = in_python(physics, name, dream if (dream := dreams / path.name).exists() else path)
        rough = max(py["tilt"], js["tilt"]) > 45
        far = math.hypot(py["forward"] - js["forward"], py["left"] - js["left"])
        off = {k: abs(math.remainder(py[k] - js[k], 360)) for k in ("tilt", "end", "turn")}  # rolling he may turn right round
        most = (180, 25, 180, 0.25) if rough else (2.0, 1.5, 7, 0.03) if py["steps"] else (2.0, 1.5, 4, 0.015)
        bad = [k for k, limit in zip(off, most) if off[k] > limit] + (["place"] if far > most[-1] else [])
        wrong += bool(bad)
        if bad:
            show = lambda r: " ".join(f"{k} {r[k]:.3f}" for k in ("tilt", "end", "forward", "left", "turn", "seconds"))  # noqa: E731
            print(f"{name}: {', '.join(bad)}\n   lab  {show(py)}\n   page {show(js)}")
    print(f"{len(got) - wrong} of {len(got)} moves go the same way in the page as in the lab")
    return wrong


# ---- the folder -----------------------------------------------------------------------------------------------------


def mujoco_for_browsers(version: str, out: Path) -> None:
    """mujoco.js and mujoco.wasm from npm, checked against the hash npm gives for this version."""
    said = json.load(urllib.request.urlopen(f"https://registry.npmjs.org/@mujoco/mujoco/{version}", timeout=60))
    kind, digest = said["dist"]["integrity"].split("-", 1)
    data = urllib.request.urlopen(said["dist"]["tarball"], timeout=300).read()
    if base64.b64encode(hashlib.new(kind, data).digest()).decode() != digest:
        raise SystemExit("the package from npm is damaged")
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for name in ("mujoco.js", "mujoco.wasm"):
            (out / name).write_bytes(tar.extractfile(f"package/{name}").read())


def licences(model: Path) -> str:
    """Of everything in the folder that somebody else made."""
    mujoco = {f.name: Path(f.locate()) for f in importlib.metadata.files("mujoco") if "licenses" in f.parts}
    return "\n\n".join(f"{'=' * 100}\n{what}\n{'=' * 100}\n\n{path.read_text().strip()}" for what, path in {
        "Tony's body: github.com/PAB47/TonyPi": next(p / "LICENSE" for p in model.parents if (p / "LICENSE").exists()),
        "The 116 original moves: github.com/Hiwonder/TonyPi, ActionGroups": ORIGINAL_DIR / "LICENSE",
        "three.js, the drawing: threejs.org": VENDOR / "THREE-LICENSE",
        "MuJoCo, the physics: github.com/google-deepmind/mujoco": mujoco["LICENSE"],
        "What is built into MuJoCo": mujoco["LICENSES_THIRD_PARTY.md"]}.items()) + "\n"


def write(out: Path, dreams: Path) -> None:
    """dreams: a folder that gets those of his dreams which are on the page, as move files."""
    import mujoco as mj

    out.mkdir(parents=True, exist_ok=True)
    path = model_path()
    world, model = World(path), body_spec(path).compile()
    for i in range(BALLS):  # they touch nothing until they are thrown
        g, b = model.geom(f"ball{i}").id, model.body(f"ball{i}").id
        model.geom_contype[g] = model.geom_conaffinity[g] = model.body_contype[b] = model.body_conaffinity[b] = 0
    binary = np.zeros(mj.mj_sizeModel(model), np.uint8)
    mj.mj_saveModel(model, None, binary)
    felt, ankle = balancing()
    usual = dataclasses.asdict(TYPICAL) | {"crooked": [0, 0], "zero": [0, 0, 0]}
    commit = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%h %cs"], capture_output=True, text=True).stdout.strip()
    facts = {
        "made_from": commit, "mujoco": mj.__version__, "body": body_facts(world.physics, model), "walk": walking(),
        "gaits": gaits(), "feel": felt, "balance": ankle,
        "worlds": {"typical": usual, "fields": worlds.FIELDS, "low": worlds.LOW.tolist(),
                   "high": worlds.HIGH.tolist(), "joint_error_deg": worlds.JOINT_ERROR_DEG, "slope_deg": worlds.SLOPE_DEG},
        "recovery": {"side_lean": SIDE_LEAN, "tries": TRIES, "upright_deg": UPRIGHT_DEG,
                     "off_his_soles_deg": OFF_HIS_SOLES_DEG},
        "stand": [round(lab_moves.standing()[s], 3) for s in SIDS],
        "dreamed": json.loads(dream.GIVEN.read_text())["tried"],  # variations he tried for them
    }
    dump = lambda name, data: (out / name).write_text(data)  # noqa: E731
    lines = lambda rows: "[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n]\n"  # noqa: E731
    dump("facts.json", json.dumps(facts, indent=1))
    dump("body.json", json.dumps({"mjb": base64.b64encode(binary.tobytes()).decode()}))  # as text: not every host serves an .mjb
    dump("moves.json", lines(rows := everyday() + dreamed(dreams)))
    dump("tunes.json", json.dumps(tunes([r["name"] for r in rows], dreams)))
    dump("originals.json", lines(originals()))
    dump("looks.json", lines(looks(world, model)))
    if not (out / "mujoco.wasm").exists():
        mujoco_for_browsers(mj.__version__, out)
    shutil.copy(VENDOR / "three.module.min.js", out)
    controls = (VENDOR / "OrbitControls.js").read_text()
    dump("OrbitControls.js", controls.replace("from 'three'", "from './three.module.min.js'"))
    for name in PAGE:
        shutil.copy(HERE / name, out / name)
    waits = sum((out / n).stat().st_size for n in ("mujoco.wasm", "body.json", "facts.json", "moves.json", "looks.json"))
    dump("LICENSES.txt", licences(path))
    dump("index.html", (HERE / "index.html").read_text().replace('id="loading" max="1"', f'id="loading" max="{waits}"'))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as dreams:
        write(args.out.resolve(), Path(dreams))
        size = sum(f.stat().st_size for f in args.out.iterdir())
        print(f"{args.out}: {len(list(args.out.iterdir()))} files, {size / 1e6:.1f} MB")
        if args.check:
            sys.exit(compare(args.out.resolve(), Path(dreams)) > 0)


if __name__ == "__main__":
    main()
