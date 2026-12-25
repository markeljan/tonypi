"""Tony's world in MuJoCo: `World` answers what a move would do, `LiveSim` is the picture the dashboard shows.

The body is the pinned PAB47/TonyPi model (`tonypi-sim install`, or TONYPI_LAB_MODEL=/path/scene.xml) with the
corrections of motion/body_model.py. Joint angles are the model's own, degrees at the edges; calibration.py turns servo
counts into them. All the physics runs in physics.py.
"""

from __future__ import annotations

import base64
import dataclasses
import io
import math
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from tonypi.motion import gait
from tonypi.motion.body_model import load_spec

from .joints import JOINTS
from .model import repository
from .moves import steering
from .physics import SIDS, Physics, Program, Trace, Variant
from .worlds import TYPICAL

SAMPLE_HZ = 30
FREE_S = 12.0  # so long after a person used the picture, dreams may have it
BESIDE_M = 0.25  # the real one stands so far to the left of the simulated one
FRAME_S = 0.025  # dashboards ask 30 times a second
OVERLAP_GROWTH_M = 0.004  # a start-pose overlap may press this much deeper before it counts as a collision
BODIES = ("torso", "head_tilt", "l_gripper", "r_gripper", "l_ankle_roll", "r_ankle_roll")
DIGITS = {"deg": 2, "dps": 1, "mm": 1, "s": 3, "m": 4}


def model_path() -> Path:
    return Path(os.environ.get("TONYPI_LAB_MODEL") or repository() / "model" / "scene.xml")


def ensure_gl() -> None:
    """Pick a headless GL backend for optional pictures, only if its library exists: a MUJOCO_GL naming a missing
    library breaks `import mujoco` itself. Physics never needs GL."""
    if "MUJOCO_GL" in os.environ:
        return
    import sys
    from ctypes.util import find_library

    if sys.platform == "darwin":
        os.environ["MUJOCO_GL"] = "cgl"
    elif find_library("OSMesa"):
        os.environ["MUJOCO_GL"] = "osmesa"
    elif find_library("EGL"):
        os.environ["MUJOCO_GL"] = "egl"


def radians(pose_deg: dict[int, float]) -> np.ndarray:
    return np.radians([pose_deg.get(s) or 0.0 for s in SIDS])


def controller(walk, cal=None) -> Callable[[object, float], np.ndarray | None]:
    """A walk of motion/gait.py or a balanced move, for Physics.steer. With a calibration in whole servo counts."""
    begun = False

    def step(senses, dt: float) -> np.ndarray | None:
        nonlocal begun
        if not begun:
            walk.start(senses)
            begun = True
        if walk.done:
            return None
        pose = walk.step(senses, dt)
        deg = {s: pose[JOINTS[s].name] for s in SIDS}
        return radians(deg if cal is None else {s: cal.to_deg(s, cal.to_pulse(s, d)) for s, d in deg.items()})

    return step


def torso_up(board_up) -> tuple[float, float, float]:
    """The world's up direction, from board axes (the IMU, BodyState.up) to the torso frame of the model."""
    x, y, z = board_up
    return -y, z, -x


class World:
    """One simulated Tony. Threads may share it: simulations take turns, each on all of its cores."""

    def __init__(self, path: Path | None = None, threads: int | None = None) -> None:
        self.path = Path(path or model_path())
        if not self.path.is_file():
            raise FileNotFoundError(f"no MuJoCo model at {self.path}; run `uv run --extra lab tonypi-sim install` "
                                    "or set TONYPI_LAB_MODEL")
        self.physics = p = Physics(self.path, threads)
        self.mj, self.model = p.mj, p.model
        mj, m = self.mj, load_spec(self.path).compile()
        self.looks, self._seen = m, mj.MjData(m)  # the same body with everything that is only for the eye
        self.visual = [g for g in range(m.ngeom) if m.geom_group[g] == 2 and m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH]
        # The head's PWM servos have no sensor: it is drawn where tonyd last told it to go.
        joints = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n) for n in ("head_pan", "head_tilt")]
        self.head_qadr = [int(m.jnt_qposadr[j]) for j in joints] if min(joints) >= 0 else []
        self.head_range = [tuple(m.jnt_range[j]) for j in joints] if self.head_qadr else []
        self._models: dict[frozenset, object] = {frozenset(): self.model}

    # ---- what would happen ------------------------------------------------------------------------------------------

    def run(self, compiled: list[dict], worlds: list[Variant] | None = None, ups: list | None = None,
            settle_s: float = 1.0, seed: int | None = None) -> Trace:
        """Play compiled moves (moves.compile_move) side by side, each from its own start pose in its own world, or all of
        them in the one that is most like his. ups: the world's up direction in the torso frame where Tony is not standing.
        seed: see `play`.

        Body parts that overlap in the start pose already (usually a measured pose under a rough calibration: the
        model's shapes are fatter than the real parts) do not push on each other in that run. Otherwise the simulation
        shoves the legs apart and the hip servos fight a collision the real robot does not have. `Trace.overlaps` has
        the pairs and how deep they start."""
        p, n = self.physics, len(compiled)
        worlds = worlds or [TYPICAL] * n
        ups = ups or [None] * n
        starts = np.array([radians(c["start_deg"]) for c in compiled])
        probe, overlaps = self.mj.MjData(self.model), []
        for q, up, w in zip(starts, ups, worlds):
            p.place(probe, q + np.radians(w.offsets), up)
            overlaps.append(self._overlaps(probe))
        made: dict = {}  # copying a model takes longer than a second of its life: runs in the same world share it
        models = []
        for w, o in zip(worlds, overlaps):
            key = (dataclasses.replace(w, offsets=()), frozenset(o))
            if key not in made:
                made[key] = p.variant(w, self._without(key[1]))
            models.append(made[key])
        up = None if all(u is None for u in ups) else [(0, 0, 1) if u is None else u for u in ups]
        begin = p.settle(starts, worlds, models, up)
        trace = self.play(begin, compiled, worlds, models, settle_s, seed)
        trace.overlaps, trace.models = overlaps, models
        trace.pressed = [self._pressed(trace, i) for i in range(n)]
        return trace

    def play(self, starts: np.ndarray, compiled: list[dict], worlds: list[Variant], models: list, settle_s: float = 1.0,
             seed: int | None = None) -> Trace:
        """Compiled moves from these states, as tonyd plays them: the part with `balance` is steered by what the balance
        sensor says in that world. With a seed every sensor is a little off, each in its own way. That part has to begin
        at the same time in all of them, so moves with and without it go apart."""
        p, parts = self.physics, [steering(c) for c in compiled]
        plain = [Program.of(c["frames_deg"][:k], p.dt) for c, (k, _) in zip(compiled, parts)]
        if not any(rest for _, rest in parts):
            return p.run(starts, plain, worlds, models, settle_s)
        if len({(rest is None, *q.ends[-1:]) for q, (_, rest) in zip(plain, parts)}) > 1:
            raise ValueError("moves that do not balance from the same moment on have to be simulated apart")
        steps = [controller(rest) for _, rest in parts]
        if not parts[0][0]:
            return p.steer(starts, steps, worlds, models, gait.FRAME_S, settle_s=settle_s, seed=seed)
        before = p.run(starts, plain, worlds, models, settle_s=0)
        return before.then(p.steer(before.end, steps, worlds, models, gait.FRAME_S, settle_s=settle_s, seed=seed, before=before))

    def judged(self, trace: Trace) -> list[dict]:
        """The gate's numbers of each run as plain dicts."""
        got = trace.measures()
        rows = [{k: _tidy(k, v[i]) for k, v in got.items()} for i in range(len(trace.programs))]
        for i, row in enumerate(rows):
            row["start_overlaps"] = sorted(trace.overlaps[i])
            row["self_collisions"] |= bool(trace.pressed[i])
        return rows

    def evaluate(self, compiled: dict, up=None, settle_s: float = 1.0, render: bool = False,
                 sample_hz: int = SAMPLE_HZ, world: Variant = TYPICAL) -> dict:
        """One move in one world, with everything a person or a model wants to know about it."""
        trace = self.run([compiled], [world], [up], settle_s)
        out = self.judged(trace)[0]
        ground, touching = self._names(trace, 0)
        out["ground_contacts"], out["self_collisions"] = sorted(ground), sorted(touching | trace.pressed[0])
        force = np.abs(trace["force"][0]) / self.physics.torque_limit
        full = force.max(0) >= 0.98
        out["saturated_joint"] = JOINTS[SIDS[int(np.argmax((force >= 0.98).sum(0)))]].name if full.any() else None
        q, dt = trace.qpos[0], self.physics.dt
        out["trajectory"] = self.trajectory(trace, 0, sample_hz) if out["finite"] else []
        out["end_joints_deg"] = {s: round(float(v), 2) for s, v in zip(SIDS, np.degrees(q[-1, self.physics.qadr]))}
        out["end_bodies_m"] = self.bodies(trace)[0]
        out["sim_seconds"] = round(len(q) * dt, 3)
        out["images"] = self._pictures(trace) if render else []
        return out

    def trajectory(self, trace: Trace, i: int, sample_hz: int = SAMPLE_HZ) -> list[list[float]]:
        """One run for LiveSim to replay: seconds, place and turn of the torso, joints (radians)."""
        q, dt = trace.qpos[i], self.physics.dt
        steps = np.unique(np.round(np.arange(0, len(q) * dt, 1 / sample_hz) / dt).astype(int).clip(0, len(q) - 1))
        rows = np.concatenate([(steps * dt)[:, None], q[steps, :7], q[steps][:, self.physics.qadr]], 1)
        return [[round(float(x), 4) for x in row] for row in rows]

    def bodies(self, trace: Trace) -> list[dict[str, list[float]]]:
        """Where the parts end, in metres from where his centre of mass began (+x his left, -y forward, z up)."""
        mj, m, d, out = self.mj, self.model, self.mj.MjData(self.model), []
        ids = {b: mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, b) for b in BODIES}
        for i in range(len(trace.programs)):
            origin = np.r_[trace["com"][i, 0, :2], 0]
            d.qpos[:] = np.nan_to_num(trace.qpos[i, -1])
            mj.mj_kinematics(m, d)
            out.append({b: [round(float(x), 4) for x in d.xpos[k] - origin] for b, k in ids.items()})
        return out

    def settled_tilt(self, poses_deg: list[dict[int, float]], seconds: float = 1.2) -> list[float]:
        """How far the torso leans after holding each pose on the floor (calibration compares it with the IMU)."""
        n = len(poses_deg)
        worlds, models = [TYPICAL] * n, [self.physics.variant(TYPICAL)] * n
        end = self.physics.settle(np.array([radians(q) for q in poses_deg]), worlds, models, seconds=seconds)
        x, y = end[:, self.physics.q0 + 4], end[:, self.physics.q0 + 5]
        return [float(t) for t in np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))]

    # ---- contacts by name -------------------------------------------------------------------------------------------

    def _pair(self, g1: int, g2: int) -> str:
        mj, m = self.mj, self.model
        return " x ".join(sorted(mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) for g in (g1, g2)))

    def _overlaps(self, d) -> dict[str, float]:
        """Body pair -> how deep it overlaps (negative metres), the floor left out."""
        out: dict[str, float] = {}
        for c in d.contact[:d.ncon]:
            if self.physics.floor not in (c.geom1, c.geom2) and c.dist < 0:
                pair = self._pair(int(c.geom1), int(c.geom2))
                out[pair] = min(out.get(pair, 0.0), float(c.dist))
        return out

    def _without(self, pairs: frozenset[str]):
        """The model without contacts between these pairs of parts; same ids and sizes."""
        if pairs not in self._models:
            spec = self.physics.spec.copy()
            for pair in pairs:
                a, b = pair.split(" x ")
                spec.add_exclude(bodyname1=a, bodyname2=b)
            mj, m = self.mj, self.model
            for p in list(spec.pairs):  # explicit <pair>s (the soles) ignore <exclude>
                if self._pair(*(mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, g) for g in (p.geomname1, p.geomname2))) in pairs:
                    spec.delete(p)
            if len(self._models) > 32:
                self._models = {frozenset(): m}
            self._models[pairs] = spec.compile()
        return self._models[pairs]

    def _pressed(self, trace: Trace, i: int) -> set[str]:
        """The start overlaps that a move pressed clearly deeper."""
        if not (found := trace.overlaps[i]) or not trace.finite[i]:
            return set()
        mj, m, d, fromto, out = self.mj, self.model, self.mj.MjData(self.model), np.zeros(6), set()
        solid = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        part = lambda name: [g for g in solid if m.geom_bodyid[g] == mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, name)]
        pairs = {pair: [(x, y) for x in part(pair.split(" x ")[0]) for y in part(pair.split(" x ")[1])
                        if m.geom_contype[x] & m.geom_conaffinity[y] or m.geom_contype[y] & m.geom_conaffinity[x]]
                 for pair in found}
        for q in trace.qpos[i, ::4]:
            d.qpos[:] = q
            mj.mj_kinematics(m, d)
            for pair, geoms in pairs.items():
                depth = min((mj.mj_geomDistance(m, d, x, y, 0.05, fromto) for x, y in geoms), default=0.0)
                if depth < found[pair] - OVERLAP_GROWTH_M:
                    out.add(pair)
        return out

    def _names(self, trace: Trace, i: int) -> tuple[set[str], set[str]]:
        """(parts that touched the floor besides the feet, pairs that pressed on each other). The sensors only say that
        it happened; the contacts are computed again at up to 80 of those moments to name them."""
        ground = trace["floor_any"][i, :, 0] > trace["l_foot"][i, :, 0] + trace["r_foot"][i, :, 0]
        presses = trace.presses()[i]
        steps = np.flatnonzero(ground | presses)
        mj, m, out = self.mj, trace.models[i], (set(), set())
        d = mj.MjData(m)
        for k in steps[np.linspace(0, len(steps) - 1, min(80, len(steps))).astype(int)] if len(steps) else ():
            d.qpos[:] = trace.qpos[i, max(0, k - 1)]  # sensors describe the state a step started from
            mj.mj_fwdPosition(m, d)
            for c in d.contact[:d.ncon]:
                g1, g2 = int(c.geom1), int(c.geom2)
                if self.physics.floor in (g1, g2):
                    g = g2 if g1 == self.physics.floor else g1
                    if g not in self.physics.foot_geoms:
                        out[0].add(mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]))
                elif c.dist < 0 and presses[k]:
                    out[1].add(self._pair(g1, g2))
        return out

    # ---- pictures ---------------------------------------------------------------------------------------------------

    def _pictures(self, trace: Trace) -> list[str]:
        """Five moments as JPEG (base64), or none where OpenGL is missing."""
        mj, m, out = self.mj, self.looks, []
        try:
            ensure_gl()
            renderer = mj.Renderer(m, height=240, width=320)
        except Exception:
            return out
        from PIL import Image

        d, cam = mj.MjData(m), mj.MjvCamera()
        for k in np.linspace(0, trace.qpos.shape[1] - 1, 5).astype(int):
            d.qpos[:] = trace.qpos[0, k]
            mj.mj_fwdPosition(m, d)
            cam.lookat[:] = d.subtree_com[self.physics.torso]
            cam.distance, cam.azimuth, cam.elevation = 0.9, 120, -12
            renderer.update_scene(d, camera=cam)
            buf = io.BytesIO()
            Image.fromarray(renderer.render()).save(buf, format="JPEG", quality=80)
            out.append(base64.b64encode(buf.getvalue()).decode())
        renderer.close()
        return out

    def mesh_payload(self) -> dict:
        """Visual meshes once (vertices already in each geom's frame), base64 float32/int32 for the browser."""
        mj, m, meshes = self.mj, self.looks, {}
        for g in self.visual:
            mid = int(m.geom_dataid[g])
            va, vn, fa, fn = m.mesh_vertadr[mid], m.mesh_vertnum[mid], m.mesh_faceadr[mid], m.mesh_facenum[mid]
            meshes[mid] = {"v": base64.b64encode(m.mesh_vert[va:va + vn].astype(np.float32).tobytes()).decode(),
                           "f": base64.b64encode(m.mesh_face[fa:fa + fn].astype(np.int32).tobytes()).decode()}
        geoms = [{"id": g, "mesh": int(m.geom_dataid[g]), "rgba": [round(float(x), 3) for x in m.geom_rgba[g]],
                  "body": mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])} for g in self.visual]
        return {"meshes": meshes, "geoms": geoms}

    def geom_poses(self, d) -> list[float]:
        """Where the visual meshes are when the body is as in `d` (for the dashboard's thread only)."""
        out, q, seen = [], np.zeros(4), self._seen
        seen.qpos[:] = d.qpos
        self.mj.mj_kinematics(self.looks, seen)
        for g in self.visual:
            self.mj.mju_mat2Quat(q, seen.geom_xmat[g])
            out.extend(round(float(x), 5) for x in (*seen.geom_xpos[g], *q))
        return out

    def turn_head(self, d, pan_deg: float, tilt_deg: float) -> None:
        """tonyd's head degrees (pan + = left, tilt + = up) onto the model (tilt + = down), within its range."""
        for adr, v, (lo, hi) in zip(self.head_qadr, (math.radians(pan_deg), -math.radians(tilt_deg)), self.head_range):
            d.qpos[adr] = min(hi, max(lo, v))


def _tidy(name: str, value):
    """A numpy scalar as a short plain number."""
    if value.dtype.kind != "f":
        return value.item()
    v = value.item()
    return round(v, DIGITS.get(name.rsplit("_", 1)[-1], 4)) if math.isfinite(v) else None


class LiveSim:
    """What the dashboard shows. The solid Tony is the simulation: it holds the pose from the sliders, or replays what
    the gate or a dream just computed. The blue one beside it is the real robot, right now, from the body feed."""

    def __init__(self, world: World, body: Callable[[], dict | None] = lambda: None) -> None:
        self.world, self.body = world, body  # body(): {"pose", "up", "place", "head"} of the real robot, or None
        self.d = world.mj.MjData(world.model)
        self.ghost = world.mj.MjData(world.model)
        self.lock = threading.Lock()
        self._drawing, self._drawn = threading.Lock(), (0.0, {})  # when, the last frame
        self.status = "idle"
        self.viewers = 0  # dashboards watching; with none, nothing is computed
        self.running = True
        # when it started, rows of World.trajectory, and what the real one did meanwhile (again.py)
        self._replay: tuple[float, np.ndarray, np.ndarray | None] | None = None
        self._used = 0.0  # when somebody last looked at something of their own
        self._ramp = (0.0, 0.0, np.zeros(16), np.zeros(16))  # from (sim time), seconds, from pose, to pose
        self.reset()
        threading.Thread(target=self._loop, name="lab-sim", daemon=True).start()

    def reset(self, pose_deg: dict[int, float] | None = None, up=None) -> None:
        q = radians(pose_deg or {})
        with self.lock:
            self.world.physics.place(self.d, q, up)
            self._replay, self._ramp, self.status, self._used = None, (self.d.time, 0.0, q, q), "idle", time.monotonic()

    def show_pose(self, pose_deg: dict[int, float], seconds: float = 0.6) -> None:
        with self.lock:
            now = self._target()
            goal = np.array([math.radians(pose_deg[s]) if pose_deg.get(s) is not None else now[k]
                             for k, s in enumerate(SIDS)])
            self._replay, self._ramp, self.status = None, (self.d.time, max(0.05, seconds), now, goal), "posing"
            self._used = time.monotonic()

    def play_trajectory(self, rows: list[list[float]], label: str = "replay", real: list[list[float]] | None = None) -> None:
        """Exactly what was computed, at the speed it would really happen. real: the same of the real one, beside it."""
        if rows:
            with self.lock:
                self._replay = time.monotonic(), np.array(rows, float), real and np.array(real, float)
                self.status, self._used = label, time.monotonic()

    def still(self) -> list[list[float]]:
        """The simulated one as he stands there now, as such a row."""
        with self.lock:
            return [[0.0, *self.d.qpos[:7], *self.d.qpos[self.world.physics.qadr]]]

    def free(self) -> bool:
        """Somebody watches, and nobody has used the picture for a while: a dream may be shown."""
        return bool(self.viewers) and self._replay is None and time.monotonic() - self._used > FREE_S

    def dream(self, rows: list[list[float]], says: str) -> None:
        used = self._used
        self.play_trajectory(rows, f"dream: {says}")
        self._used = used

    def joints_deg(self) -> dict[int, float]:
        with self.lock:
            return {s: round(float(v), 2) for s, v in zip(SIDS, np.degrees(self.d.qpos[self.world.physics.qadr]))}

    def frame(self) -> dict:
        """The picture now, computed once however many watch, and by one thread at a time: two in the same MjData crash
        the process."""
        with self._drawing:
            if time.monotonic() - self._drawn[0] > FRAME_S:
                self._drawn = time.monotonic(), self._draw()
            return self._drawn[1]

    def _draw(self) -> dict:
        w, d, real, again = self.world, self.d, self.body(), None
        head = (real or {}).get("head")
        with self.lock:
            if self._replay is not None:
                again = self._show_replay()
            if head is not None:
                w.turn_head(d, *head)
                w.mj.mj_kinematics(w.model, d)
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(d.xmat[w.physics.torso, 8])))))
            out = {"t": round(float(d.time), 3), "status": self.status, "tilt_deg": round(tilt, 1),
                   "poses": w.geom_poses(d), "head": None if head is None else {"pan": head[0], "tilt": head[1]},
                   "joints": {s: round(float(v), 2) for s, v in zip(SIDS, np.degrees(d.qpos[w.physics.qadr]))}}
        if again is not None or real is not None:
            out["ghost"] = self._mirror(real) if again is None else self._did(again)
        return out

    def _mirror(self, real: dict) -> list[float]:
        """The real robot as it stands or lies. The place where its cables were laid out is a hand's width beside the
        simulated one."""
        ahead, left, turned_deg = real["place"]
        w, g, half = self.world, self.ghost, math.radians(turned_deg) / 2
        w.physics.place(g, radians(real["pose"]), real.get("up"))
        turned = np.zeros(4)
        w.mj.mju_mulQuat(turned, np.array([math.cos(half), 0, 0, math.sin(half)]), g.qpos[3:7].copy())
        g.qpos[3:7] = turned
        g.qpos[:2] = BESIDE_M + left, -ahead  # the model faces -y
        if real.get("head") is not None:
            w.turn_head(g, *real["head"])
        w.mj.mj_kinematics(w.model, g)
        return w.geom_poses(g)

    def _did(self, row: np.ndarray) -> list[float]:
        """The real robot at one moment of a move that is long over."""
        w, g = self.world, self.ghost
        g.qpos[:7], g.qpos[w.physics.qadr] = row[1:8], row[8:]
        g.qpos[0] += BESIDE_M
        w.mj.mj_kinematics(w.model, g)
        return w.geom_poses(g)

    def _target(self) -> np.ndarray:
        t0, seconds, a, b = self._ramp
        return a + (b - a) * (1.0 if seconds <= 0 else min(1.0, (self.d.time - t0) / seconds))

    def _show_replay(self) -> np.ndarray | None:
        """Both as they were at this moment. Returns the row of the real one."""
        started, rows, real = self._replay
        now = time.monotonic() - started
        at = lambda rows: rows[min(int(np.searchsorted(rows[:, 0] - rows[0, 0], now)), len(rows) - 1)]  # noqa: E731
        row = at(rows)
        self.d.qpos[:7], self.d.qpos[self.world.physics.qadr], self.d.qvel[:] = row[1:8], row[8:], 0
        self.world.mj.mj_forward(self.world.model, self.d)
        if now > max(some[-1, 0] - some[0, 0] for some in (rows, real) if some is not None):
            q = row[8:].copy()
            self._replay, self._ramp, self.status = None, (self.d.time, 0.0, q, q), "replay finished"
        return None if real is None else at(real)

    def _loop(self) -> None:
        w, last = self.world, time.monotonic()
        while self.running:
            time.sleep(0.01 if self.viewers else 0.2)
            now = time.monotonic()
            steps, last = min(50, int((now - last) / w.physics.dt)), now
            if not self.viewers or self._replay is not None:
                continue
            with self.lock:
                for _ in range(steps):
                    self.d.ctrl[w.physics.act] = self._target()
                    w.mj.mj_step(w.model, self.d)
                broken = not np.isfinite(self.d.qpos).all()
            if broken:
                self.reset()
