"""MuJoCo for the lab: a deterministic gate evaluation per move, and a live world the dashboard watches.

The model is the pinned PAB47/TonyPi MJCF (`tonypi-sim install`, or TONYPI_LAB_MODEL=/path/scene.xml). Joint angles
here are the model's own (radians inside, degrees at the edges) and come from `calibration.py`.

Gate physics follow the servos: each frame moves its targets linearly from where the joints are toward the frame
targets over the frame time (what an LX bus servo does with a timed move), and the final pose is held for a settle
period. The world reports tilt, support margin, ground and self contacts, torque saturation, joint tracking and a
30 Hz trajectory the dashboard can replay.
"""

from __future__ import annotations

import base64
import io
import math
import os
import threading
import time
from pathlib import Path

import numpy as np

from .joints import JOINTS

SAMPLE_HZ = 30
OVERLAP_GROWTH_M = 0.004  # a start-pose overlap may press this much deeper before it counts as a collision


def model_path() -> Path:
    env = os.environ.get("TONYPI_LAB_MODEL")
    if env:
        return Path(env)
    from tonypi.simulation.catalog import repository

    return repository() / "model" / "scene.xml"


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


class World:
    """Shared, read-only model plus helpers. Every evaluation makes its own MjData, so they can run in parallel."""

    def __init__(self, path: Path | None = None) -> None:
        import mujoco as mj

        self.mj = mj
        self.path = Path(path or model_path())
        if not self.path.is_file():
            raise FileNotFoundError(f"no MuJoCo model at {self.path}; run `uv run --extra lab tonypi-sim install` "
                                    "or set TONYPI_LAB_MODEL")
        self.model = mj.MjModel.from_xml_path(str(self.path))
        m = self.model
        jid = lambda n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)
        aid = lambda n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, n)
        self.sids = sorted(JOINTS)
        self.qadr = np.array([m.jnt_qposadr[jid(JOINTS[s].sim)] for s in self.sids])
        self.dadr = np.array([m.jnt_dofadr[jid(JOINTS[s].sim)] for s in self.sids])
        self.act = np.array([aid(JOINTS[s].sim) for s in self.sids])
        if min(self.act) < 0 or min(self.qadr) < 0:
            raise ValueError("model does not have Tony's 16 body joints/actuators")
        self.all_act = np.arange(m.nu)
        self.torso = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "torso")
        self.floor = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "floor")
        self.soles = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, f"{s}_ankle_roll_sole") for s in ("l", "r")}
        self.sole_sites = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, f"{s}_ankle_roll_site") for s in ("l", "r")]
        self.visual = [g for g in range(m.ngeom) if m.geom_group[g] == 2 and m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH]
        self.forcerange = m.actuator_forcerange[self.act].copy()
        self.home = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, "home")
        # Head (PWM servos, no position feedback on the real robot): shown from tonyd's last commanded angles.
        hj = [jid(n) for n in ("head_pan", "head_tilt")]
        self.head_qadr = [int(m.jnt_qposadr[j]) for j in hj] if min(hj) >= 0 else []
        self.head_range = [tuple(m.jnt_range[j]) for j in hj] if self.head_qadr else []
        ha = [aid(n) for n in ("head_pan", "head_tilt")]
        self.head_act = ha if min(ha) >= 0 else []

    # ---- state helpers ---------------------------------------------------------------------------------------------

    def head_rad(self, pan_deg: float, tilt_deg: float) -> list[float]:
        """tonyd head degrees (pan + = left, tilt + = up) -> model joint radians (pan about +z = left; tilt about +x
        = down, so negated), clamped to the model's range (pan +-45 deg, tilt -30..+52 deg down)."""
        out = []
        for v, (lo, hi) in zip((math.radians(pan_deg), -math.radians(tilt_deg)), self.head_range):
            out.append(min(hi, max(lo, v)))
        return out

    def set_head(self, d, pan_deg: float, tilt_deg: float, ctrl: bool = True) -> None:
        if not self.head_qadr:
            return
        q = self.head_rad(pan_deg, tilt_deg)
        for adr, v in zip(self.head_qadr, q):
            d.qpos[adr] = v
        if ctrl and self.head_act:
            d.ctrl[self.head_act] = q
        self.mj.mj_forward(self.model, d)

    def new_data(self):
        d = self.mj.MjData(self.model)
        self.mj.mj_resetDataKeyframe(self.model, d, self.home)
        return d

    def place(self, d, pose_deg: dict[int, float], model=None) -> None:
        """Set joint angles, keep the torso upright, and lower the body so the lowest sole touches the floor."""
        mj, m = self.mj, model if model is not None else self.model
        mj.mj_resetDataKeyframe(m, d, self.home)
        for i, s in enumerate(self.sids):
            if pose_deg.get(s) is not None:
                d.qpos[self.qadr[i]] = math.radians(pose_deg[s])
        mj.mj_kinematics(m, d)
        bottom = min(self._sole_corners(d)[:, 2])
        d.qpos[2] -= bottom - 0.0005
        d.qvel[:] = 0
        d.ctrl[self.act] = d.qpos[self.qadr]
        mj.mj_forward(m, d)

    def _pair(self, g1: int, g2: int) -> str:
        mj, m = self.mj, self.model
        a = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g1])
        b = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g2])
        return " x ".join(sorted((a, b)))

    def _model_excluding(self, pairs: frozenset[str]):
        """The model with contacts between these body pairs ("a x b") turned off; same ids and sizes. Cached."""
        if not pairs:
            return self.model
        cache = self.__dict__.setdefault("_excluded", {})
        if pairs not in cache:
            spec = self.mj.MjSpec.from_file(str(self.path))
            for pair in sorted(pairs):
                a, b = pair.split(" x ")
                spec.add_exclude(bodyname1=a, bodyname2=b)
            mj, m = self.mj, self.model
            for p in list(spec.pairs):  # explicit <pair>s (the soles) ignore <exclude>
                g1, g2 = (mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, n) for n in (p.geomname1, p.geomname2))
                if self._pair(g1, g2) in pairs:
                    spec.delete(p)
            if len(cache) > 32:
                cache.clear()
            cache[pairs] = spec.compile()
        return cache[pairs]

    def _pair_geoms(self, pair: str) -> list[tuple[int, int]]:
        mj, m = self.mj, self.model
        a, b = (mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n) for n in pair.split(" x "))
        ga = [g for g in range(m.ngeom) if m.geom_bodyid[g] == a and (m.geom_contype[g] or m.geom_conaffinity[g])]
        gb = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]
        return [(x, y) for x in ga for y in gb
                if (m.geom_contype[x] & m.geom_conaffinity[y]) or (m.geom_contype[y] & m.geom_conaffinity[x])]

    def _min_distance(self, m, d, geoms: list[tuple[int, int]]) -> float:
        fromto = np.zeros(6)
        return min((self.mj.mj_geomDistance(m, d, x, y, 0.05, fromto) for x, y in geoms), default=0.0)

    def _self_overlaps(self, d) -> dict[str, float]:
        """Body pair -> deepest penetration (negative metres) among non-floor contacts right now."""
        out: dict[str, float] = {}
        for c in d.contact[:d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if self.floor in (g1, g2) or c.dist >= 0:
                continue
            pair = self._pair(g1, g2)
            out[pair] = min(out.get(pair, 0.0), float(c.dist))
        return out

    def _sole_corners(self, d, which=(0, 1)) -> np.ndarray:
        pts = []
        for k in which:
            site = self.sole_sites[k]
            size = self.model.site_size[site]
            R = d.site_xmat[site].reshape(3, 3)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    pts.append(d.site_xpos[site] + R @ np.array([sx * size[0], sy * size[1], -size[2]]))
        return np.array(pts)

    def tilt_deg(self, d) -> float:
        return math.degrees(math.acos(float(np.clip(d.xmat[self.torso, 8], -1, 1))))

    def joints_deg(self, d) -> dict[int, float]:
        return {s: round(math.degrees(d.qpos[self.qadr[i]]), 2) for i, s in enumerate(self.sids)}

    def support_margin(self, d, feet: list[int]) -> float | None:
        """Signed distance (m) from the CoM ground projection to the edge of the support polygon (+ = inside)."""
        if not feet:
            return None
        pts = self._sole_corners(d, feet)[:, :2]
        hull = _hull(pts)
        com = d.subtree_com[self.torso, :2]
        return _signed_distance(com, hull)

    # ---- gate evaluation ---------------------------------------------------------------------------------------------

    def evaluate(self, compiled: dict, settle_s: float = 1.0, render: bool = False, sample_hz: int = SAMPLE_HZ) -> dict:
        """Run compiled frames (moves.compile_move) from their start pose. Pure function of its inputs."""
        mj = self.mj
        probe = self.new_data()
        self.place(probe, compiled["start_deg"])
        # Overlaps already present in the start pose (usually a measured pose under a rough calibration: the model's
        # collision capsules are fatter than the real parts) are a baseline, not something the move causes. Those
        # body pairs get no contact forces in this run (else the sim shoves the legs apart and the hip servos
        # saturate against a collision the real robot doesn't have); they count as a self-collision only if they
        # press clearly deeper than at the start.
        start_overlap = self._self_overlaps(probe)
        m = self._model_excluding(frozenset(start_overlap))
        watch = {pair: (self._pair_geoms(pair), dist) for pair, dist in start_overlap.items()}
        d = mj.MjData(m)
        self.place(d, compiled["start_deg"], model=m)
        dt = m.opt.timestep
        # Let the body come to rest on the floor holding the start pose.
        for _ in range(int(0.4 / dt)):
            mj.mj_step(m, d)
        start_tilt = self.tilt_deg(d)
        start_xy = d.subtree_com[self.torso, :2].copy()
        start_rot = d.xmat[self.torso].reshape(3, 3).copy()
        targets = d.qpos[self.qadr].copy()

        stats = {"max_tilt": start_tilt, "min_margin": None, "ground": set(), "self": set(), "sat_run": 0.0,
                 "sat_max_s": 0.0, "sat_joint": None, "max_speed": 0.0, "speed_joint": None, "finite": True,
                 "airborne_s": 0.0, "min_com_z": float("inf")}
        traj, track, images = [], [], []
        next_sample = [0.0]
        renderer = None
        if render:
            try:
                ensure_gl()
                renderer = mj.Renderer(m, height=240, width=320)
            except Exception:
                renderer = None

        def sample():
            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                stats["finite"] = False
                return
            tilt = self.tilt_deg(d)
            stats["max_tilt"] = max(stats["max_tilt"], tilt)
            stats["min_com_z"] = min(stats["min_com_z"], float(d.subtree_com[self.torso, 2]))
            for pair, (geoms, base) in watch.items():
                if self._min_distance(m, d, geoms) < base - OVERLAP_GROWTH_M:
                    stats["self"].add(pair)
            feet = set()
            for c in d.contact[:d.ncon]:
                g1, g2 = int(c.geom1), int(c.geom2)
                if self.floor in (g1, g2):
                    g = g2 if g1 == self.floor else g1
                    if g in self.soles:
                        feet.add(0 if mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g).startswith("l") else 1)
                    else:
                        stats["ground"].add(mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g))
                elif c.dist < 0:
                    stats["self"].add(self._pair(g1, g2))
            if feet:
                margin = self.support_margin(d, sorted(feet))
                if stats["min_margin"] is None or margin < stats["min_margin"]:
                    stats["min_margin"] = margin
            else:
                stats["airborne_s"] += dt
            force = d.actuator_force[self.act]
            sat = np.abs(force) >= 0.98 * np.abs(self.forcerange[:, 1])
            if sat.any():
                stats["sat_run"] += dt
                if stats["sat_run"] > stats["sat_max_s"]:
                    stats["sat_max_s"] = stats["sat_run"]
                    stats["sat_joint"] = JOINTS[self.sids[int(np.argmax(np.abs(force)))]].name
            else:
                stats["sat_run"] = 0.0
            speed = np.abs(d.qvel[self.dadr])
            if speed.max() > stats["max_speed"]:
                stats["max_speed"] = float(speed.max())
                stats["speed_joint"] = JOINTS[self.sids[int(np.argmax(speed))]].name
            if d.time >= next_sample[0]:
                traj.append([round(float(d.time), 3)] + [round(float(x), 4) for x in d.qpos[:7]]
                            + [round(float(x), 4) for x in d.qpos[self.qadr]])
                next_sample[0] += 1.0 / sample_hz

        t0 = d.time
        for n, frame in enumerate(compiled["raw_frames"]):
            goal = np.array([math.radians(compiled["frames_deg"][n]["pose"][s]) for s in self.sids])
            begin = d.qpos[self.qadr].copy()
            steps = max(1, math.ceil(frame["ms"] / 1000 / dt))
            for k in range(steps):
                f = min(1.0, (k + 1) / steps)
                targets = begin + (goal - begin) * f
                d.ctrl[self.act] = targets
                mj.mj_step(m, d)
                sample()
                if not stats["finite"]:
                    break
            if not stats["finite"]:
                break
            if n + 1 == len(compiled["raw_frames"]) or compiled["frames_deg"][n].get("key"):
                track.append(round(float(np.degrees(np.abs(d.qpos[self.qadr] - goal)).max()), 2))
            if renderer is not None and (n == len(compiled["raw_frames"]) - 1 or n % max(1, len(compiled["raw_frames"]) // 3) == 0):
                images.append(self._render(renderer, d))
        for _ in range(int(settle_s / dt)):
            if not stats["finite"]:
                break
            d.ctrl[self.act] = targets
            mj.mj_step(m, d)
            sample()
        if renderer is not None:
            images.append(self._render(renderer, d))
            renderer.close()
        end_rot = d.xmat[self.torso].reshape(3, 3)
        yaw = math.degrees(math.atan2(end_rot[1, 0], end_rot[0, 0]) - math.atan2(start_rot[1, 0], start_rot[0, 0]))
        feet_end = set()
        for c in d.contact[:d.ncon]:
            for g in (int(c.geom1), int(c.geom2)):
                if g in self.soles:
                    feet_end.add(g)
        return {
            "finite": stats["finite"], "start_tilt_deg": round(start_tilt, 2),
            "max_tilt_deg": round(stats["max_tilt"], 2), "end_tilt_deg": round(self.tilt_deg(d), 2),
            "min_support_margin_mm": None if stats["min_margin"] is None else round(stats["min_margin"] * 1000, 1),
            "ground_contacts": sorted(stats["ground"]), "self_collisions": sorted(stats["self"]),
            "start_overlaps": sorted(start_overlap),
            "torque_saturation_s": round(stats["sat_max_s"], 3), "saturated_joint": stats["sat_joint"],
            "peak_joint_speed_dps": round(math.degrees(stats["max_speed"]), 1), "fastest_joint": stats["speed_joint"],
            "keyframe_lag_deg": track,
            "end_tracking_error_deg": round(float(np.degrees(np.abs(d.qpos[self.qadr] - targets)).max()), 2),
            "airborne_s": round(stats["airborne_s"], 3), "feet_on_ground_at_end": len(feet_end),
            "displacement_m": round(float(np.linalg.norm(d.subtree_com[self.torso, :2] - start_xy)), 4),
            "yaw_deg": round((yaw + 180) % 360 - 180, 1),
            "end_speed_m_s": round(float(np.linalg.norm(d.qvel[:3])), 4),
            "end_joints_deg": self.joints_deg(d), "sim_seconds": round(float(d.time - t0), 3),
            "end_bodies_m": {b: [round(float(x), 4) for x in (d.xpos[self.mj.mj_name2id(m, self.mj.mjtObj.mjOBJ_BODY, b)]
                                                                - np.r_[start_xy, 0])]
                             for b in ("torso", "head_tilt", "l_gripper", "r_gripper", "l_ankle_roll", "r_ankle_roll")},
            "trajectory": traj, "images": images,
        }

    def _render(self, renderer, d) -> str:
        cam = self.mj.MjvCamera()
        cam.lookat[:] = d.subtree_com[self.torso]
        cam.distance, cam.azimuth, cam.elevation = 0.9, 120, -12
        renderer.update_scene(d, camera=cam)
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(renderer.render()).save(buf, format="JPEG", quality=80)
        return base64.b64encode(buf.getvalue()).decode()

    def settled_tilt(self, pose_deg: dict[int, float], seconds: float = 1.2) -> float:
        """Static calibration probe: hold a pose on the floor and report where the torso settles."""
        d = self.new_data()
        self.place(d, pose_deg)
        for _ in range(int(seconds / self.model.opt.timestep)):
            self.mj.mj_step(self.model, d)
        return self.tilt_deg(d)

    # ---- dashboard geometry -----------------------------------------------------------------------------------------

    def mesh_payload(self) -> dict:
        """Visual meshes once (vertices already in each geom's frame), base64 float32/int32 for the browser."""
        m = self.model
        meshes = {}
        for g in self.visual:
            mid = int(m.geom_dataid[g])
            if mid in meshes:
                continue
            va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
            meshes[mid] = {"v": base64.b64encode(m.mesh_vert[va:va + vn].astype(np.float32).tobytes()).decode(),
                           "f": base64.b64encode(m.mesh_face[fa:fa + fn].astype(np.int32).tobytes()).decode()}
        geoms = [{"id": g, "mesh": int(m.geom_dataid[g]), "rgba": [round(float(x), 3) for x in m.geom_rgba[g]],
                  "body": self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])} for g in self.visual]
        return {"meshes": meshes, "geoms": geoms}

    def geom_poses(self, d) -> list[float]:
        out = []
        q = np.zeros(4)
        for g in self.visual:
            self.mj.mju_mat2Quat(q, d.geom_xmat[g])
            out.extend(round(float(x), 5) for x in d.geom_xpos[g])
            out.extend(round(float(x), 5) for x in q)
        return out


class LiveSim:
    """The world the dashboard watches: steps in real time in its own thread, plays moves and replays, holds a pose
    from the joint sliders, and keeps a kinematic ghost of the real robot's measured joints for comparison."""

    def __init__(self, world: World) -> None:
        self.world = world
        self.d = world.new_data()
        self.ghost = world.new_data()
        self.ghost_pose: dict[int, float] | None = None
        self.head: tuple[float, float] | None = None  # tonyd's commanded head (deg); None = unknown since startup
        self.lock = threading.Lock()
        self.queue: list[tuple[float, np.ndarray]] = []  # (duration s, goal rad)
        self.replay: list[list[float]] | None = None
        self.replay_t0 = 0.0
        self.paused = False
        self.status = "idle"
        self.version = 0
        world.place(self.d, {s: 0.0 for s in JOINTS})
        self._targets = self.d.qpos[world.qadr].copy()
        self._seg: tuple[float, float, np.ndarray, np.ndarray] | None = None
        self.viewers = 0  # dashboards watching; with none and nothing to play, the world sleeps (Pi CPU)
        self.running = True
        threading.Thread(target=self._loop, name="lab-sim", daemon=True).start()

    def reset(self, pose_deg: dict[int, float] | None = None) -> None:
        with self.lock:
            self.queue.clear()
            self._seg, self.replay = None, None
            self.world.place(self.d, pose_deg or {s: 0.0 for s in JOINTS})
            if self.head is not None:
                self.world.set_head(self.d, *self.head)
            self._targets = self.d.qpos[self.world.qadr].copy()
            self.status = "idle"

    def show_pose(self, pose_deg: dict[int, float], seconds: float = 0.6) -> None:
        goal = self._targets.copy()
        for i, s in enumerate(self.world.sids):
            if pose_deg.get(s) is not None:
                goal[i] = math.radians(pose_deg[s])
        with self.lock:
            self.replay = None
            self.queue = [(max(0.05, seconds), goal)]
            self.status = "posing"

    def play(self, compiled: dict) -> None:
        """Run a compiled move live, from its start pose."""
        with self.lock:
            self.world.place(self.d, compiled["start_deg"])
            if self.head is not None:
                self.world.set_head(self.d, *self.head)
            self._targets = self.d.qpos[self.world.qadr].copy()
            self.replay, self._seg = None, None
            self.queue = [(f["ms"] / 1000, np.radians([f["pose"][s] for s in self.world.sids]))
                          for f in compiled["frames_deg"]]
            self.status = f"playing {compiled['move']['name']}"

    def play_trajectory(self, traj: list[list[float]], label: str = "replay") -> None:
        """Kinematic replay of a gate evaluation's recorded trajectory (exactly what the gate saw)."""
        with self.lock:
            self.queue.clear()
            self._seg = None
            self.replay, self.replay_t0 = traj, time.monotonic()
            self.status = label

    def set_ghost(self, pose_deg: dict[int, float | None] | None) -> None:
        if pose_deg is None or any(v is None for v in pose_deg.values()):
            self.ghost_pose = None
            return
        self.ghost_pose = pose_deg
        with self.lock:
            self.world.place(self.ghost, pose_deg)
            self.ghost.qpos[0] += 0.25  # stand the ghost beside the simulated robot
            if self.head is not None:
                self.world.set_head(self.ghost, *self.head)

    def set_head(self, head: tuple[float, float] | None) -> None:
        """tonyd's commanded head angles (it has no head sensor) -> the simulated robot and the ghost."""
        if head == self.head:
            return
        self.head = head
        pan, tilt = head if head is not None else (0.0, 0.0)
        with self.lock:
            self.world.set_head(self.d, pan, tilt)
            if self.ghost_pose is not None:
                self.world.set_head(self.ghost, pan, tilt, ctrl=False)

    def joints_deg(self) -> dict[int, float]:
        with self.lock:
            return self.world.joints_deg(self.d)

    def frame(self) -> dict:
        with self.lock:
            out = {"t": round(float(self.d.time), 3), "status": self.status, "tilt_deg": round(self.world.tilt_deg(self.d), 1),
                   "poses": self.world.geom_poses(self.d), "joints": self.world.joints_deg(self.d),
                   "head": None if self.head is None else {"pan": self.head[0], "tilt": self.head[1],
                                                           "source": "commanded (no head sensor)"}}
            if self.ghost_pose is not None:
                out["ghost"] = self.world.geom_poses(self.ghost)
        return out

    def _loop(self) -> None:
        mj, m = self.world.mj, self.world.model
        dt = m.opt.timestep
        last = time.monotonic()
        while self.running:
            now = time.monotonic()
            if self.viewers == 0 and not self.queue and self._seg is None and self.replay is None:
                time.sleep(0.2)
                last = time.monotonic()
                continue
            steps = min(50, int((now - last) / dt))
            if steps == 0:
                time.sleep(dt)
                continue
            last += steps * dt
            with self.lock:
                if self.paused:
                    continue
                if self.replay is not None:
                    self._replay_step(now)
                    continue
                for _ in range(steps):
                    self._advance(dt)
                    mj.mj_step(m, self.d)
                if not np.isfinite(self.d.qpos).all():
                    self.world.place(self.d, {s: 0.0 for s in JOINTS})
                    self.status = "physics blew up; reset"

    def _advance(self, dt: float) -> None:
        if self._seg is None and self.queue:
            dur, goal = self.queue.pop(0)
            self._seg = (0.0, dur, self.d.qpos[self.world.qadr].copy(), goal)
        if self._seg is not None:
            t, dur, begin, goal = self._seg
            t += dt
            self._targets = begin + (goal - begin) * min(1.0, t / dur)
            self._seg = None if t >= dur else (t, dur, begin, goal)
            if self._seg is None and not self.queue:
                self.status = "holding"
        self.d.ctrl[self.world.act] = self._targets

    def _replay_step(self, now: float) -> None:
        t = now - self.replay_t0
        traj = self.replay
        row = next((r for r in traj if r[0] - traj[0][0] >= t), None)
        if row is None:
            row, self.replay = traj[-1], None
            self.status = "replay finished"
        self.d.qpos[:7] = row[1:8]
        self.d.qpos[self.world.qadr] = row[8:]
        self.d.qvel[:] = 0
        self._targets = self.d.qpos[self.world.qadr].copy()
        self.world.mj.mj_forward(self.world.model, self.d)


def _hull(pts: np.ndarray) -> np.ndarray:
    pts = sorted(set(map(tuple, np.round(pts, 6))))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def _signed_distance(p: np.ndarray, hull: np.ndarray) -> float:
    if len(hull) < 3:
        return -float(np.min(np.linalg.norm(hull - p, axis=1))) if len(hull) else -1.0
    inside, best = True, float("inf")
    n = len(hull)
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        e = b - a
        cross = e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])
        if cross < 0:
            inside = False
        t = float(np.clip(np.dot(p - a, e) / max(np.dot(e, e), 1e-12), 0, 1))
        best = min(best, float(np.linalg.norm(p - (a + t * e))))
    return best if inside else -best
