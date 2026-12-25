"""Many futures at once: N simulated Tonys playing timed servo moves in parallel on MuJoCo's native threads.

A move runs here about 10 times faster than stepping MuJoCo from Python, because Python only touches the simulation
where a servo frame starts or ends: everything between goes to `mujoco.rollout` as one block, and tilt, contacts,
torque and tracking come back as arrays from sensors added to the model in memory (the pinned files stay untouched).

A frame does what tonyd and an LX bus servo do with it: from where the joint is now, at constant speed, to the target.
A joint whose target stays is not told again (tonyd/motor.py says why).

`World` (sim.py) uses this for the gate, `check.py` and the daydreamer for whole populations of moves. Each run has its
own `Variant` of the world (worlds.py draws them), so what works here does not only work in one exact world.
"""

from __future__ import annotations

import copy
import functools
import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tonypi.motion.body_model import TWIST_BOARD

from .joints import JOINTS

SIDS = sorted(JOINTS)
SAME = math.radians(0.12)  # half a servo count
MARGIN_DIRS = np.stack([np.cos(a := np.arange(64) * 2 * math.pi / 64), np.sin(a)])  # support margin, 64 directions
TOUCH_N = 3.0  # body parts that press on each other less than this only touch (an arm hanging against the hip: 1..2 N)
FORCE_FULL = 0.98  # a servo at this share of its torque limit counts as saturated
ASKS, OFF = math.radians(0.5), math.radians(4)  # a servo told to go so far has work to do; standing he is less off
AT_ONCE_S = 0.06  # a servo's force needs so long to build up
LYING = {"face_down": (0, 1, 0), "on_back": (0, -1, 0), "on_side": (1, 0, 0)}  # which way is up, torso frame
SPRINGY = 0.55  # MuJoCo's impedance of a soft floor: low, so that it is a spring, and constant, or it lets go when raised
SPRING = 870.0  # mm/s^2: with this stiffness times 1 / Variant.soft he sinks in by Variant.soft (tests/test_physics.py)
MIDDLE = 4  # so much stiffer are the first two pads of a sole, beside its middle, than the four at its corners
TWIST = 0.25  # N m/rad times mm: a foot twists in the pile, and the softer the carpet, the further (`Variant.soft`)
BOARD_MM = 0.02  # a floor that gives way less than this is a board: springs that stiff blow up in steps of 4 ms
LIMP_FRICTION = 0.5  # N m a servo resists with torque off. Estimate: enough to stand limp in `stand`, which Tony does


@dataclass(frozen=True)
class Variant:
    """How one simulated world differs from the model. 1 / 0 everywhere = the model itself."""

    friction: float = 1.0
    mass: float = 1.0
    strength: float = 1.0  # servo torque limit (battery voltage, heat)
    stiffness: float = 1.0  # servo position gain
    soft: float = 0.0  # how deep the soles sink into the floor when he stands, mm. Tony's carpet: 0.35 to 0.6
    damping: float = 1.0  # of a soft floor: 1 = it only gives way, less = it swings back, as a carpet does
    slope: tuple[float, float] = (0.0, 0.0)  # floor slope in degrees, to the left and backward
    offsets: tuple[float, ...] = (0.0,) * 16  # true joint angle minus what we think it is, degrees (servo id order)
    ahead: float = 0.0  # mm that all of his weight together sits further in front than the model's


def lean(spec):
    """Without what only looks good, and of every mesh only the convex hull, which is all that MuJoCo collides. Same
    numbers, and a tenth of the size: every simulated world has a copy of its own."""
    import mujoco as mj

    spec.compiler.discardvisual = True
    m = spec.compile()
    meshes = {mesh.name: mesh for mesh in spec.meshes}
    for i in range(m.nmesh):
        at, name, turn, new = m.mesh_graphadr[i], m.mesh(i).name, np.zeros(9), np.zeros(m.mesh_vertnum[i], int)
        if at < 0:
            continue
        n, faces = m.mesh_graph[at:at + 2]  # the layout is in MuJoCo's docs, mjModel.mesh_graph
        ids, faces = m.mesh_graph[at + 2 + n:][:n], m.mesh_graph[at + 2 + 3 * n + 3 * faces:][:3 * faces]
        new[ids] = np.arange(n)
        mj.mju_quat2Mat(turn, m.mesh_quat[i])  # the compiler had moved the mesh to its centre
        corners = m.mesh_vert[m.mesh_vertadr[i] + ids].astype(float) @ turn.reshape(3, 3).T + m.mesh_pos[i]
        spec.delete(meshes[name])
        spec.add_mesh(name=name, uservert=corners.flatten().tolist(), userface=new[faces].tolist())
    return spec


def build(path: Path):
    """Tony's body (motion/body_model.py) plus the sensors the judge reads."""
    import mujoco as mj

    from tonypi.motion.body_model import load_spec

    spec = lean(load_spec(path))
    for s in list(spec.sensors):
        spec.delete(s)
    obj, sens = mj.mjtObj, mj.mjtSensor

    def add(name, kind, objtype, objname, **kw):
        spec.add_sensor(name=name, type=kind, objtype=objtype, objname=objname, **kw)

    def touching(name, objtype, objname, reftype, refname, what=(1, 0, 1)):  # data = how many contacts match
        add(name, sens.mjSENS_CONTACT, objtype, objname, reftype=reftype, refname=refname,
            intprm=[*what] + [0] * (len(spec.sensors[0].intprm) - 3))

    add("up", sens.mjSENS_FRAMEZAXIS, obj.mjOBJ_XBODY, "torso")
    add("com", sens.mjSENS_SUBTREECOM, obj.mjOBJ_BODY, "torso")
    add("acc", sens.mjSENS_ACCELEROMETER, obj.mjOBJ_SITE, "imu")
    add("gyro", sens.mjSENS_GYRO, obj.mjOBJ_SITE, "imu")
    for s in SIDS:
        add(f"force{s}", sens.mjSENS_ACTUATORFRC, obj.mjOBJ_ACTUATOR, JOINTS[s].sim)
    for side in "lr":
        add(f"{side}_hand", sens.mjSENS_FRAMEPOS, obj.mjOBJ_XBODY, f"{side}_gripper", reftype=obj.mjOBJ_XBODY, refname="torso")
        site = f"{side}_ankle_roll_site"
        add(f"{side}_pos", sens.mjSENS_FRAMEPOS, obj.mjOBJ_SITE, site)
        add(f"{side}_x", sens.mjSENS_FRAMEXAXIS, obj.mjOBJ_SITE, site)
        add(f"{side}_y", sens.mjSENS_FRAMEYAXIS, obj.mjOBJ_SITE, site)
        touching(f"{side}_sole", obj.mjOBJ_GEOM, "floor", obj.mjOBJ_XBODY, f"{side}_ankle_roll")
        # The ankle's servo sits on the foot plate. In the model it can reach the floor through a tilted plate.
        touching(f"{side}_foot", obj.mjOBJ_GEOM, "floor", obj.mjOBJ_XBODY, f"{side}_ankle_pitch")
    touching("floor_any", obj.mjOBJ_GEOM, "floor", obj.mjOBJ_XBODY, "torso")
    touching("self", obj.mjOBJ_XBODY, "torso", obj.mjOBJ_XBODY, "torso", (3, 2, 1))  # how many, and the hardest one
    return spec


@dataclass
class Program:
    """One move as arrays: frame k ends at step `ends[k]` with the joints told to be at `goals[k]` (radians)."""

    ends: np.ndarray
    goals: np.ndarray
    keys: list[int] = field(default_factory=list)  # frames that are keyframes (for the lag report)

    @classmethod
    def of(cls, frames_deg: list[dict], dt: float) -> Program:
        """frames_deg: [{"ms", "pose": {servo id: degrees}, "key"}] as moves.compile_move makes them."""
        t = np.cumsum([f["ms"] for f in frames_deg]) / 1000
        ends = np.maximum(np.round(t / dt).astype(int), np.arange(1, len(t) + 1))
        goals = np.radians([[f["pose"][s] for s in SIDS] for f in frames_deg])
        return cls(ends, goals, [k for k, f in enumerate(frames_deg) if f.get("key") or k == len(frames_deg) - 1])


class Physics:
    def __init__(self, path: Path, threads: int | None = None) -> None:
        import mujoco as mj
        from mujoco import rollout

        self.mj = mj
        self.spec = build(path)
        self.model = self.spec.compile()
        m = self.model
        self.dt = float(m.opt.timestep)
        name = lambda kind, n: mj.mj_name2id(m, kind, n)
        joints = [name(mj.mjtObj.mjOBJ_JOINT, JOINTS[s].sim) for s in SIDS]
        self.act = np.array([name(mj.mjtObj.mjOBJ_ACTUATOR, JOINTS[s].sim) for s in SIDS])
        if min(joints) < 0 or min(self.act) < 0:
            raise ValueError("model does not have Tony's 16 body joints/actuators")
        self.qadr = np.array([m.jnt_qposadr[j] for j in joints])
        self.dadr = np.array([m.jnt_dofadr[j] for j in joints])
        self.torque_limit = m.actuator_forcerange[self.act, 1].copy()
        self.torso = name(mj.mjtObj.mjOBJ_BODY, "torso")
        self.floor = name(mj.mjtObj.mjOBJ_GEOM, "floor")
        self.pads = np.array([[name(mj.mjtObj.mjOBJ_GEOM, f"{s}_sole_pad{n}") for n in range(6)] for s in "lr"])
        self.twists = np.array([name(mj.mjtObj.mjOBJ_JOINT, f"{s}_twist") for s in "lr"])
        foot = {name(mj.mjtObj.mjOBJ_BODY, f"{s}_{part}") for s in "lr" for part in ("ankle_pitch", "ankle_roll", "pile")}
        self.foot_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in foot}
        self.sole_half = m.site_size[name(mj.mjtObj.mjOBJ_SITE, "l_ankle_roll_site")].copy()
        self.home = name(mj.mjtObj.mjOBJ_KEY, "home")
        self._spec = int(mj.mjtState.mjSTATE_FULLPHYSICS)
        self.nstate = mj.mj_stateSize(m, self._spec)
        self.q0, self.v0 = 1, 1 + m.nq  # state = time, qpos, qvel, ...
        self.sensor = {}
        for i in range(m.nsensor):
            a = m.sensor_adr[i]
            self.sensor[m.sensor(i).name] = slice(a, a + m.sensor_dim[i])
        a = self.sensor[f"force{SIDS[0]}"].start
        self.sensor["force"] = slice(a, a + 16)
        self.threads = threads or max(1, (os.cpu_count() or 2) - 1)
        self._pool = rollout.Rollout(nthread=self.threads if self.threads > 1 else 0)
        self._data = [mj.MjData(m) for _ in range(self.threads)]
        self._turn = threading.Lock()  # the pool serves one caller at a time; two at once crash the process

    # ---- worlds -----------------------------------------------------------------------------------------------------

    def variant(self, v: Variant, base=None):
        """A model with that world's floor, weight, servos and slope."""
        m = copy.copy(self.model if base is None else base)
        if v.friction != 1:
            m.geom_friction[:, 0] *= v.friction
            m.pair_friction[:, :2] *= v.friction
        if v.soft > BOARD_MM:
            m.geom_solimp[self.pads, :2] = SPRINGY
            m.geom_solref[self.pads] = math.sqrt(v.soft / SPRING) / v.damping, v.damping  # he sinks in by the product
            m.geom_solref[self.pads[:, :2], 0] /= math.sqrt(MIDDLE)
            m.jnt_stiffness[self.twists] = min(TWIST_BOARD, TWIST / v.soft)
        if v.stiffness != 1:
            m.actuator_gainprm[self.act, 0] *= v.stiffness
            m.actuator_biasprm[self.act, 1] *= v.stiffness
            m.actuator_biasprm[self.act, 2] *= math.sqrt(v.stiffness)
        if v.strength != 1:
            m.actuator_forcerange[self.act] *= v.strength
        if v.mass != 1 or v.ahead:
            m.body_ipos[self.torso, 1] -= v.ahead / 1000 * m.body_mass.sum() / m.body_mass[self.torso]  # he faces -y
            m.body_mass[:] *= v.mass
            m.body_inertia[:] *= v.mass
            self.mj.mj_setConst(m, self.mj.MjData(m))
        if any(v.slope):
            g = float(np.linalg.norm(m.opt.gravity))
            x, y = np.sin(np.radians(v.slope))
            m.opt.gravity[:] = (g * x, g * y, -g * math.sqrt(1 - x * x - y * y))
        return m

    def calm(self, model):
        """The same world with a floor that gives way as far and does not swing back: he comes to rest on it at once."""
        if (model.geom_solref[self.pads, 1] == 1).all():
            return model
        m = copy.copy(model)
        m.geom_solref[self.pads, 0] *= m.geom_solref[self.pads, 1]
        m.geom_solref[self.pads, 1] = 1
        return m

    def limp(self, model, which=slice(None)):
        """The same world with the servos off (all, or `which` of SIDS): those joints only rub."""
        m, act, dof = copy.copy(model), self.act[which], self.dadr[which]
        m.actuator_gainprm[act, 0] = 0
        m.actuator_biasprm[act, 1:3] = 0
        m.dof_frictionloss[dof] = LIMP_FRICTION
        m.dof_solimp[dof, :2] = 0.9999  # rubbing holds a joint; by default a loaded one creeps, and he falls over
        return m

    # ---- starting points --------------------------------------------------------------------------------------------

    def place(self, d, joints_rad: np.ndarray, up=None, model=None) -> None:
        """Joints at `joints_rad`, the torso upright (or with `up` = the world's up direction in the torso frame), and
        the lowest part of the body just touching the floor."""
        mj, m = self.mj, self.model if model is None else model
        mj.mj_resetDataKeyframe(m, d, self.home)
        d.qpos[self.qadr] = joints_rad
        if up is not None:
            q = np.zeros(4)
            mj.mju_quatZ2Vec(q, np.asarray(up, float) / np.linalg.norm(up))  # turns z onto up, in the torso frame
            mj.mju_negQuat(d.qpos[3:7], q)
        mj.mj_kinematics(m, d)
        d.qpos[2] -= self._lowest(m, d) - (0.0005 if up is None else 0.0)
        d.ctrl[:] = 0
        d.ctrl[self.act] = joints_rad
        mj.mj_forward(m, d)

    @functools.cached_property
    def centre_mm(self) -> float:
        """How far in front of his torso's middle the model has its weight, standing straight."""
        d = self.mj.MjData(self.model)
        self.mj.mj_resetDataKeyframe(self.model, d, self.home)
        self.mj.mj_forward(self.model, d)
        return round(-1000 * float(d.subtree_com[0][1] - d.qpos[1]), 2)

    @functools.cached_property
    def _hulls(self) -> dict[int, np.ndarray]:
        """The corners of each mesh."""
        m = self.model
        return {i: m.mesh_vert[m.mesh_vertadr[i]:][:m.mesh_vertnum[i]].astype(float) for i in range(m.nmesh)}

    def _lowest(self, m, d) -> float:
        """Height of the lowest point of the robot's colliding parts."""
        low = math.inf
        kinds = self.mj.mjtGeom
        for g in range(m.ngeom):
            if g == self.floor or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            z, R, size, kind = d.geom_xpos[g, 2], d.geom_xmat[g].reshape(3, 3)[2], m.geom_size[g], m.geom_type[g]
            if kind == kinds.mjGEOM_BOX:
                low = min(low, z - np.abs(R * size).sum())
            elif kind == kinds.mjGEOM_CAPSULE:
                low = min(low, z - abs(R[2]) * size[1] - size[0])
            elif kind == kinds.mjGEOM_MESH:
                low = min(low, z + (self._hulls[int(m.geom_dataid[g])] @ R).min())
            else:
                low = min(low, z - m.geom_rbound[g])
        return low

    def soles_off(self, joints_rad: np.ndarray) -> float:
        """Whoever stands on a flat floor has both soles in one plane. How far (m) are their corners from it at most?"""
        mj, m, d = self.mj, self.model, self.mj.MjData(self.model)
        mj.mj_resetDataKeyframe(m, d, self.home)
        d.qpos[self.qadr] = joints_rad
        mj.mj_kinematics(m, d)
        hx, hy, _ = self.sole_half
        flat = np.array([(x, y, 0.0) for x in (-hx, hx) for y in (-hy, hy)])
        soles = [d.site(f"{side}_ankle_roll_site") for side in "lr"]
        corners = np.concatenate([s.xpos + flat @ s.xmat.reshape(3, 3).T for s in soles])
        corners -= corners.mean(0)
        return float(np.abs(corners @ np.linalg.svd(corners)[2][2]).max())

    def _up(self, state: np.ndarray, model) -> np.ndarray:
        """Which way is up in his torso's frame: away from where gravity pulls in that world."""
        turn = np.zeros(9)
        self.mj.mju_quat2Mat(turn, state[self.q0 + 3:self.q0 + 7])
        return turn.reshape(3, 3).T @ -model.opt.gravity / np.linalg.norm(model.opt.gravity)

    def state_of(self, d, model=None) -> np.ndarray:
        out = np.zeros(self.nstate)
        self.mj.mj_getState(self.model if model is None else model, d, out, self._spec)
        return out

    def settle(self, joints_rad: np.ndarray, worlds: list[Variant], models: list, up=None, seconds: float = 0.4) -> np.ndarray:
        """States [world, nstate] after holding a pose for a moment in each world. joints_rad: one pose or one per
        world, as Tony's encoders read it; up: the same for the world's up direction in the torso frame (default:
        standing). He has stood there for long, so the floor does not swing meanwhile."""
        n = len(worlds)
        joints = np.broadcast_to(np.asarray(joints_rad, float), (n, 16))
        ups = [None] * n if up is None else np.broadcast_to(np.asarray(up, float), (n, 3))
        starts = []
        for v, m, q, u in zip(worlds, models, joints, ups):
            d = self.mj.MjData(m)
            self.place(d, q + np.radians(v.offsets), u, m)
            starts.append(self.state_of(d, m))
        end = np.array([max(1, round(seconds / self.dt))])
        calm = {id(m): self.calm(m) for m in models}  # one for every different model: a copy takes its time
        rest = [Program(end, q[None]) for q in joints]
        return self.run(np.array(starts), rest, worlds, [calm[id(m)] for m in models], settle_s=0).end

    def falls(self, joints_rad: np.ndarray, worlds: list[Variant], models: list, rng, seconds: float = 2.0) -> np.ndarray:
        """States after Tony, limp, was knocked over from this pose in a random direction: how he lies on the floor."""
        n = len(worlds)
        states = self.settle(joints_rad, worlds, models, seconds=0.1)
        a, push = rng.uniform(0, 2 * math.pi, n), rng.uniform(3.0, 6.0, n)
        states[:, self.v0 + 3] += push * np.cos(a)  # rad/s about the torso's own level axes
        states[:, self.v0 + 4] += push * np.sin(a)
        end = np.array([1])
        rest = [Program(end, np.zeros((1, 16)))] * n
        return self.run(states, rest, worlds, [self.limp(m) for m in models], settle_s=seconds).end

    # ---- running ----------------------------------------------------------------------------------------------------

    def run(self, starts: np.ndarray, programs: list[Program], worlds: list[Variant], models: list,
            settle_s: float = 1.0, told: np.ndarray | None = None) -> Trace:
        """Play programs[i] from starts[i] in worlds[i] (models[i] = its model), then hold the last pose. told [N, 16]:
        the targets the servos hold on to when it begins. The blocks end where any of the N moves starts a new frame, so
        moves with the same timing run fastest."""
        n = len(programs)
        rows = np.arange(n)
        kmax = max(len(p.ends) for p in programs)
        ends = np.array([np.r_[p.ends, np.full(kmax - len(p.ends), p.ends[-1])] for p in programs])
        off = np.radians([w.offsets for w in worlds])
        goals = np.array([np.r_[p.goals, np.repeat(p.goals[-1:], kmax - len(p.goals), 0)] for p in programs]) + off[:, None]
        last = np.array([len(p.ends) for p in programs]) - 1
        total = int(ends[:, -1].max() + round(settle_s / self.dt))
        state = np.array(starts, dtype=float)
        qcol = self.q0 + self.qadr
        sets_out = lambda at, old, new: np.where(np.abs(new - old) < SAME, new, at)  # noqa: E731  who stays, holds on
        seg, seg_t0, begin = np.zeros(n, int), np.zeros(n, int), state[:, qcol].copy()
        if told is not None:
            begin = sets_out(begin, told + off, goals[:, 0])
        states = np.empty((n, total, state.shape[1]), np.float32)  # enough to judge by; `state` goes on exactly
        sensors, step = np.empty((n, total, self.model.nsensordata), np.float32), 0
        ctrl_size = self.model.nu
        while step < total:
            end = ends[rows, seg]
            left = np.where(end > step, end - step, total)
            block = int(min(left.min(), total - step))
            lasts = np.maximum(end - seg_t0, 1)
            f = (step + 1 + np.arange(block)[None] - seg_t0[:, None]) / lasts[:, None]
            goal = goals[rows, seg]
            ctrl = np.zeros((n, block, ctrl_size))
            ctrl[:, :, self.act] = begin[:, None] + (goal - begin)[:, None] * np.minimum(f, 1.0)[..., None]
            with self._turn:  # block by block, so a short question does not wait for a long one
                s, z = self._pool.rollout(models, self._data, state, ctrl, nstep=block)
            states[:, step:step + block], sensors[:, step:step + block], state = s, z, s[:, -1].copy()
            step += block
            nxt = (end <= step) & (seg < last)
            seg[nxt] += 1
            seg_t0[nxt] = step
            begin[nxt] = sets_out(state[nxt][:, qcol], goals[nxt, seg[nxt] - 1], goals[nxt, seg[nxt]])
        return Trace(self, programs, worlds, np.array(starts, dtype=float), states, sensors, goals[rows, last], state)

    def steer(self, starts: np.ndarray, steps: list, worlds: list[Variant], models: list, frame_s: float = 0.05,
              most_s: float = 30.0, settle_s: float = 1.0, seed: int | None = None,
              before: Trace | None = None) -> Trace:
        """Closed loop, as tonyd runs a gait: every frame steps[i](senses, dt) looks at the balance sensor of its own
        world (feel.py) and gives the joint angles (radians [16]) for the next one, or None when it is done. With a
        seed every sensor is also a little off, each in its own way. `before`: what led to `starts`; the sensors have
        felt that too, and what they believe after a jolt is not quite true."""
        from .feel import IMU_S, LATE_S, Feeler

        n, end = len(steps), np.array([round(frame_s / self.dt)])
        rng = None if seed is None else np.random.default_rng(seed)
        state, told, busy, blocks = np.array(starts, dtype=float), None, [True] * n, []
        goals = [[] for _ in range(n)]
        first, past = state, np.empty((n, 0, self.model.nsensordata))
        if before is not None:
            first, past, told = before.starts, before.sensors, np.array([p.goals[-1] for p in before.programs])
        feel = [Feeler(self._up(s, m), rng) for s, m in zip(first, models)]
        samples = 0  # so many readings they have had
        while any(busy) and len(blocks) * end[0] * self.dt < most_s:
            known = past.shape[1] + len(blocks) * end[0] - round(LATE_S / self.dt)  # steps
            while (at := round(samples * IMU_S / self.dt)) < known:
                k, j = divmod(at - past.shape[1], end[0])
                seen = (past[:, at] if k < 0 else blocks[k].sensors[:, j]).astype(float)
                for i in np.flatnonzero(busy):
                    feel[i].read(seen[i, self.sensor["acc"]], seen[i, self.sensor["gyro"]])
                samples += 1
            for i in np.flatnonzero(busy):
                got = steps[i](feel[i], end[0] * self.dt)
                busy[i] = got is not None
                if got is not None:
                    goals[i].append(got)
            frame = [Program(end, g[-1][None]) for g in goals]
            blocks.append(self.run(state, frame, worlds, models, settle_s=0, told=told))
            state, told = blocks[-1].end, np.array([g[-1] for g in goals])
        blocks.append(self.run(state, frame, worlds, models, settle_s, told=told))
        programs = [Program(end[0] * np.arange(1, len(g) + 1), np.array(g)) for g in goals]
        return Trace(self, programs, worlds, np.array(starts, dtype=float), np.concatenate([b.state for b in blocks], 1),
                     np.concatenate([b.sensors for b in blocks], 1), blocks[-1].final_goal, blocks[-1].end)


class Trace:
    """What happened in every world, step by step, and the numbers the gate judges (arrays over the N runs)."""

    def __init__(self, physics: Physics, programs, worlds, starts, state, sensors, final_goal, end) -> None:
        self.p, self.programs, self.worlds, self.starts = physics, programs, worlds, starts
        self.state, self.sensors, self.final_goal, self.end = state, sensors, final_goal, end
        self.finite = np.isfinite(state).all((1, 2))
        self.models: list = []  # sim.World fills these in: the model of each run, body parts that overlapped at the
        self.overlaps: list[dict[str, float]] = [{}] * len(programs)  # start, and which of them the move pressed
        self.pressed: list[set[str]] = [set()] * len(programs)  # clearly deeper

    def then(self, more: Trace) -> Trace:
        """This and what came after it, as one."""
        n = self.state.shape[1]
        programs = [Program(np.r_[a.ends, n + b.ends], np.r_[a.goals, b.goals], a.keys + [len(a.ends) + k for k in b.keys])
                    for a, b in zip(self.programs, more.programs)]
        return Trace(self.p, programs, self.worlds, self.starts, np.concatenate([self.state, more.state], 1),
                     np.concatenate([self.sensors, more.sensors], 1), more.final_goal, more.end)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.sensors[:, :, self.p.sensor[name]]

    @property
    def qpos(self) -> np.ndarray:
        return self.state[:, :, self.p.q0:self.p.v0]

    @property
    def joints(self) -> np.ndarray:
        """Radians [run, step, 16] as our own encoders would read them (the world's zero offsets taken out)."""
        return self.state[:, :, self.p.q0 + self.p.qadr] - np.radians([w.offsets for w in self.worlds])[:, None]

    @property
    def tilt(self) -> np.ndarray:
        return np.degrees(np.arccos(np.clip(self["up"][..., 2], -1, 1)))

    def feet(self) -> np.ndarray:
        """[run, step, 2] is the left / right foot on the floor."""
        return np.concatenate([self["l_foot"], self["r_foot"]], -1) > 0

    def yaw(self) -> np.ndarray:
        """Degrees turned since the start, + = left [run, step]."""
        w, x, y, z = np.moveaxis(self.qpos[..., 3:7], -1, 0)
        a = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)), axis=1)
        return np.degrees(a - a[:, :1])

    def margin(self, every: int = 4) -> np.ndarray:
        """Smallest distance (m) from the centre of mass to the edge of the support area, + = inside [run]."""
        s = slice(None, None, every)
        soles = np.concatenate([self["l_sole"], self["r_sole"]], -1) > 0
        feet, com, pts, on = soles[:, s], self["com"][:, s, :2], [], []
        hx, hy, _ = self.p.sole_half
        for k, side in enumerate("lr"):
            c, x, y = self[f"{side}_pos"][:, s, :2], self[f"{side}_x"][:, s, :2], self[f"{side}_y"][:, s, :2]
            for sx, sy in ((hx, hy), (hx, -hy), (-hx, hy), (-hx, -hy)):
                pts.append(c + sx * x + sy * y)
                on.append(feet[..., k])
        reach = np.where(np.stack(on, 2)[..., None], np.stack(pts, 2) @ MARGIN_DIRS, -np.inf).max(2)
        gap = (reach - com @ MARGIN_DIRS).min(-1)
        return np.where(np.isfinite(gap), gap, np.inf).min(1)

    @property
    def up(self) -> np.ndarray:
        """Which way is up in board axes [run, step, 3]: what the IMU reads at rest (standing = (-1, 0, 0))."""
        w, x, y, z = np.moveaxis(self.qpos[..., 3:7], -1, 0)
        return np.stack([-(1 - 2 * (x * x + y * y)), -2 * (x * z - w * y), 2 * (y * z + w * x)], -1)

    def presses(self) -> np.ndarray:
        """Is he pressing one part of himself against another? [run, step]"""
        return np.linalg.norm(self["self"][..., 1:], axis=-1) > TOUCH_N

    def lag(self) -> np.ndarray:
        """Largest distance (degrees) of a joint from its target when a keyframe ends [run]."""
        out, q = np.zeros(len(self.programs)), self.joints
        for i, p in enumerate(self.programs):
            if p.keys:
                out[i] = np.degrees(np.abs(q[i, p.ends[p.keys] - 1] - p.goals[p.keys])).max()
        return out

    def drop(self, over_s: float = 0.02) -> np.ndarray:
        """How fast his centre of mass came down at most (m/s) [run]. A fall from standing: about 1."""
        z, k = self["com"][..., 2], max(1, round(over_s / self.p.dt))
        return np.maximum((z[:, :-k] - z[:, k:]).max(1) / (k * self.p.dt), 0.0) if z.shape[1] > k else np.zeros(len(z))

    def _braced(self, full: np.ndarray) -> np.ndarray:
        """Servos at their limit from the beginning, before the move has asked them for anything [run, step, 16]. His
        soles stick to the floor where he happened to stand, a degree or two off, and his hips press them against each
        other as he takes up the stand. That is how he stands, not what the move does."""
        step, first = np.arange(full.shape[1])[:, None], self.joints[:, 0]
        yet = np.empty_like(full)
        for i, q in enumerate(self.programs):
            asks = np.abs(q.goals - q.goals[0]) > ASKS
            asks[0] = np.abs(q.goals[0] - first[i]) > OFF
            begins = np.where(asks.any(0), np.r_[0, q.ends][asks.argmax(0)], len(step))
            yet[i] = step < begins
        return np.logical_and.accumulate(yet & (full | (step * self.p.dt < AT_ONCE_S)), 1)

    def measures(self) -> dict[str, np.ndarray]:
        """What the gate judges (gate.checks), for every run at once."""
        p, dt = self.p, self.p.dt
        tilt, feet = self.tilt, self.feet()
        limit = p.torque_limit * np.array([w.strength for w in self.worlds])[:, None, None]
        full = np.abs(self["force"]) >= FORCE_FULL * limit
        full = (full & ~self._braced(full)).any(-1)
        count = np.cumsum(full, 1)
        in_a_row = count - np.maximum.accumulate(np.where(full, 0, count), 1)
        other = self["floor_any"][..., 0] - self["l_foot"][..., 0] - self["r_foot"][..., 0]
        moved = self["com"][:, -1, :2] - self["com"][:, 0, :2]
        end = self.end
        return {
            "finite": self.finite, "max_tilt_deg": tilt.max(1), "end_tilt_deg": tilt[:, -1],
            "ground_contacts": (other > 0).any(1), "end_ground_contacts": other[:, -1] > 0,
            "self_collisions": self.presses().any(1),
            "torque_saturation_s": in_a_row.max(1) * dt, "airborne_s": (~feet.any(-1)).sum(1) * dt,
            "feet_on_ground_at_end": feet[:, -1].sum(-1),
            "end_tracking_error_deg": np.degrees(np.abs(end[:, p.q0 + p.qadr] - self.final_goal)).max(1),
            "displacement_m": np.linalg.norm(moved, axis=1), "forward_m": -moved[:, 1], "left_m": moved[:, 0],
            "yaw_deg": self.yaw()[:, -1], "end_speed_m_s": np.linalg.norm(end[:, p.v0:p.v0 + 3], axis=1),
            "drop_m_s": self.drop(),
            "peak_joint_speed_dps": np.degrees(np.abs(self.state[:, :, p.v0 + p.dadr])).max((1, 2)),
            "min_support_margin_mm": self.margin() * 1000, "keyframe_lag_deg": self.lag(),
        }
