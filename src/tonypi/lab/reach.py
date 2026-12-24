"""Joint angles for "torso 3 cm lower", "left foot 2 cm up", "right hand 10 cm forward": moves are found and described
much more easily by where the body goes than by 16 angles (inverse kinematics, damped least squares on the model).
"""

from __future__ import annotations

import numpy as np

from .joints import JOINTS
from .physics import SIDS, Physics

ROW = {s: k for k, s in enumerate(SIDS)}
LEG = {"left": [5, 4, 3, 2, 1], "right": [13, 12, 11, 10, 9]}  # hip roll, hip pitch, knee, ankle pitch, ankle roll
ARM = {"left": [8, 7, 6], "right": [16, 15, 14]}  # shoulder pitch, shoulder roll, elbow
BEND = np.array([0, -8, 16, -8, 0.0])  # a straight knee cannot tell which way to bend
ROT_M = 0.08  # one radian of a tilted sole counts like this many metres of a misplaced one


class Reach:
    """Not safe to share between threads."""

    def __init__(self, physics: Physics) -> None:
        self.p, self.mj, self.m = physics, physics.mj, physics.model
        self.d = self.mj.MjData(self.m)
        obj = self.mj.mjtObj
        self.site = {s: self.mj.mj_name2id(self.m, obj.mjOBJ_SITE, f"{s[0]}_ankle_roll_site") for s in LEG}
        self.hand = {s: self.mj.mj_name2id(self.m, obj.mjOBJ_BODY, f"{s[0]}_gripper") for s in ARM}
        self.lo, self.hi = np.array([physics.model.jnt_range[physics.model.actuator_trnid[a, 0]] for a in physics.act]).T

    def _place(self, q: np.ndarray) -> None:
        self.d.qpos[:] = 0
        self.d.qpos[3] = 1  # the torso stays at the origin, upright: everything is seen from it
        self.d.qpos[self.p.qadr] = q
        self.mj.mj_kinematics(self.m, self.d)
        self.mj.mj_comPos(self.m, self.d)

    def _solve(self, q: np.ndarray, ids: list[int], body, pos: np.ndarray, rot: np.ndarray | None, rounds: int = 25) -> np.ndarray:
        """Angles of these joints that bring a foot (rot: also how it is turned) or a hand to a place."""
        cols = [ROW[s] for s in ids]
        dofs = self.p.dadr[cols]
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(rounds):
            self._place(q)
            if rot is None:
                err, J = pos - self.d.xpos[body], jp
                self.mj.mj_jacBody(self.m, self.d, jp, None, body)
                J = jp[:, dofs]
            else:
                R = self.d.site_xmat[body].reshape(3, 3)
                turn = 0.5 * sum(np.cross(R[:, k], rot[:, k]) for k in range(3))
                turn[2] = 0  # he has no joint that turns a foot
                err = np.r_[pos - self.d.site_xpos[body], ROT_M * turn]
                self.mj.mj_jacSite(self.m, self.d, jp, jr, body)
                jr[2] = 0
                J = np.r_[jp[:, dofs], ROT_M * jr[:, dofs]]
            if np.abs(err).max() < 2e-4:
                break
            step = np.linalg.solve(J.T @ J + 1e-5 * np.eye(len(ids)), J.T @ err)
            q[cols] = np.clip(q[cols] + np.clip(step, -0.3, 0.3), self.lo[cols], self.hi[cols])
        return q

    def ends(self, joints_deg: np.ndarray) -> np.ndarray:
        """Where his left and right hand and his left and right foot are, seen from the torso, in metres [4, 3]."""
        self._place(np.radians(np.asarray(joints_deg, float)))
        return np.array([self.d.xpos[self.hand[s]] for s in ARM] + [self.d.site_xpos[self.site[s]] for s in LEG])

    def move(self, joints_deg: np.ndarray, torso=None, feet: dict | None = None, hands: dict | None = None) -> np.ndarray:
        """New joint angles (degrees, SIDS order). torso: (left, forward, up in cm, lean left, lean forward in degrees)
        while the feet stay where they are; feet, hands: {"left": (left, forward, up in cm)} seen from the torso."""
        q = np.radians(np.asarray(joints_deg, float))
        self._place(q)
        hand0 = {s: self.d.xpos[self.hand[s]].copy() for s in ARM}
        foot0 = {s: (self.d.site_xpos[i].copy(), self.d.site_xmat[i].reshape(3, 3).copy()) for s, i in self.site.items()}
        shift, R = np.zeros(3), np.eye(3)
        if torso is not None:
            left, fwd, up, roll, pitch = torso
            shift = np.array([left, -fwd, up]) / 100
            a, b = np.radians([pitch, roll])  # he faces -y: leaning forward turns him about +x, to the left about +y
            R = (np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
                 @ np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]))
        for side, ids in LEG.items():
            step = (feet or {}).get(side)
            if torso is None and step is None:
                continue
            pos, rot = foot0[side]
            if step is not None:
                pos = pos + np.array([step[0], -step[1], step[2]]) / 100
            cols = [ROW[s] for s in ids]
            if abs(q[cols[2]]) < np.radians(10):
                q[cols] += np.radians(BEND)
            q = self._solve(q, ids, self.site[side], R.T @ (pos - shift), R.T @ rot)
        for side, step in (hands or {}).items():
            q = self._solve(q, ARM[side], self.hand[side], hand0[side] + np.array([step[0], -step[1], step[2]]) / 100, None)
        return np.degrees(q)


MIRROR = np.array([ROW[JOINTS[s].mirror_sid] for s in SIDS])
MIRROR_SIGN = np.array([JOINTS[s].mirror_sign for s in SIDS])


def mirrored(angles: np.ndarray) -> np.ndarray:
    """Left and right swapped, angles [..., 16] in SIDS order."""
    return angles[..., MIRROR] * MIRROR_SIGN
