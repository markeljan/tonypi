"""lab.physics: many timed servo moves in parallel must give the same numbers as stepping MuJoCo by hand."""

import math

import numpy as np
import pytest

from tonypi.lab.calibration import Calibration
from tonypi.lab.moves import compile_move


def _physics():
    try:
        from tonypi.lab.physics import Physics
        from tonypi.lab.sim import model_path

        return Physics(model_path(), threads=2)
    except (ImportError, FileNotFoundError, ValueError):
        return None


P = _physics()
pytestmark = pytest.mark.skipif(P is None, reason="MuJoCo or the PAB47 model is not installed")
HOME = {s: 0.0 for s in range(1, 17)}
SQUAT = {"name": "squat", "keyframes": [
    {"ms": 900, "pose": {"left_hip_pitch": -20, "left_knee": 40, "left_ankle_pitch": -20}, "hold_ms": 200}],
    "symmetric": True, "return_to_start": True}
ARM = {"name": "arm", "keyframes": [{"ms": 700, "pose": {"left_shoulder_pitch": -120}, "ease": "linear"}]}
TIP = {"name": "tip", "keyframes": [{"ms": 400, "pose": {"left_ankle_pitch": 35, "right_ankle_pitch": 35}}]}


def _program(move):
    from tonypi.lab.physics import Program

    return Program.of(compile_move(move, Calibration(), HOME)["frames_deg"], P.dt)


def _by_hand(program, settle_s=0.5):
    """The same servo model written the slow, obvious way."""
    from tonypi.lab.physics import SAME
    from tonypi.motion.library import ARRIVE, STREAM_MS

    mj, m = P.mj, P.model
    d = mj.MjData(m)
    P.place(d, np.zeros(16))
    for _ in range(round(0.4 / P.dt)):
        mj.mj_step(m, d)
    tilt, old, step = [], np.full(16, np.inf), 0
    for end, goal in zip(program.ends, program.goals):
        first, lasts = step, (end - step) * (ARRIVE if (end - step) * P.dt * 1000 <= STREAM_MS else 1)
        begin = [new if abs(new - was) < SAME else at for new, was, at in zip(goal, old, d.qpos[P.qadr])]
        old = goal
        while step < end:
            d.ctrl[P.act] = begin + (goal - begin) * min(1, (step + 1 - first) / lasts)
            mj.mj_step(m, d)
            tilt.append(math.degrees(math.acos(min(1, d.xmat[P.torso, 8]))))
            step += 1
    for _ in range(round(settle_s / P.dt)):
        mj.mj_step(m, d)
    return max(tilt), d.qpos.copy()


def test_batch_matches_stepping_by_hand():
    from tonypi.lab.physics import Variant

    programs = [_program(SQUAT), _program(ARM), _program(SQUAT)]
    worlds, models = [Variant()] * 3, [P.model] * 3
    trace = P.run(P.settle(np.zeros(16), worlds, models), programs, worlds, models, settle_s=0.5)
    for i, program in enumerate(programs[:2]):
        tilt, qpos = _by_hand(program)
        upto = trace.tilt[i, :program.ends[-1]].max()
        assert abs(upto - tilt) < 0.1
    assert np.allclose(trace.qpos[0], trace.qpos[2], atol=1e-6)  # neighbours do not disturb each other
    end = trace.qpos[1, programs[1].ends[-1] + round(0.5 / P.dt) - 1]
    assert np.allclose(end[7:], _by_hand(programs[1])[1][7:], atol=0.01)


def test_measures_see_a_fall_and_worlds_differ():
    from tonypi.lab.physics import Variant

    worlds = [Variant(), Variant(offsets=(0.0,) * 1 + (4.0,) + (0.0,) * 14), Variant(friction=0.5, mass=1.1, strength=0.8, slope=(2.0, -2.0))]
    models = [P.variant(w) for w in worlds]
    starts = P.settle(np.zeros(16), worlds, models)
    good = P.run(starts, [_program(SQUAT)] * 3, worlds, models)
    m = good.measures()
    assert not m["ground_contacts"].any() and not m["self_collisions"].any() and (m["end_tilt_deg"] < 12).all()
    assert (m["feet_on_ground_at_end"] == 2).all() and (good.margin() > 0).all()
    assert m["max_tilt_deg"][0] != pytest.approx(m["max_tilt_deg"][1], abs=0.2)
    bad = P.run(starts, [_program(TIP)] * 3, worlds, models).measures()
    assert bad["ground_contacts"].any() and bad["max_tilt_deg"].max() > 45  # toes down on both feet: he goes over


def test_lying_starts_rest_on_the_floor():
    from tonypi.lab.physics import Variant

    for up, face in (((0, 1, 0), "down"), ((0, -1, 0), "up"), ((1, 0, 0), "side")):  # torso frame: he faces -y
        s = P.settle(np.zeros(16), [Variant()], [P.model], up=up, seconds=0.6)[0]
        d = P.mj.MjData(P.model)
        P.mj.mj_setState(P.model, d, s, P._spec)
        P.mj.mj_forward(P.model, d)
        assert -0.01 < P._lowest(P.model, d) < 0.01, face
        assert abs(d.xmat[P.torso, 8]) < 0.35, face  # the torso lies flat


def test_falls_end_lying_and_the_imu_direction_tells_how():
    from tonypi.lab.physics import Program
    from tonypi.lab.worlds import sample

    worlds = sample(24, seed=3)
    models = [P.variant(w) for w in worlds]
    down = P.falls(np.zeros(16), worlds, models, np.random.default_rng(0))
    still = P.run(down, [Program(np.array([1]), np.zeros((1, 16)))] * 24, worlds, [P.limp(m) for m in models], settle_s=0.05)
    assert (still.tilt[:, -1] > 60).all()
    up = still.up[:, -1]
    assert np.allclose(np.linalg.norm(up, axis=1), 1) and (up[:, 2] > 0.4).any() and (up[:, 2] < -0.4).any()
    acc = np.stack([-still["acc"][:, -1, 2], -still["acc"][:, -1, 0], still["acc"][:, -1, 1]], 1) / 9.81
    calm = np.abs(np.linalg.norm(acc, axis=1) - 1) < 0.05  # at rest the accelerometer reads the same direction
    assert calm.sum() > 12 and np.allclose(acc[calm], up[calm], atol=0.15)
