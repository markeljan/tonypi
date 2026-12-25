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

    mj, m = P.mj, P.model
    d = mj.MjData(m)
    P.place(d, np.zeros(16))
    for _ in range(round(0.4 / P.dt)):
        mj.mj_step(m, d)
    tilt, old, step = [], np.full(16, np.inf), 0
    for end, goal in zip(program.ends, program.goals):
        first, lasts = step, end - step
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


def test_his_weight_further_in_front():
    """All of him together, not only the torso, and nothing else changes. He faces -y."""
    import mujoco as mj

    from tonypi.lab.physics import Variant

    middle = []
    for ahead in (0.0, 15.0):
        m = P.variant(Variant(ahead=ahead, mass=1.1))
        P.place(d := mj.MjData(m), np.zeros(16), model=m)
        middle.append(1000 * d.subtree_com[0])
    assert np.allclose(middle[1] - middle[0], [0, -15, 0], atol=0.01)


def test_on_a_carpet_he_sinks_in_and_tips_further_when_his_weight_moves():
    """On his carpet the balance sensor turned three times as far as the joints when he straightened up (2026-12-22)."""
    import mujoco as mj

    from tonypi.lab.joints import JOINTS
    from tonypi.lab.physics import SIDS, Variant
    from tonypi.motion import gait
    from tonypi.motion.body_model import PAD

    def stands(soft, back):  # `back` degrees in both ankles and hips: his weight moves back, the soles stay flat
        world, pose, d = Variant(stiffness=2.7, soft=soft), gait.stand(), mj.MjData(P.model)
        for side in ("left", "right"):
            pose[f"{side}_ankle_pitch"] += back
            pose[f"{side}_hip_pitch"] -= back
        ends = P.settle(np.radians([pose[JOINTS[s].name] for s in SIDS]), [world], [P.variant(world)], seconds=2.0)
        mj.mj_setState(P.model, d, ends[0], P._spec)
        mj.mj_kinematics(P.model, d)
        up = d.xmat[P.torso][6:9]
        return math.degrees(math.atan2(up[1], up[2])), 1000 * (PAD - d.geom_xpos[P.pads[:, 0], 2].mean())

    board, carpet = ([stands(soft, back) for back in (-4, 4)] for soft in (0, 0.9))
    assert carpet[0][0] - carpet[1][0] > 2.5 * (board[0][0] - board[1][0]) > 0
    assert [deep for _, deep in carpet] == pytest.approx([0.9, 0.9], abs=0.05)


def test_a_carpet_holds_his_feet_and_he_swings_on_it():
    """After a big move on his carpet he swung on for a second, and while he stood he stayed where he was (2026-12-24)."""
    from tonypi.lab.physics import Program, Variant

    def stands(worlds, seconds, push=0.0):
        models = [P.variant(w) for w in worlds]
        start = P.settle(np.zeros(16), worlds, models, seconds=1.5)
        start[:, P.v0 + 3] += push  # rad/s, about the axis from his left to his right
        return P.run(start, [Program(np.array([1]), np.zeros((1, 16)))] * len(worlds), worlds, models, settle_s=seconds)

    downhill = stands([Variant(stiffness=2.3, soft=0.9, slope=(0, 4))], 4.0)
    assert 1000 * np.hypot(*(downhill.qpos[0, -1, :2] - downhill.qpos[0, 0, :2])) < 0.5  # mm: it was a mm a second
    pushed = stands([Variant(stiffness=2.3, soft=0.9, damping=d) for d in (0.2, 1.0)], 1.5, push=0.2)["acc"][..., 1]
    later = np.abs(pushed - pushed[:, -20:].mean(1, keepdims=True))[:, round(0.6 / P.dt):round(0.9 / P.dt)].max(1)
    assert later[0] > 5 * later[1]


def test_his_feet_twist_in_a_carpet_and_not_on_a_board():
    from tonypi.lab.physics import Variant

    board, short, deep = (P.variant(Variant(soft=soft)).jnt_stiffness[P.twists] for soft in (0, 0.4, 0.9))
    assert (board > 5 * short).all() and short == pytest.approx(deep * 0.9 / 0.4)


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


def test_whoever_steers_him_begins_with_what_his_sensor_felt_before():
    from tonypi.lab.physics import Program, Variant
    from tonypi.motion.balance import felt

    worlds = [Variant(stiffness=2.7)]
    models = [P.variant(w) for w in worlds]
    start = P.settle(np.zeros(16), worlds, models)
    bent = np.zeros(16)
    bent[[1, 9]] = math.radians(10)  # both ankles: he tips back
    bow = P.run(start, [Program(np.array([50, 100]), np.stack([bent, bent]))], worlds, models, settle_s=0)

    def first_look(before):
        said = []

        def hold(senses, dt):
            said.append((senses.t, felt(senses)))
            return bent if len(said) < 2 else None

        P.steer(bow.end, [hold], worlds, models, before=before)
        return said[0]

    (t0, plain), (t1, after) = first_look(None), first_look(bow)
    true = np.degrees(np.arctan2(-bow["up"][0, -1, 1], bow["up"][0, -1, 2]))
    assert t0 is None and 100 * P.dt - 0.04 < t1 <= 100 * P.dt
    assert plain[0] == pytest.approx(true, abs=0.2) and 0.02 < abs(after[0] - true) < 6  # it believes nearly that
    assert plain[2] == 0 and after[2] != 0  # and it knows how fast he tips


def test_while_he_is_steered_he_feels_what_his_real_sensor_would_say():
    """The pitch gyro in steps, the up of gravity and not of the floor, a board that sits a little crooked."""
    from tonypi.hal.proto import GYRO_STEP
    from tonypi.lab.physics import Variant
    from tonypi.motion.balance import felt

    worlds = [Variant(stiffness=2.7), Variant(stiffness=2.7, slope=(0.0, 3.0))]  # level, and downhill to his back
    models = [P.variant(w) for w in worlds]
    start = P.settle(np.zeros(16), worlds, models)

    def rock(said: list):
        """He bends at both ankles, back and forth: his balance sensor is asked 20 times a second."""
        def step(senses, dt):
            said.append((*felt(senses), senses.gyro_raw[1], senses.heading))
            q = np.zeros(16)
            q[[1, 9]] = math.radians(6) * math.sin(len(said) * dt * 5)
            return q if len(said) < 50 else None
        return step

    for seed in (None, 4):
        said = [[], []]
        trace = P.steer(start, [rock(s) for s in said], worlds, models, seed=seed)
        level, hill = (np.array(s) for s in said)
        assert (np.abs(level[:, 4] / GYRO_STEP[1] - np.round(level[:, 4] / GYRO_STEP[1])) < 1e-6).all()
        assert len(set(level[:, 4])) > 2  # it moves, and says so in a few big steps
        true = np.degrees(np.arctan2(-trace["up"][0, :, 1], trace["up"][0, :, 2]))  # + = forward: he faces -y
        now = true[[min(k * 12, len(true) - 1) for k in range(len(level))]]
        off = level[10:, 0] - now[10:]  # his chest swings to and fro, and the accelerometer feels that as well
        assert abs(off - off.mean()).max() < 5 < 1.2 * np.ptp(now) and abs(off.mean()) < (2 if seed is None else 4)
        assert np.mean(hill[10:, 0] - level[10:, 0]) == pytest.approx(-3, abs=1.5 if seed is None else 4)
