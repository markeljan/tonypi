"""The corrected body model and the choice of get-up after a fall."""

import json
import math

import numpy as np
import pytest

from tonypi.motion import body_model
from tonypi.motion.library import ORIGINAL_DIR
from tonypi.motion.recovery import TRIES, lying, posture, recovery

STAND, FRONT, BACK = (-1, 0, 0), (0, 0, 1), (0, 0, -1)


def _path():
    try:
        import mujoco  # noqa: F401

        from tonypi.lab.sim import model_path

        return model_path() if model_path().is_file() else None
    except (ImportError, FileNotFoundError):
        return None


PATH = _path()
needs_model = pytest.mark.skipif(PATH is None, reason="MuJoCo or the PAB47 model is not installed")


def test_ranges_are_mirrored():
    for part in ("hip_roll", "elbow", "shoulder_roll"):
        (lo, hi), right = body_model.range_deg(f"l_{part}"), body_model.range_deg(f"r_{part}")
        assert right == (-hi, -lo)
    assert body_model.range_deg("l_knee") == body_model.range_deg("r_knee")
    assert body_model.range_deg("head_pan") is None and body_model.range_deg("l_gripper") is None


def _original(name):
    """Hiwonder's move as [(ms, degrees in servo order)]."""
    from tonypi.lab.calibration import Calibration

    cal, rows = Calibration(), json.loads((ORIGINAL_DIR / f"{name}.json").read_text())["frames"]
    return [(f["ms"], [cal.to_deg(s, f["pos"][str(s)]) for s in range(1, 17)]) for f in rows]


def test_the_ranges_hold_whatever_hiwonders_moves_command():
    from tonypi.lab.joints import JOINTS

    for path in ORIGINAL_DIR.glob("*.json"):
        for _, pose in _original(path.stem):
            for joint, deg in zip(JOINTS.values(), pose):
                lo, hi = body_model.range_deg(joint.sim)
                assert lo - 0.1 <= deg <= hi + 0.1, (path.stem, joint.name)


@needs_model
def test_what_the_corrections_change():
    import mujoco as mj

    model = body_model.load_model(PATH)
    data = mj.MjData(model)
    for name in ("l_hip_pitch", "r_knee", "l_ankle_roll", "r_ankle_roll"):
        assert np.degrees(model.joint(name).range) == pytest.approx(body_model.range_deg(name))
        assert np.degrees(model.actuator(name).ctrlrange) == pytest.approx(body_model.range_deg(name))
    assert model.body_mass.sum() == pytest.approx(1.8 - 2 * 0.057, abs=0.01)  # no gripper servos
    mj.mj_resetDataKeyframe(model, data, model.key("home").id)
    mj.mj_forward(model, data)
    assert abs(data.subtree_com[model.body("torso").id][0]) < 0.001  # m; the battery is in the middle

    def corners(side):
        """Of the sole in mm from the axis of the ankle: outward and forward."""
        sole, foot = model.geom(f"{side}_ankle_roll_sole"), data.body(f"{side}_ankle_roll")
        at, out = 1000 * (data.geom_xpos[sole.id] - foot.xpos), 1 if side == "l" else -1
        wide, long = 1000 * sole.size[0], 1000 * sole.size[1]
        return [(out * at[0] + a * wide, -at[1] + b * long) for a in (-1, 1) for b in (-1, 1)]

    s = body_model.SOLE
    for side in "lr":
        assert corners(side) == [pytest.approx(c, abs=0.1) for c in (
            (-s["in"], -s["back"]), (-s["in"], s["front"]), (s["out"], -s["back"]), (s["out"], s["front"]))]
        servo = model.geom(f"{side}_foot_servo")  # it rolls with the foot and weighs what it weighed
        assert servo.bodyid[0] == model.body(f"{side}_ankle_roll").id and not servo.contype[0]


@needs_model
def test_he_stands_with_his_weight_over_the_middle_of_his_soles():
    import mujoco as mj

    from tonypi.lab.joints import JOINTS
    from tonypi.motion import gait

    model = body_model.load_model(PATH)
    data, sole = mj.MjData(model), body_model.SOLE

    def ahead(pose):
        """Of the middle of his soles in mm, with flat soles."""
        mj.mj_resetData(model, data)
        for joint in JOINTS.values():
            data.joint(joint.sim).qpos[0] = math.radians(pose[joint.sid])
        mj.mj_forward(model, data)
        foot = data.body("l_ankle_roll")
        at = foot.xmat.reshape(3, 3).T @ (data.subtree_com[1] - foot.xpos)
        return -1000 * at[1] - (sole["front"] - sole["back"]) / 2

    assert abs(ahead({j.sid: gait.stand()[j.name] for j in JOINTS.values()})) < 3
    hiwonder = dict(zip(range(1, 17), _original("stand")[-1][1]))
    assert abs(ahead(hiwonder)) < 4  # they had it there, too; with the CAD's weight it was 13 mm behind


@needs_model
@pytest.mark.parametrize("name,up", [("stand_up_front", "face_down"), ("stand_up_back", "on_back")])
def test_hiwonders_get_ups_work_as_on_the_real_tony(name, up):
    """They got the real Tony up in 21 of 22 tries. With the pinned model and its zeros the second one never did."""
    from tonypi.lab.physics import LYING, SIDS, Physics, Program, Variant

    p, world = Physics(PATH, threads=1), Variant(stiffness=2.7, strength=0.95)
    frames = [{"ms": ms, "pose": dict(zip(SIDS, pose))} for ms, pose in _original(name) + _original("stand_slow")]
    model = p.variant(world)
    lies = p.settle(np.radians(_original("stand")[-1][1]), [world], [model], up=LYING[up], seconds=0.8)
    trace = p.run(lies, [Program.of(frames, p.dt)], [world], [model])
    assert trace.tilt[0, 0] > 70 and trace.tilt[0, -1] < 10


@needs_model
def test_outlines_touch_only_the_floor():
    model = body_model.load_model(PATH)
    outlines = [g for g in range(model.ngeom) if model.geom(g).name.endswith("_outline")]
    floor = model.geom("floor").id
    assert len(outlines) >= 14
    for g in range(model.ngeom):
        for o in outlines:
            touches = (model.geom_contype[g] & model.geom_conaffinity[o]
                       or model.geom_contype[o] & model.geom_conaffinity[g])
            assert bool(touches) == (g == floor)


@pytest.mark.parametrize("up,side", [
    (STAND, "upright"), (FRONT, "front"), (BACK, "back"), ((0, 1, 0), "left"), ((0, -1, 0), "right"),
    ((1, 0, 0.1), "head"), ((-0.9, 0, 0.3), "upright"), ((0, 0.8, 0.6), "front"), ((-0.3, 0.2, -0.9), "back")])
def test_which_way_he_lies(up, side):
    assert lying({"up": up}) == side
    assert lying({"acc": [0.97 * v for v in up]}) == side  # the accelerometer alone is enough


def test_the_get_up_fits_the_side():
    assert recovery({"up": FRONT, "attempt": 0}) == ["get_up_front"]
    assert recovery({"up": BACK, "attempt": 0}) == ["get_up_back"]
    assert recovery({"up": BACK, "attempt": 1}) == ["get_up_back"]


def test_on_his_side_the_second_try_is_the_other_get_up():
    tries = [recovery({"up": (0, 0.98, 0.2), "attempt": n}) for n in range(3)]
    assert tries == [["get_up_front"], ["get_up_back"], ["get_up_front"]]


@pytest.mark.parametrize("state", [
    {"up": STAND, "attempt": 0}, {"attempt": 0}, {"acc": (0, 0, 0), "attempt": 0},
    {"acc": (math.nan, 0, 1), "attempt": 0}, {"up": FRONT, "attempt": TRIES}])
def test_no_move_when_up_blind_or_out_of_tries(state):
    assert recovery(state) is None


def _pose(*left, right=None):
    names = ("hip_pitch", "knee", "ankle_pitch", "hip_roll", "ankle_roll")
    legs = {"left": left, "right": right or left}
    return {f"{side}_{n}": v for side, leg in legs.items() for n, v in zip(names, (*leg, 0, 0))}


@pytest.mark.parametrize("joints,up,now", [
    (_pose(-13.4, 45.8, -32.4), STAND, "standing"), (_pose(-45.9, 140.9, -97), STAND, "standing"),
    (_pose(-70, 60, -10), (-0.94, 0, 0.34), "standing"),  # a bow
    (_pose(-13.4, 45.8, -32.4, right=(-85, 0, -20)), STAND, "standing"),  # one leg up in front
    (_pose(-51, 143.5, 23), STAND, "kneeling"), (_pose(-51, 143.5, 23), (-0.98, 0, 0.2), "kneeling"),
    (_pose(-85, 0, -20), STAND, "sitting"), (_pose(-85, 0, -20), (-0.98, 0, -0.2), "sitting"),
    (_pose(-51, 143.5, 23), FRONT, "front"), (_pose(-85, 0, -20), BACK, "back"),
    ({"left_knee": None}, STAND, "standing"), (_pose(None, 143.5, 23), STAND, "standing"), (None, STAND, "standing")])
def test_kneeling_and_sitting_are_not_standing(joints, up, now):
    assert posture({"up": up, "joints": joints}) == now


def test_from_his_knees_and_from_his_seat_he_has_his_own_ways_up():
    knees, seat = ({"up": STAND, "joints": _pose(*q), "attempt": 0} for q in ((-51, 143.5, 23), (-85, 0, -20)))
    assert recovery(knees) == ["get_up_kneeling"] and recovery(seat) == ["get_up_sitting"]
    assert recovery(knees | {"up": BACK}) == ["get_up_back"]  # he fell over on the way
    assert recovery(knees | {"attempt": TRIES}) is None


def test_an_object_works_like_a_dict():
    class State:
        up, attempt = BACK, 0

    assert recovery(State()) == ["get_up_back"]
