"""The corrected body model and the choice of get-up after a fall."""

import math

import numpy as np
import pytest

from tonypi.motion import body_model
from tonypi.motion.recovery import TRIES, lying, recovery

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


@needs_model
def test_the_model_can_reach_what_the_oem_moves_command():
    model = body_model.load_model(PATH)
    for name in ("l_hip_pitch", "r_hip_pitch"):
        lo, hi = np.degrees(model.joint(name).range)
        assert lo <= -107 and hi >= 107
        assert np.degrees(model.actuator(name).ctrlrange) == pytest.approx((lo, hi))
    assert model.body_mass.sum() == pytest.approx(1.8 - 2 * 0.057, abs=0.01)  # no gripper servos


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


def test_an_object_works_like_a_dict():
    class State:
        up, attempt = BACK, 0

    assert recovery(State()) == ["get_up_back"]
