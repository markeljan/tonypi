"""tools/find_middle.py: a weight that nobody told him about, and the correction for it."""

import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import needs_model

from tonypi.lab.calibration import DEFAULT_ZERO, Calibration
from tonypi.lab.moves import standing
from tonypi.lab.physics import SIDS

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
find_middle = pytest.importorskip("find_middle")

STAND = np.array([standing()[s] for s in SIDS])
ANKLES, HIPS = np.isin(SIDS, (2, 10)), np.isin(SIDS, (4, 12))


@needs_model
def test_he_finds_a_weight_that_nobody_told_him_about():
    from tonypi.lab.physics import Physics
    from tonypi.lab.sim import model_path

    physics, rng = Physics(model_path()), np.random.default_rng(1)
    poses = STAND + ANKLES * np.array([[0], [3.5], [-3.5], [0]]) + rng.normal(0, 0.3, (4, 16))
    everywhere = np.ones((len(find_middle.AHEAD_MM), len(find_middle.SOFT_MM)), bool)
    table = find_middle.tips(physics, poses, everywhere)
    for ahead, about in ((16, (11, 21)), (0, (-7, 7))):
        felt = find_middle.tips(physics, poses, np.ones((1, 1), bool), (ahead,), (0.9,))[0, 0] + rng.normal(0, 0.1, 4)
        found, likely = find_middle.find(felt - 1.7, table)  # his sensor is off, or the floor slopes
        assert about[0] < found["ahead_mm"] < about[1], found
        assert found["unexplained_deg"] < 0.3
    assert find_middle.safe(physics, likely, STAND, -2)
    assert not find_middle.safe(physics, likely, STAND, -12)


def test_his_hips_go_back_and_his_torso_stays_upright():
    cal, plain = Calibration(), Calibration()
    find_middle.put_hips_back(cal, 5.0)
    body = np.array([plain.to_deg(s, cal.to_pulse(s, d)) for s, d in zip(SIDS, STAND)])
    assert body - STAND == pytest.approx(5.0 * ANKLES - 5.0 * HIPS, abs=0.25)  # a servo count is 0.24 degrees
    assert find_middle.bend(body) == pytest.approx(find_middle.bend(STAND), abs=0.3)
    assert find_middle.hips_back(cal) == pytest.approx(5.0, abs=0.2)


def test_the_correction_can_be_taken_back(tmp_path, monkeypatch, capsys):
    cal = Calibration(path=tmp_path / "calibration.json")
    find_middle.put_hips_back(cal, 6.0)
    cal.save("hips back")
    load = Calibration.load
    monkeypatch.setattr(find_middle.Calibration, "load", lambda path=None: load(cal.path))
    monkeypatch.setattr(sys, "argv", ["find_middle.py", "--forget"])
    assert find_middle.main() == 0
    assert {s: load(cal.path).joint(s)["zero"] for s in SIDS} == DEFAULT_ZERO
