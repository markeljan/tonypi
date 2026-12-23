"""The rise can rock even when it passes the final standing check."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_lab import needs_model

from tonypi.lab.settling import compare, rocking
from tonypi.motion.library import REPO_DATA_DIR


def test_rocking_ignores_the_seated_start_and_includes_the_rebound():
    class Trace(dict):
        tilt = np.array([[2, 65, 20, 12, 8, 5, 4, 3], [60] * 8])
        programs = [SimpleNamespace(ends=[2, 5])] * 2
        p = SimpleNamespace(dt=0.2)

    trace = Trace()
    for side, pitch in zip("lr", ([60, 30, 25, 1, 1, -1, 1, 0], [30, 20, 15, -3, -1, 4, 2, 0])):
        axis = np.zeros((2, 8, 3))
        axis[:, :, 2] = np.sin(np.radians(pitch))
        trace[side + "_y"] = axis
    result = rocking(trace, 2)
    assert result[0] == pytest.approx([7, 5, 2])
    assert np.isnan(result[1]).all()  # never stood, no misleading zero


@needs_model
def test_same_carpet_starts_give_the_same_score():
    from tonypi.lab.sim import World

    moves = REPO_DATA_DIR / "moves"
    result = compare(World(), [moves, moves], "kneel", soft=0.9, n=4)
    assert result["paired"] >= 3
    left, right = result["runs"]
    assert left == right
    assert left["stood"] == result["paired"]
    assert left["swing_deg"] >= left["end_deg"] >= left["after_400ms_deg"] > 0
