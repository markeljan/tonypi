"""Watch again (lab/again.py): one of his last moves as his body did it, beside how he had imagined it."""

import json
import math
import time

import numpy as np
import pytest

from tonypi.core.paths import user_dir
from tonypi.lab import again
from tonypi.lab.calibration import Calibration
from tonypi.lab.recorder import read
from tonypi.lab.service import Lab
from tonypi.lab.sim import BESIDE_M, World

from test_lab import needs_model
from test_why_he_fell import recording


@pytest.fixture(scope="module")
def world():
    return World()


@pytest.fixture
def lab(world, tmp_path):
    return Lab(world, None, Calibration(), root=tmp_path, live=False)  # his body need not be there


def way(rows) -> np.ndarray:
    """From the first row to the last: metres to his left and to the back."""
    return np.array(rows[-1][1:3]) - rows[0][1:3]


def turned(rows) -> float:
    w, _, _, z = rows[-1][4:8]
    return math.degrees(2 * math.atan2(z, w))


def leaned(rows) -> float:
    """At most, in degrees."""
    return max(math.degrees(math.acos(1 - 2 * (x * x + y * y))) for x, y in (r[5:7] for r in rows))


@needs_model
def test_he_goes_as_far_once_more_as_he_did(lab, tmp_path):
    """Nobody measures where he is: the replay knows it from his joints and the foot that carries him."""
    for walk, count in (("walk_forward", 3), ("turn_left", 2)):
        trace = recording(lab.world.physics, tmp_path / "walk.npz", walk, count)
        did, seen = lab.world.trajectory(trace, 0), again.watch(lab, tmp_path / "walk.npz")
        for rows in (seen["real"], seen["imagined"]):
            assert way(rows) == pytest.approx(way(did), abs=0.03) and turned(rows) == pytest.approx(turned(did), abs=6)
        assert seen["real"][0][0] == 0 and not seen["text"]
        assert abs(seen["real"][-1][0] - seen["imagined"][-1][0]) < 4  # s: a turn may need one correction more


@needs_model
def test_what_threw_him_over_he_had_imagined_differently(lab, tmp_path):
    recording(lab.world.physics, path := tmp_path / "rock.npz", ahead=24.0)
    seen = again.watch(lab, path)
    assert seen["text"] == "I fell forward during rock."
    assert leaned(seen["real"]) > 70 and leaned(seen["imagined"]) < 20

    rows, about = read(path)  # the same fall, but nobody had told him to move
    told = [e for e in about["told"] if e["topic"] == "fell"]
    np.savez_compressed(path, rows=rows, about=json.dumps(about | {"job": None, "move": "idle", "told": told}))
    seen = again.watch(lab, path)
    assert seen["imagined"] is None and leaned(seen["real"]) > 70


def test_the_newest_first_and_no_stand_that_went_well(tmp_path):
    for name in ("20261224T161419-one_leg_left-fell.npz", "20261224T152000-wave.npz", "20261224T152010-stand.npz",
                 "20261224T170000-stand-fell.npz", ".20261224T170001-bow.npz.77", "notes.npz"):
        (tmp_path / name).touch()
    rows = again.recordings(tmp_path)
    assert [(r["move"], r["fell"]) for r in rows] == [("stand", True), ("one_leg_left", True), ("wave", False)]
    assert rows[1]["t"] - rows[2]["t"] == 54 * 60 + 19 and len(again.recordings(tmp_path, 2)) == 2
    assert again.recordings(tmp_path / "none") == []


@needs_model
def test_both_of_them_on_the_live_page(world, tmp_path):
    from starlette.testclient import TestClient

    from tonypi.lab.server import create_app

    (folder := user_dir() / "recordings").mkdir(parents=True)
    recording(world.physics, folder / "20261224T161419-rock-fell.npz", ahead=24.0)
    lab = Lab(world, None, Calibration(), root=tmp_path, live=True)
    lab.live.viewers = 1
    c = TestClient(create_app(lab, agent=None))
    try:
        (last,) = c.get("/api/again").json()["moves"]
        assert last["move"] == "rock" and last["fell"] and "ghost" not in lab.live.frame()
        assert c.post("/api/again", json={"name": last["name"]}).json() == {"text": "I fell forward during rock.", "imagined": True}
        time.sleep(0.1)
        lab.live.frame()
        assert lab.live.ghost.qpos[0] == pytest.approx(lab.live.d.qpos[0] + BESIDE_M, abs=0.02)  # side by side
        assert "../" not in c.post("/api/again", json={"name": "../../secret.npz"}).json()["error"]

        one = lab.live.still()
        lab.live.play_trajectory([[t, *one[0][1:]] for t in (0.0, 0.1)], "both", [[t, *one[0][1:]] for t in (0.0, 0.5)])
        time.sleep(0.3)
        assert "ghost" in lab.live.frame()  # the real one is not through yet
        time.sleep(0.3)
        lab.live.frame()
        time.sleep(0.05)
        assert "ghost" not in lab.live.frame() and lab.live.status == "replay finished"
    finally:
        lab.live.running = False
