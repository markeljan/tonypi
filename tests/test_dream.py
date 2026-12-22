"""What the simulator does by itself: dream up moves, run ahead of real ones and learn from them, answer the brains."""

from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from conftest import until

from tonypi.core import bus
from tonypi.core.client import BodyError, LabClient
from tonypi.lab.moves import read_file, standing
from tonypi.lab.robot import RobotLink
from tonypi.lab.service import Lab
from tonypi.lab.sim import World, model_path

if not Path(model_path()).exists():
    pytest.skip("no MuJoCo model of Tony here (tools/fetch_model.py)", allow_module_level=True)

CHECKED = Path(__file__).resolve().parents[1] / "data" / "moves"


@pytest.fixture(scope="module")
def world():
    return World(threads=3)


def test_what_holds_up_in_a_dream_is_kept(world, tmp_path):
    from tonypi.lab.dream import EFFECTS, Dreamer

    dreamer = Dreamer(tmp_path / "lab", CHECKED, world=world, seed=1)
    heard = bus.subscribe("dreamed", "skill_saved")
    dreamer.about = "crouch"
    dreamer.mind.round("crouch", kids=24)
    names = dreamer.harvest(ripe=0)
    dreamer.close()
    assert names
    for name in names:
        saved = read_file(tmp_path / "lab" / "moves" / f"{name}.json")["move"]
        effect = next(e for e in EFFECTS if name.startswith(e))
        assert "dreamed" in saved["tags"] and effect in saved["tags"] and saved["description"]
    assert {e.topic for e in (heard.get(1.0), heard.get(1.0))} == {"dreamed", "skill_saved"}
    again = Dreamer(tmp_path / "lab", CHECKED, world=world, seed=2)  # he remembers after a restart
    again.close()
    assert again.mind.elites.keys() == dreamer.mind.elites.keys() and again.mind.tried == dreamer.mind.tried


@pytest.fixture
def lab(tony, world, tmp_path):
    lab = Lab(world, RobotLink(), root=tmp_path / "lab", live=False)
    stand = {i: lab.cal.to_pulse(i, deg) for i, deg in standing().items()}
    tony.puppet.pos.update(stand)
    until(lambda: tony.body.senses.positions() == stand)
    return lab


def test_the_twin_warns_of_a_fall_and_is_surprised_when_there_is_none(lab, tony):
    from tonypi.lab.twin import Twin

    twin, heard = Twin(lab), bus.subscribe("foreseen", "compared")
    held = tony.c.joints()["pos"]
    dive = held | {"2": held["2"] + 140, "10": held["10"] - 140}  # both ankles
    bus.publish("moving", {"job": 900, "move": "dive", "frames": [[2500, held], [300, dive], [1500, dive]]})
    ev = heard.get(10)
    assert ev.topic == "foreseen" and ev.data["job"] == 900 and ev.data["p_fall"] > 0.5 and ev.data["in_s"] > 0
    bus.publish("moved", {"job": 900, "move": "dive", "result": "done", "max_tilt_deg": 2.0, "turn_deg": 0.0, "recoveries": 0})
    ev = heard.get(10)
    assert ev.topic == "compared" and ev.data["surprise"] > 3 and not ev.data["real"]["fell"]
    twin.close()


def test_brains_use_the_running_lab(lab):
    from tonypi.lab.server import open_door

    door, client = open_door(lab), LabClient()
    held = client.try_move({"name": "hold", "keyframes": [{"ms": 400, "pose": {"left_shoulder_pitch": -10}}]})
    assert held["simulation"]["move"] == "hold" and held["executed"] is False
    with pytest.raises(BodyError, match="unknown joint"):
        client.try_move({"name": "x", "keyframes": [{"ms": 400, "pose": {"tail": 3}}]})
    with pytest.raises(BodyError, match="he can dream about"):
        client.dream("flying")
    with pytest.raises(BodyError, match="dreamer is not running"):
        client.dream("crouch")
    assert {m["name"] for m in client.moves()} >= {"squat_small"} and client.dreams()["moves"] == []
    door.should_exit = True
