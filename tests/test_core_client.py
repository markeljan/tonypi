"""The door every brain uses, against the real daemon on the simulated board."""

import json
import sys
import time
from types import ModuleType

import numpy as np
import pytest
from conftest import until

from tonypi.core import bus
from tonypi.core.client import BodyClient, BodyError
from tonypi.core.feed import EyeWriter
from tonypi.lab.calibration import Calibration
from tonypi.lab.moves import file_digest, move_digest
from tonypi.motion.library import Frame, Motion

ARM_UP = {"name": "arm_up", "description": "raise the left arm", "return_to_start": True, "return_ms": 300,
          "keyframes": [{"ms": 400, "pose": {"left_shoulder_pitch": -60}, "ease": "linear"}]}


def verify(path, row):
    path.write_text(json.dumps(row))
    path.write_text(json.dumps(row | {"verified": {"digest": file_digest(path)}}))


@pytest.fixture
def client(tony, monkeypatch):
    """Two own moves in the user's folder: one that was checked, one that was changed afterwards."""
    folder = tony.body.studio.user_dir / "moves"
    folder.mkdir(parents=True)
    ok = {**ARM_UP, "verified": {"digest": move_digest(ARM_UP), "worlds": 64, "passed": 64}}
    (folder / "arm_up.json").write_text(json.dumps(ok))
    changed = json.loads(json.dumps(ok | {"name": "arm_higher"}))
    changed["keyframes"][0]["pose"]["left_shoulder_pitch"] = -90
    (folder / "arm_higher.json").write_text(json.dumps(changed))
    monkeypatch.setattr(tony.body, "check_eeprom", lambda max_age_s=0: None)
    c = BodyClient()
    yield c
    c.close()


def test_a_checked_move_runs_from_where_the_joints_are_and_a_changed_one_does_not(client, tony):
    job = client.act("arm_up", wait=True)
    assert job["state"] == "done" and job["everyday"]
    moved = [goal for sid, goal, _ in tony.moves() if sid == 8]
    assert moved[0] == Calibration().to_pulse(8, -60) and moved[-1] == 500  # the angle asked for, then back
    with pytest.raises(BodyError, match="arm_higher"):
        client.act("arm_higher")
    rows = {m["name"]: m for m in client.moves()}
    assert rows["arm_up"]["ok"] and rows["arm_up"]["ms"] == 700 and not rows["arm_higher"]["ok"]


def test_a_model_can_use_the_body(client, tony):
    for style, key in (("openai", "parameters"), ("gemini", "parameters_json_schema"), ("anthropic", "input_schema")):
        tools = {t["name"]: t for t in client.tool_schemas(style)}
        assert set(tools) == {"act", "stop", "look", "see", "feel"}
        moves = tools["act"][key]["properties"]["move"]["enum"]
        assert "arm_up" in moves and "nod" in moves and "arm_higher" not in moves
    got = client.call_tool("act", {"move": "arm_up"})
    assert got["ok"] and got["doing"] == "arm_up" and got["takes_about_s"] == 0.7
    until(lambda: client.now().busy)
    assert "doing arm_up" in client.context()
    assert client.call_tool("stop") == {"ok": True, "stopped": True}
    until(lambda: not client.now().busy)
    assert "told to stop" in client.context()
    refused = client.call_tool("act", {"move": "arm_up"})
    assert not refused["ok"] and "stop latch" in refused["why"]
    client.unlatch()
    assert client.call_tool("act", {"move": "arm_up"})["ok"]


def test_mistakes_of_a_model_come_back_as_words(client):
    for name, args in (("fly", {}), ("act", {}), ("act", {"move": "arm_up", "count": 9}), ("look", {"to": "left"}),
                       ("act", {"move": "arm_up", "speed": 3}), ("see", {"eye": "head"})):
        got = client.call_tool(name, args)
        assert got["ok"] is False and got["why"]


def test_looking_takes_the_newest_frame_from_memory(client):
    eye = EyeWriter("desk", 64, 48)
    eye.write(np.full((48, 64, 3), 200, np.uint8), t=time.time() - 3)
    got = client.call_tool("see", {"eye": "desk"})
    assert got["ok"] and got["jpeg"][:2] == b"\xff\xd8" and 2.9 < got["age_s"] < 3.5
    assert client.picture("desk") is None  # too old for "now"
    eye.write(np.full((48, 64, 3), 200, np.uint8))
    assert client.picture("desk", max_side=32)[:2] == b"\xff\xd8"


def test_the_body_in_words(client, tony):
    text = client.context()
    assert "standing" in text and "11.5 V (good)" in text and "35 C" in text
    bus.publish("felt.lifted", {"text": "Someone picked me up."})
    until(lambda: "picked me up" in client.context())
    tony.d.close()
    until(lambda: client.now() is None)
    assert "does not answer" in client.context()


def test_a_new_move_is_known_as_soon_as_it_was_saved(client, monkeypatch, tony):
    assert "wiggle" not in {m["name"] for m in client.moves()}
    row = ARM_UP | {"name": "wiggle"}
    (tony.body.studio.user_dir / "moves" / "wiggle.json").write_text(json.dumps(row | {"verified": {"digest": move_digest(row)}}))
    bus.publish("skill_saved", {"move": "wiggle"})
    assert {m["name"]: m["ok"] for m in client.moves()}["wiggle"]


def test_a_sequence_repeats_only_its_starred_part(client, tony, monkeypatch):
    folder = tony.body.studio.user_dir / "moves"
    verify(folder / "up_twice.json", {"description": "up and up", "sequence": ["arm_up", "*arm_up"]})
    segments = tony.body.book.resolve("up_twice", 3)
    assert [m.name for m in segments] == ["arm_up"] * 4 and all(isinstance(m, Motion) for m in segments)
    assert all(isinstance(f, Frame) for m in segments for f in m.frames)
    (folder / "arm_up.json").write_text((folder / "arm_higher.json").read_text())  # a part changed since the check
    with pytest.raises(ValueError):
        tony.body.book.resolve("up_twice", 3)


class Sway:
    """A gait as motion/gait.py makes them: two steps of the left arm towards where the body leans."""

    def __init__(self, count):
        self.left, self.done = 2 * count, False

    def start(self, state):
        assert state.up is not None

    def step(self, state, dt):
        self.left -= 1
        self.done = self.left == 0
        return {"left_shoulder_pitch": -20 + state.tilt}


def test_a_gait_begins_with_a_glide_from_where_the_joints_are(client, tony, monkeypatch):
    begin = Calibration().to_deg(8, tony.body.senses.positions()[8])
    monkeypatch.setattr(Sway, "start", lambda self, state: {"left_shoulder_pitch": begin - 45})
    gait = ModuleType("tonypi.motion.gait")
    gait.MOVES, gait.__file__ = {"sway": Sway}, __file__
    monkeypatch.setitem(sys.modules, "tonypi.motion.gait", gait)
    monkeypatch.setattr("tonypi.motion.gait", gait, raising=False)
    verify(tony.body.studio.user_dir / "moves" / "sway.json", {"description": "sway", "gait": "sway"})
    assert client.act("sway", count=1, wait=True)["state"] == "done"
    way = [Calibration().to_deg(8, goal) - begin for sid, goal, _ in tony.moves() if sid == 8][:-2]
    assert way == pytest.approx([-4.5 * k for k in range(1, 10)], abs=0.4)  # 90 degrees/s, the last bit is the first step


def test_a_gait_is_steered_from_the_senses_while_it_runs(client, tony, monkeypatch):
    gait = ModuleType("tonypi.motion.gait")
    gait.MOVES, gait.__file__ = {"sway": Sway}, __file__
    monkeypatch.setitem(sys.modules, "tonypi.motion.gait", gait)
    monkeypatch.setattr("tonypi.motion.gait", gait, raising=False)
    verify(tony.body.studio.user_dir / "moves" / "sway.json", {"description": "sway", "gait": "sway"})
    job = client.act("sway", count=2, wait=True)
    frames = [(goal, ms) for sid, goal, ms in tony.moves() if sid == 8]
    assert job["state"] == "done" and len(frames) == 4 and all(ms == 50 for _, ms in frames)
    assert abs(Calibration().to_deg(8, frames[0][0]) + 20) < 2
