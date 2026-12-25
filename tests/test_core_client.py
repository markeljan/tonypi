"""The door every brain uses, against the real daemon on the simulated board."""

import fcntl
import json
import math
import sys
import time
from types import ModuleType

import numpy as np
import pytest
from conftest import until

from tonypi.core import bus
from tonypi.core.client import BodyClient, BodyError
from tonypi.core.feed import BodyFeed, EyeWriter
from tonypi.core.paths import robot_lock
from tonypi.home import desk
from tonypi.lab.calibration import Calibration
from tonypi.lab.moves import file_digest, full_pose, move_digest, read_file, standing
from tonypi.mind.models import NoModel
from tonypi.motion import around, going, way
from tonypi.motion.library import REPO_DATA_DIR, Frame
from tonypi.motion.neck import Look

ARM_UP = {"name": "arm_up", "description": "raise the left arm", "return_to_start": True, "return_ms": 400,
          "keyframes": [{"ms": 400, "pose": {"left_shoulder_pitch": -40}, "ease": "linear"}]}
STANDING = {sid: Calibration().to_pulse(sid, deg) for sid, deg in standing().items()}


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
    tony.puppet.pos.update(STANDING)
    until(lambda: tony.body.senses.positions() == STANDING)
    c = BodyClient()
    yield c
    c.close()


def test_a_checked_move_runs_from_where_the_joints_are_and_a_changed_one_does_not(client, tony):
    job = client.act("arm_up", wait=True)
    assert job["state"] == "done" and job["everyday"]
    moved = [goal for sid, goal, _ in tony.moves() if sid == 8]
    assert moved[0] == Calibration().to_pulse(8, -40) and moved[-1] == STANDING[8]  # the angle asked for, then back
    with pytest.raises(BodyError, match="arm_higher"):
        client.act("arm_higher")
    until(lambda: tony.d.record.of("arm_up", tony.body.book.version("arm_up")))
    rows = {m["name"]: m for m in client.moves()}
    assert rows["arm_up"]["ok"] and rows["arm_up"]["ms"] == 800 and not rows["arm_higher"]["ok"]
    assert rows["arm_up"]["went"] == {"done": 1, "fell": 0} and "went" not in rows["bow"]


def test_a_walk_that_was_not_checked_is_refused_and_nothing_else_plays(client, tony):
    """Until 2026-12-23 the old factory recording of the same name ran in its place, without a word."""
    walk = read_file(REPO_DATA_DIR / "moves" / "walk_forward.json")
    walk["verified"]["digest"] = "gait.py has changed since"
    (tony.body.studio.user_dir / "moves" / "walk_forward.json").write_text(json.dumps(walk))
    with pytest.raises(BodyError, match="has changed since it was checked.*tonypi-lab check --write"):
        client.act("walk_forward", 2)
    assert not tony.moves() and tony.d.current is None
    assert "tonypi-lab check" in {m["name"]: m for m in client.moves()}["walk_forward"]["why"]


def test_every_brain_can_see_the_whole_room(client, monkeypatch):
    views = [around.View(np.full((480, 640, 3), 90, np.uint8), left) for left in (0.0, 41.0)]
    monkeypatch.setattr(around, "look_around", lambda body: around.Around(views, "my cable is too short"))
    got = client.call_tool("see", {"eye": "around"})
    assert got["ok"] and got["jpeg"][:2] == b"\xff\xd8" and got["why"] == "my cable is too short"
    assert got["shows"] == "the room from 86 degrees to the left to 45 to the right"
    monkeypatch.setattr(around, "look_around", lambda body: around.Around([], "stand was cancelled"))
    assert client.call_tool("see", {"eye": "around"}) == {"ok": False, "why": "stand was cancelled"}


def test_every_brain_can_turn_him_call_him_and_send_him_back(client, monkeypatch):
    somebody = {"facing": True, "x": 0.4, "distance_m": 1.3, "gesture": "beckoning"}
    monkeypatch.setattr(around, "turn_by", lambda body, deg: (deg + 4.0, None))
    monkeypatch.setattr(around, "face", lambda body, look, x: around.Faced(True, 38.4, None, somebody))
    monkeypatch.setattr(going, "come", lambda body, look, x, turn, ahead: going.Went(False, 17.6, "my cables", somebody))
    monkeypatch.setattr(going, "go_back", lambda body: going.Went(True, 13.2))
    assert client.turn(-90) == {"turned_deg": -86.0, "why": None}
    assert client.face() == {"found": True, "turned_deg": 38, "why": None, "person": somebody}
    assert client.come() == {"there": False, "walked_cm": 18, "why": "my cables", "person": somebody}
    assert client.go_back() == {"there": True, "walked_cm": 13, "why": None, "person": None}


def test_without_a_model_his_eyes_know_nobody(client, tony, monkeypatch):
    def nobody_answers(*args, **kwargs):
        raise NoModel("claude: not signed in")

    monkeypatch.setattr("tonypi.companion.sight.ask", nobody_answers)
    monkeypatch.setattr(around.Turning, "view", lambda self: around.View(np.zeros((480, 640, 3), np.uint8), 0.0))
    got = client.face()
    assert not got["found"] and "who is there: claude: not signed in" in got["why"] and not tony.moves()


class Desk:
    """The desk camera: what it saw a while ago, and what a new look would show. None: nobody has looked."""

    free = {"may_walk": True, "why_not": "", "room": {"forward": "plenty", "left": "little"}, "cables": "free",
            "somebody": "nobody", "reckoned": False}

    def __init__(self, monkeypatch, old, new) -> None:
        self.old, self.new, self.asked = old, new, []
        monkeypatch.setattr(desk, "where", self.where)

    def where(self, wait_s=45, max_age_s=0):
        self.asked.append("new" if not max_age_s else "old" if wait_s else "at once")
        if max_age_s and self.old is not None:
            return self.free | {"age_s": 100.0} | self.old
        if wait_s == 0 or self.new is None:
            raise desk.HomeError("no_picture", "nobody has looked where he stands")
        return self.free | {"age_s": 0.0} | self.new


def test_on_his_cables_he_walks_only_where_somebody_sees_free_floor(client, tony, monkeypatch):
    eye = Desk(monkeypatch, None, {})
    tony.d.leash.walked = 40
    client._may_go("walk_forward")
    assert eye.asked == ["old"] and tony.d.leash.walked == 0  # he has been seen on his place
    with pytest.raises(BodyError, match='walk left.*"little"'):
        client._may_go("step_left")
    with pytest.raises(BodyError, match='walk back.*"unclear"'):
        client._may_go("walk_backward")
    eye.new = {"may_walk": False, "why_not": "he is at the edge of his place"}
    with pytest.raises(BodyError, match="edge of his place"):
        client._may_go("walk_forward")
    eye.new = None
    with pytest.raises(BodyError, match="nobody sees .* nobody has looked"):
        client._may_go("walk_forward")
    assert eye.asked == ["old"] * 5  # none of these looks was an old one
    client.tonyd.call("tether", on=False)
    client._may_go("walk_forward")


def test_he_looks_at_the_floor_himself_and_asks_the_desk_only_when_he_cannot(client, tony, monkeypatch):
    eye, sees = Desk(monkeypatch, None, {}), [way.Free(42.0, "a black cable")]

    def ahead(turning):
        if isinstance(got := sees[0], str):
            raise BodyError(got)
        return got

    monkeypatch.setattr(way, "ahead", ahead)
    assert client._ahead(None) == way.Free(42.0, "a black cable") and not eye.asked
    sees[0] = "it is too dark for me to see the floor"
    assert client._ahead(None) == way.Free(35.0) and eye.asked == ["old"]
    eye.new = {"may_walk": False, "why_not": "his feet are not in the picture"}
    with pytest.raises(BodyError, match="too dark .*, and I may not walk forward now: his feet are not in the picture"):
        client._ahead(None)
    client.tonyd.call("tether", on=False)
    assert client._ahead(None).cm == math.inf  # without cables nobody holds him back


def test_an_old_yes_is_enough_to_walk_but_an_old_no_is_worth_a_new_look(client, tony, monkeypatch):
    eye = Desk(monkeypatch, {"reckoned": True}, {})
    tony.d.leash.walked = 40
    client._may_go("walk_forward")
    assert eye.asked == ["old"] and tony.d.leash.walked == 40  # he has gone on since then, so nobody saw him here
    eye.old = {"room": {"forward": "little"}}
    client._may_go("walk_forward")
    assert eye.asked[1:] == ["old", "new"] and tony.d.leash.walked == 0
    eye.new = None
    with pytest.raises(BodyError, match='walk forward.*"little"'):  # nobody can look now
        client._may_go("walk_forward")


def test_before_a_turn_nobody_is_waited_for(client, tony, monkeypatch):
    tight = {"may_walk": False, "why_not": "his cables are tight", "cables": "tight"}
    eye = Desk(monkeypatch, None, tight)
    client._may_go("turn_left")
    eye.old = {"may_walk": False, "why_not": "he is at the edge of his place", "room": {"right": "cable"}}
    client._may_go("turn_left")
    assert eye.asked == ["at once"] * 2
    eye.old = tight
    with pytest.raises(BodyError, match="may not turn now: his cables are tight"):
        client._may_go("turn_left")
    eye.new = {}  # somebody has laid them out again
    client._may_go("turn_left")
    assert eye.asked[2:] == ["at once", "new"] * 2


def test_the_head_can_be_asked_for_by_both_names_of_the_request(client, tony, monkeypatch):
    for ask in ({"op": "act", "move": "look_up"}, {"op": "execute", "skill": "look_up"}):
        assert tony.c.call(**ask)["job"]["state"] == "running"
    monkeypatch.setattr(tony.d.head.neck, "aim", lambda *a, **k: Look(why="something holds it"))
    job = client.act("look_down", wait=True)
    assert (job["state"], job["error"]) == ("failed", "something holds it")  # as for every other move


def test_a_gesture_by_the_way_is_in_nobodys_way(client, tony, monkeypatch):
    """While he talks: it is no event and no job, everything else comes first, and after a stop there is none."""
    assert "talk_open_left" in client.asides() and not any(m["name"].startswith("talk") for m in client.moves())
    arm = lambda: [goal for sid, goal, _ in tony.moves() if sid == 8]  # noqa: E731
    monkeypatch.setattr(tony.d.touch, "feed", lambda *a: [])  # the fixture has just put his joints where they are ...
    tony.d.touch.held = False  # ... and that felt like hands
    with bus.subscribe("moving", "moved") as told:
        assert 1.5 < client.aside("talk_open_left") < 2.5
        until(arm)
        assert not BodyFeed().latest().busy and not tony.c.state()["busy"] and tony.d.current
        with pytest.raises(BodyError, match="busy"):
            client.aside("talk_beat_left")
        job = client.act("arm_up")  # what he is asked for takes over at once
        with pytest.raises(BodyError, match="busy"):
            client.aside("talk_open_left")
        events = [told.get(2)]
        while events[-1].topic != "moved":
            events.append(told.get(2))
        assert {ev.data["job"] for ev in events} == {job["id"]}  # not a word about the gesture
    assert tony.c.job()["id"] == job["id"]
    client.aside("talk_open_left")
    until(lambda: arm()[-1] < STANDING[8] - 100)
    assert client.aside("stand") > 1  # somebody interrupts him: the arm comes down
    until(lambda: tony.d.current is None)
    assert arm()[-1] == STANDING[8] and client.aside("stand") == 0
    with open(robot_lock(), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        with pytest.raises(BodyError, match="somebody works"):
            client.aside("talk_open_left")
    client.stop()
    with pytest.raises(BodyError, match="told to stop"):
        client.aside("talk_open_left")


def test_a_gesture_of_the_arms_is_a_move_and_goes_by_the_way_too(client, tony, monkeypatch):
    names = {m["name"] for m in client.moves()}
    assert {"wave_right", "shrug", "hand_on_heart_left"} <= names - set(client.asides())  # he can be asked for them
    monkeypatch.setattr(tony.d.touch, "feed", lambda *a: [])
    tony.d.touch.held = False
    for name in ("bow", "walk_forward", "lie_down", "nothing"):
        with pytest.raises(BodyError, match="not a gesture"):
            client.aside(name)
    assert 3 < client.aside("wave_right") < 5
    until(lambda: tony.d.current)
    assert not tony.c.state()["busy"]
    client.aside("stand")


def test_out_of_the_low_squat_he_stands_up_first(client, tony):
    """A punch names every joint, so it may begin wherever he is. Right after `rest` that threw him over."""
    book, cal = tony.body.book, Calibration()
    names = ("punch_left", "sway", "bow", "talk_offer_left", "stand", "rest", "get_up_back")
    before = {name: book.takes_ms(name) for name in names}
    low = full_pose(read_file(REPO_DATA_DIR / "moves" / "rest.json")["move"])
    tony.puppet.pos.update({sid: cal.to_pulse(sid, deg) for sid, deg in low.items()})
    until(lambda: tony.body.senses.positions() == tony.puppet.pos)
    longer = {name: book.takes_ms(name) - ms for name, ms in before.items()}
    assert {name for name in names if longer[name]} == {"punch_left", "sway", "bow", "talk_offer_left"}
    assert all(1000 < ms < 2500 for ms in longer.values() if ms)  # the way up, which a voice has to know
    played = book.resolve("punch_left")[0].make().frames
    up = next(i for i, f in enumerate(played) if f.pos == STANDING)
    assert sum(f.ms for f in played[:up + 1]) == longer["punch_left"] and len(played) > up + 1


def test_arms_that_are_far_away_come_home_first(tony):
    """A gesture that was cut short leaves them anywhere. A punch gives them 0.35 s for its first pose."""
    book, cal = tony.body.book, Calibration()
    far = standing() | {8: cal.to_deg(8, 500) - 90, 14: -90.0}
    tony.puppet.pos.update({sid: cal.to_pulse(sid, deg) for sid, deg in far.items()})
    until(lambda: tony.body.senses.positions() == tony.puppet.pos)
    for name in ("punch_right", "kung_fu", "stand"):
        played = book.resolve(name)[0].make().frames
        home = next(i for i, f in enumerate(played) if f.pos == STANDING)
        assert 500 < sum(f.ms for f in played[:home + 1]) < 3000 and (name == "stand" or len(played) > home + 1)


def test_a_model_can_use_the_body(client, tony):
    for style, key in (("openai", "parameters"), ("gemini", "parameters_json_schema"), ("anthropic", "input_schema")):
        tools = {t["name"]: t for t in client.tool_schemas(style)}
        assert set(tools) == {"act", "stop", "look", "see", "feel"}
        moves = tools["act"][key]["properties"]["move"]["enum"]
        assert "arm_up" in moves and "nod" in moves and "arm_higher" not in moves
    got = client.call_tool("act", {"move": "arm_up"})
    assert got["ok"] and got["doing"] == "arm_up" and got["takes_about_s"] == 0.8
    until(lambda: client.now().busy)
    assert "doing arm_up" in client.context()
    assert client.call_tool("stop") == {"ok": True, "stopped": True}
    until(lambda: not client.now().busy)
    assert "told to stop" in client.context()
    refused = client.call_tool("act", {"move": "arm_up"})
    assert not refused["ok"] and "stop latch" in refused["why"]
    client.unlatch()
    assert client.call_tool("act", {"move": "arm_up"})["ok"]


def test_a_request_goes_straight_to_the_body(client, monkeypatch):
    """Not by way of the list of all his moves: tonyd and the lab take 40 ms and more for that."""
    monkeypatch.setattr(client, "moves", None)
    assert client.call_tool("act", {"move": "arm_up"})["ok"] and client.call_tool("stop")["ok"]


def test_he_knows_how_long_a_walk_will_take(tony):
    a_step, three = (sum(m.duration_ms for m in tony.body.book.resolve("walk_forward", n)) for n in (1, 3))
    assert 500 < a_step < 3000 and abs(three - 3 * a_step) <= 3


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
    eye.write(np.full((48, 64, 3), 200, np.uint8), t=time.time() - 12)
    assert client.picture("desk") is None  # too old for "now"
    eye.write(np.full((48, 64, 3), 200, np.uint8))
    assert client.picture("desk", max_side=32)[:2] == b"\xff\xd8"


def test_a_picture_of_a_camera_that_had_to_be_opened_has_its_real_age(client, monkeypatch):
    from tonypi.home import desk

    monkeypatch.setattr(desk, "get", lambda what, **query: desk.Answer(b"\xff\xd8", {"x-age-s": "4.2"}))
    assert client.call_tool("see", {"eye": "desk"}) == {"ok": True, "eye": "desk", "age_s": 4.2, "jpeg": b"\xff\xd8"}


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
    assert [m.name for m in segments] == ["arm_up"] * 4
    assert all(isinstance(f, Frame) for m in segments for f in m.make().frames)
    (folder / "arm_up.json").write_text((folder / "arm_higher.json").read_text())  # a part changed since the check
    with pytest.raises(ValueError):
        tony.body.book.resolve("up_twice", 3)


def test_a_move_begins_standing_whatever_came_before(client, tony):
    """Standing is what it was checked from. After a get-up, or a move that ends somewhere else, he takes that pose first."""
    segment = tony.body.book.resolve("arm_up")[0]
    assert segment.make().frames[0].pos != STANDING  # he is there already
    verify(tony.body.studio.user_dir / "moves" / "arm_down.json",
           {"name": "arm_down", "keyframes": [{"ms": 600, "pose": {"left_shoulder_pitch": -60}}]})
    client.act("arm_down", wait=True)
    until(lambda: abs(tony.body.senses.positions()[8] - STANDING[8]) > 100)
    frames = segment.make().frames
    there = next(i for i, f in enumerate(frames) if f.pos == STANDING)
    assert sum(f.ms for f in frames[:there + 1]) > 300 and frames[-1].pos == STANDING


@pytest.mark.parametrize("name", ["get_up_back", "get_up_front"])
def test_a_get_up_is_played_as_it_is_until_his_feet_carry_him_and_then_steered(client, tony, name):
    row = json.loads((REPO_DATA_DIR / "moves" / f"{name}.json").read_text())
    ms, k = [key["ms"] + key.get("hold_ms", 0) for key in row["keyframes"]], row["balance_from"]
    floor, rest = tony.body.book.resolve(name)
    before, steered = floor.make().frames, rest.make()
    assert [f.ms for f in before] == ms[:k]
    first = steered.step(tony.body.senses, 0.005)
    assert first == pytest.approx(before[-1].pos, abs=15)  # it goes on from there, wherever the joints are by then
    plan = steered.plan  # what the twin hears
    assert plan["balance"] == "both" and sum(t for t, _ in plan["frames"]) == sum(ms[k:])
    assert plan["frames"][-1][1] == pytest.approx(STANDING, abs=1)
    assert next(m["ms"] for m in client.moves() if m["name"] == name) == sum(ms)
    assert [m.name for m in tony.body.book.resolve("pose_crane")] == ["stand", "pose_crane"]  # on his feet: from there


class Sway:
    """A gait as motion/gait.py makes them: the left arm goes down step by step, from where the body leans."""

    def __init__(self, count):
        self.left, self.done = 2 * count, False

    def start(self, state):
        assert state.up is not None

    def step(self, state, dt):
        self.left -= 1
        self.done = self.left == 0
        return {"left_shoulder_pitch": -20 - 4 * self.left + state.tilt}

    def finish(self):
        self.left = 1


def test_a_gait_is_steered_from_the_senses_while_it_runs(client, tony, monkeypatch):
    gait = ModuleType("tonypi.motion.gait")
    gait.MOVES, gait.__file__ = {"sway": Sway}, __file__
    gait.stand = lambda: {"left_shoulder_pitch": 0.0}
    monkeypatch.setitem(sys.modules, "tonypi.motion.gait", gait)
    monkeypatch.setattr("tonypi.motion.gait", gait, raising=False)
    verify(tony.body.studio.user_dir / "moves" / "sway.json", {"description": "sway", "gait": "sway"})
    job = client.act("sway", count=2, wait=True)
    frames = [(goal, ms) for sid, goal, ms in tony.moves() if sid == 8][-4:]  # what came before is the stand
    assert job["state"] == "done" and all(ms == 50 for _, ms in frames)
    assert [Calibration().to_deg(8, goal) for goal, _ in frames] == pytest.approx([-32, -28, -24, -20], abs=2)
