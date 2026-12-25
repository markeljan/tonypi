"""How he stands when there is nothing to do: as somebody's hands have put him (tonyd/stance.py)."""

import contextlib
import fcntl
import itertools
import json
import math
import time

import pytest
from conftest import frames, needs_model, until
from test_tonyd import simulated

from tonypi.core import bus
from tonypi.core.client import BodyClient, BodyError
from tonypi.core.paths import robot_lock, run_dir
from tonypi.lab.calibration import Calibration
from tonypi.lab.moves import standing
from tonypi.tonyd import server, touch
from tonypi.tonyd.movebook import ARMS
from tonypi.tonyd.stance import MEANT_S, Pose, Shown, Stance

LEGS = (1, 2, 3, 4, 5, 9, 10, 11, 12, 13)
# a relaxed stand, the knees almost straight: found by hand on the real body, rounded
SHOWN = dict(zip(range(1, 17), (510, 460, 330, 485, 505, 600, 780, 730, 500, 570, 625, 505, 490, 400, 210, 280)))
READY = {i: Calibration().to_pulse(i, deg) for i, deg in standing().items()}
LAID = Pose(SHOWN, -2.4, 0.0)


@pytest.fixture
def shown(tony, monkeypatch):
    """The daemon, with a stance that it was shown before, and in a hurry to go limp."""
    monkeypatch.setattr(server, "IDLE_RELAX_S", 0.15)
    monkeypatch.setattr(server, "LIMP_S", 0.05)
    monkeypatch.setattr(touch, "SETTLE_S", 0.3)
    tony.puppet.pos.update(READY)
    until(lambda: tony.body.senses.positions(max_age=0) and tony.body.posture() == "standing" and tony.torque() == 0)
    tony.stance = tony.body.book.stance
    tony.stance.take(LAID)
    tony.told = lambda since=0.0, ids=LEGS: {sid: goal for sid, goal, _ in tony.moves(since) if sid in ids}  # the last ones
    tony.at = lambda pose, ids=range(1, 17): all(abs(tony.puppet.pos[i] - pose[i]) <= 2 for i in ids)
    tony.act = lambda move, **kw: tony.c.call("act", move=move, wait=True, timeout=30, **kw)["job"]
    return tony


def test_after_a_move_he_goes_into_his_stance_and_then_limp(shown):
    seen = bus.subscribe("moving", "moved")
    assert shown.act("bow")["state"] == "done" and shown.at(READY, LEGS)
    until(lambda: shown.at(SHOWN) and shown.torque() == 0)
    assert shown.c.job()["skill"] == "bow" and shown.c.state()["in_stance"]  # nobody hears about it, it is no job
    assert {ev.data["move"] for ev in iter(lambda: seen.get(0.1), None)} <= {"stand", "bow"} and not shown.c.state()["busy"]
    n = len(shown.moves())
    time.sleep(0.5)
    assert len(shown.moves()) == n  # and that was it
    assert shown.act("stand")["state"] == "done" and len(shown.moves()) == n  # he stands like that already


def test_he_keeps_his_knees_bent_while_more_is_to_come(shown):
    """Turning to somebody: a turn, a look at the picture, the next turn. No standing up in between."""
    assert BodyClient().act("turn_left", wait=True, hold_s=1.0)["state"] == "done"
    n = len(shown.moves())
    time.sleep(0.7)
    assert len(shown.moves()) == n and shown.torque() > 0
    until(lambda: shown.at(SHOWN) and shown.torque() == 0)


def test_he_waits_as_he_is_for_a_move_that_somebody_tries_in_the_simulator(shown):
    """Out of his stance and out of a gesture by the way he gets ready for it, and after a move he stays ready."""
    stay = lambda s: shown.c.call("stay", seconds=s, timeout=30)["job"]  # noqa: E731
    shown.puppet.pos.update(SHOWN)
    until(lambda: shown.c.state()["in_stance"])
    assert stay(0.8)["state"] == "done" and shown.at(READY)
    with pytest.raises(BodyError, match="busy"):
        BodyClient().aside("talk_beat_both")
    until(lambda: shown.at(SHOWN) and shown.torque() == 0)
    assert BodyClient().aside("talk_beat_both") and stay(0.8)["state"] == "done" and shown.at(READY)

    assert shown.act("bow")["state"] == "done"
    n = len(shown.moves())
    assert stay(0.8) is None
    time.sleep(0.6)
    assert len(shown.moves()) == n and shown.torque() == 16
    until(lambda: shown.at(SHOWN) and shown.torque() == 0)

    shown.c.call("act", move="bow")
    until(lambda: shown.c.state()["busy"])
    assert stay(5) is None and shown.act("bow")["state"] == "done"  # what he is asked for goes on, and he does not stay after it
    until(lambda: shown.at(SHOWN) and shown.torque() == 0, 4)


def test_in_his_stance_a_gesture_moves_his_arms_alone_and_for_the_rest_he_bends_his_knees_first(shown):
    shown.puppet.pos.update(SHOWN)
    until(lambda: shown.c.state()["in_stance"])
    began = time.monotonic()
    assert shown.act("wave")["state"] == "done"
    by = {sid: {goal for s, goal, _ in shown.moves(began) if s == sid} for sid in LEGS}
    assert by == {sid: {SHOWN[sid]} for sid in LEGS} and len(shown.told(began, ARMS)) == 6
    until(lambda: shown.at(SHOWN) and shown.torque() == 0)
    time.sleep(shown.c.call("aside", move="talk_beat_both")["ms"] / 1000)
    assert shown.at(SHOWN, LEGS)
    began = time.monotonic()
    shown.c.call("act", move="turn_left")
    knees = lambda: [goal for sid, goal, _ in shown.moves(began) if sid == 3]  # noqa: E731
    until(lambda: abs(shown.puppet.pos[3] - READY[3]) < 12)
    assert abs(knees()[0] - SHOWN[3]) < abs(knees()[0] - READY[3])  # gently, not in one go
    shown.c.stop()


@pytest.mark.parametrize("why", ["stop", "held", "somebody works with him", "his own frames", "asleep", "nobody showed him"])
def test_he_does_not_go_there(shown, why):
    if why == "nobody showed him":
        shown.stance.drop("test")
    with contextlib.ExitStack() as after:
        if why == "somebody works with him":
            lock = after.enter_context(open(robot_lock(), "a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        if why == "his own frames":  # a learning brain: tonyd only switches his motors off
            assert shown.c.play([{"ms": 100, "pos": {str(i): v for i, v in READY.items()}}])["state"] == "done"
        elif why == "stop":
            shown.c.call("act", move="wave")
            until(lambda: shown.torque() == 16)
            shown.c.stop(latch=True)
        else:
            assert shown.act("bow")["state"] == "done"
            shown.d.touch.held, shown.body.asleep = why == "held", why == "asleep"
        until(lambda: shown.torque() == 0)
        time.sleep(0.3)
        assert shown.torque() == 0 and not shown.at(SHOWN, LEGS)


def test_stand_like_this(shown):
    """His hands and knees are read as they are. It works after a stop, and nothing moves."""
    body, mine = BodyClient(), {**SHOWN, 3: 360, 11: 600}
    shown.c.stop(latch=True)
    shown.puppet.pos.update(mine)
    until(lambda: shown.body.senses.positions(max_age=0)[3] == 360)
    n, t = len(shown.moves()), time.monotonic()
    got = body.keep_stance()
    assert time.monotonic() - t < 0.6 and len(shown.moves()) == n and shown.stance.raw == mine
    assert got["changed"] == {"joint": "left knee", "deg": 7} and abs(got["since"] - time.time()) < 2 and got["tilt_deg"] < 3
    assert body.forget_stance() == {"now": "the one before"} and shown.stance.raw == SHOWN
    assert body.forget_stance() == {"now": "bent knees"} and shown.stance.raw is None
    with pytest.raises(BodyError, match="nothing to forget"):
        body.forget_stance()
    rows = json.loads(shown.stance.path.read_text())
    assert len(rows) == 2 and all(row["off"] for row in rows)  # what somebody's hands have found stays on the disk


def test_stand_like_this_means_the_pose_before_his_own_gestures(shown):
    """2026-12-23: "Okay, that's good. Save those servo positions now", and while he answered he talked with his hands."""
    mine = {**SHOWN, 3: 400, 11: 560}  # neither his stance nor the stand
    shown.puppet.pos.update(mine)
    until(lambda: shown.d.touch.held)
    until(lambda: not shown.d.touch.held)
    shown.c.call("aside", move="talk_beat_both")
    until(lambda: shown.at(SHOWN) and shown.torque() == 0, 8)
    time.sleep(0.2)
    BodyClient().keep_stance()
    assert shown.stance.raw == mine
    until(lambda: shown.at(mine) and shown.torque() == 0)  # and he goes back to it
    shown.c.call("aside", move="talk_beat_both")
    until(shown.torque)
    until(lambda: shown.at(mine) and shown.torque() == 0, 8)
    time.sleep(0.2)
    shown.puppet.pos.update({3: 380})  # hands again, too gently to be felt
    until(lambda: shown.c.joints()["raw"]["3"] == 380)
    BodyClient().keep_stance()
    assert shown.stance.raw == {**mine, 3: 380}


def test_not_like_this(shown):
    shown.c.play(frames(600, ms=1000), wait=False)
    until(lambda: shown.c.state()["busy"])
    with pytest.raises(BodyError, match="still moving"):
        BodyClient().keep_stance()
    shown.c.stop()
    until(lambda: not shown.c.state()["busy"])
    shown.puppet.tip(80, 0.3)
    until(lambda: shown.c.state()["lying"])
    with pytest.raises(BodyError, match="I'm lying"):
        BodyClient().keep_stance()
    shown.puppet.tip(0, 0.05)
    until(lambda: shown.c.state()["posture"] == "standing", 8)
    until(lambda: shown.body.senses.still_for() > 0.5, 8)
    read = shown.body.senses.positions
    now = itertools.count(700, 5)
    shown.body.senses.positions = lambda *a, **kw: {**read(), 8: next(now)}
    with pytest.raises(BodyError, match="somebody is moving me"):
        BodyClient().keep_stance()
    shown.body.senses.positions = lambda *a, **kw: {**read(), 8: None}
    with pytest.raises(BodyError, match="not all of my joints answer"):
        BodyClient().keep_stance()
    assert shown.stance.raw == SHOWN


def test_what_does_not_carry_him_is_put_aside(shown):
    """He falls out of it twice, all by himself."""
    warned = bus.subscribe("warn")
    fall = lambda: shown.d._tipped()  # noqa: E731
    fall()
    assert shown.stance.raw == SHOWN and warned.get(0.2) is None
    shown.d.tipped_t -= server.TIPPED_AGAIN_S  # a week ago
    fall()
    assert shown.stance.raw == SHOWN
    fall()
    assert shown.stance.raw is None and warned.get(1).data["kind"] == "stance"
    assert json.loads(shown.stance.path.read_text())[-1]["off"] == "he fell over twice"


@pytest.mark.parametrize("seconds, pushed", [(0.3, True), (1.4, False)])
def test_a_push_says_nothing_against_his_stance(shown, seconds, pushed):
    """Only when he falls out of it by himself, which begins slowly, it does not carry him. He knows which it was."""
    fell = bus.subscribe("fell")
    assert shown.act("stand")["state"] == "done"
    time.sleep(2.2)
    shown.puppet.hit = 2.5
    shown.puppet.tip(88, seconds)
    told = fell.get(8).data
    shown.c.stop()
    assert told["text"] == ("Someone pushed me over, backward." if pushed else "I lost my balance and fell backward.")
    assert (shown.d.tipped_t > 0) != pushed


def test_a_file_that_says_nothing_is_no_stance(tmp_path):
    stance = Stance(tmp_path / "stance.json")
    assert stance.raw is None and not stance.drop("x")
    for text in ("", "{}", "[1]", '[{"raw": {"1": 500}}]', json.dumps([{"raw": dict.fromkeys(range(1, 17), 1001)}])):
        stance.path.write_text(text)
        assert stance.raw is None, text
    stance.take(LAID)
    assert stance.raw == SHOWN == Stance(stance.path).raw
    with pytest.raises(ValueError, match="16 servos"):
        stance.take(Pose({3: 500}, 0.0, 0.0))


def test_which_pose_is_meant():
    a, b, c = (Pose({**SHOWN, 3: v}, 0.0, t) for v, t in ((300, 0.0), (400, 5.0), (404, 9.0)))
    shown = Shown()
    assert shown.meant(b) is b
    shown.begins(a)  # a gesture
    assert shown.meant(b) is a
    shown.begins(b)  # and one more
    shown.rests(b.raw)
    assert shown.meant(c) is a  # a limp joint may sink a little
    assert shown.meant(Pose({**SHOWN, 3: 420}, 0.0, 9.0)).raw[3] == 420  # that were hands
    assert shown.meant(Pose(b.raw, 0.0, MEANT_S + 1)).raw == b.raw
    shown.begins(None)  # something he was asked for
    assert shown.meant(c) is c


@needs_model
def test_with_a_body_and_weight_he_stands_in_it_and_everything_else_goes_on_from_there():
    (run_dir() / "user").mkdir(parents=True)
    Stance(run_dir() / "user/stance.json").take(LAID)
    with simulated("--world", "soft=0.9") as (_, c):
        until(lambda: c.state()["posture"] == "standing")
        assert c.call("act", move="stand", wait=True, timeout=30)["job"]["state"] == "done" and c.state()["in_stance"]
        until(lambda: not c.state(fresh=True)["torque_on"], 6)
        for move in ("wave", "bow", "turn_left"):
            job = c.call("act", move=move, wait=True, timeout=30)["job"]
            assert job["state"] == "done" and not job["params"]["recoveries"], job
            assert c.state(fresh=True)["in_stance"] == (move == "wave")
            until(lambda: not c.state(fresh=True)["torque_on"] and not c.state()["busy"], 8)
            assert c.state()["in_stance"] and c.state()["tilt_deg"] < 10
        with bus.subscribe("sim.truth") as truth:
            was = truth.get(2).data["forward_m"]
            bus.publish("sim.push", {"n": 9, "deg": 180})
            until(lambda: c.state()["lying"], 5)
            until(lambda: c.state()["in_stance"] and not c.state(fresh=True)["torque_on"], 30)
            assert c.job()["skill"] == "get_up" and c.job()["state"] == "done"
            while (now := truth.get(2)).t < time.time() - 0.4:
                pass
        really, thinks = now.data, c.state()["tether"]
        assert really["forward_m"] < was - 0.1  # that took him further back than lying down, and he knows it
        assert math.dist((100 * really["forward_m"], 100 * really["left_m"]), (thinks["ahead_cm"], thinks["left_cm"])) < 9
