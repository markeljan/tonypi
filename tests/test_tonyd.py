"""The body daemon on a simulated board: the real driver, protocol and servo timing, no physics."""

import contextlib
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from conftest import STAND, frames, needs_model, until

from tonypi.agent.brain import ACTIONS
from tonypi.core import bus
from tonypi.core.feed import BodyFeed
from tonypi.core.paths import run_dir
from tonypi.hal.proto import ACC_Z0
from tonypi.lab.calibration import Calibration
from tonypi.lab.moves import standing
from tonypi.tonyd import server
from tonypi.tonyd.client import TonydClient, TonydError
from tonypi.tonyd.leash import At, Leash, Step, older, risen
from tonypi.tonyd.senses import Senses
from tonypi.tonyd.studio import Studio, StudioError


def test_the_offline_agent_only_knows_what_the_body_can_do(tony):
    assert set(ACTIONS) - {"describe_view", "report_status", "stop"} <= set(tony.c.skills())


# ---- jobs -----------------------------------------------------------------------------------------------------------


def test_run_waits_and_reports(tony):
    job = tony.c.run("wave", 2)
    assert job["state"] == "done" and job["skill"] == "wave" and job["count"] == 2
    assert len(tony.arm()) == 2  # the whole move, once: only "*" motions repeat
    tony.puppet.temps[3] = 82
    until(lambda: tony.body.senses.temp[3] == 82)
    job = tony.c.run("squat")
    assert job["state"] == "failed" and "too hot" in job["said"][0]


def test_unknown_skill_and_count_clamp(tony):
    with pytest.raises(TonydError, match="don't know a move called 'fly'"):
        tony.c.run("fly")
    with pytest.raises(TonydError, match="ask for it with `act`"):  # there he gets up after a fall
        tony.c.run("bow")
    assert tony.c.run("turn_left", 99)["count"] == 5 and len(tony.arm()) == 10


def test_newest_preempts_and_stop_cancels(tony):
    first = tony.c.play(frames(900, ms=5000), wait=False)
    until(tony.arm)
    second = tony.c.play(frames(100, ms=5000), wait=False)
    until(lambda: tony.arm()[-1] == 100)
    assert tony.c.job(first["id"])["state"] == "cancelled"
    t = time.monotonic()
    tony.c.stop()
    until(lambda: not tony.c.state()["busy"])
    assert time.monotonic() - t < 0.3 and first["id"] != second["id"]
    assert tony.c.job(second["id"])["state"] == "cancelled" and set(tony.arm()) == {900, 100}


def test_a_command_and_a_stop_reach_the_servos_at_once(tony):
    t = time.monotonic()
    tony.c.play(frames(900, ms=3000), wait=False)
    first = until(lambda: next((at for at, kind, _ in list(tony.board.log) if kind == "move" and at > t), None))
    assert first - t < 0.03  # 3 ms on an idle machine
    time.sleep(0.1)
    t = time.monotonic()
    tony.c.stop()
    until(lambda: sum(kind == "stop" for at, kind, _ in list(tony.board.log)) == 16)
    assert max(at for at, kind, _ in tony.board.log if kind == "stop") - t < 0.05  # 9 ms: the servo bus needs 8
    until(lambda: not tony.puppet.servos.coming)
    where = tony.puppet.pos[8]
    time.sleep(0.2)
    assert 500 < where < 900 and tony.puppet.pos[8] == where  # it stands still halfway, it does not finish the frame


def catch(puppet, sid: int, at: float, times: int):
    """The joint hangs at `at` until its servo has let go this often."""
    advance, was_on, freed = puppet.advance, [False], [0]

    def step(t):
        on = puppet.servos.on[sid]
        freed[0] += was_on[0] and not on
        was_on[0] = on
        advance(t)
        if freed[0] < times and puppet.pos[sid] > at:
            puppet.pos[sid] = at

    puppet.advance = step


@pytest.mark.parametrize("sid,times", [(15, 1), (15, 2), (15, 3), (3, 1)])
def test_a_joint_that_is_caught_is_let_go_for_a_moment(tony, sid, times):
    """The right arm of the one get-up that failed on the real Tony hung half way. A leg carries him: not that one."""
    catch(tony.puppet, sid, 560, times)
    told = bus.subscribe("caught")
    long = [{"ms": 300, "pos": {**STAND, str(sid): 800}}] + [{"ms": 700, "pos": {**STAND, str(sid): 800}}] * 4
    job = tony.c.play(long)
    arrived = sid == 15 and times <= 2
    assert job["state"] == "done" and abs(tony.puppet.pos[sid] - (800 if arrived else 560)) < 5
    assert job["params"].get("caught") == ({"15": min(times, 2)} if sid == 15 else None)
    events = [ev.data for ev in iter(lambda: told.get(0.2), None)]
    assert [(ev["joint"], ev["goal"], ev["times"]) for ev in events] == [
        ("right shoulder", 800, n + 1) for n in range(min(times, 2) if sid == 15 else 0)]
    assert tony.torque() == 16  # nothing stays limp behind his back


@pytest.mark.parametrize("then", ["stop", "stand"])
def test_on_one_leg_his_ankle_answers_his_lean_until_something_else_is_wanted(tony, then):
    """The crane, asked for over the socket, plays with motion/balance.py: a stop or the next move ends it like any other."""
    told, cal = bus.subscribe("moving"), Calibration()
    ankle = lambda: next((goal for sid, goal, _ in reversed(tony.moves()) if sid == 2), None)  # noqa: E731
    with pytest.raises(TonydError, match="pose_crane"):
        tony.c.call("aside", move="pose_crane")  # not a gesture by the way
    job = tony.c.call("act", move="pose_crane", wait=False)["job"]
    plan = until(lambda: next((ev.data for ev in iter(lambda: told.get(0.1), None) if ev.data["move"] == "pose_crane"), None))
    assert plan["balance"] == "left" and len(plan["frames"]) > 10
    began, ends = time.monotonic(), np.cumsum([ms for ms, _ in plan["frames"]]) / 1000
    planned = lambda: plan["frames"][min(np.searchsorted(ends, time.monotonic() - began), len(ends) - 1)][1]["2"]  # noqa: E731
    leans = lambda: cal.to_deg(2, ankle()) - cal.to_deg(2, planned())  # noqa: E731
    time.sleep(0.5)
    before = leans()
    tony.puppet.tip(6, 0.2)  # backward
    until(lambda: leans() < before - 4)  # the ankle takes it off: fewer degrees, as tests/test_motion_balance.py says
    t = time.monotonic()
    if then == "stop":
        tony.c.stop()
        until(lambda: sum(kind == "stop" for at, kind, _ in list(tony.board.log)) == 16)
        assert max(at for at, kind, _ in tony.board.log if kind == "stop") - t < 0.05
        time.sleep(0.15)
        assert not tony.moves(after=t + 0.05)
    else:
        tony.puppet.tip(0, 0.1)
        assert tony.c.call("act", move="stand", timeout=20, wait=True)["job"]["state"] == "done"
    assert tony.c.job(job["id"])["state"] == "cancelled"


def test_frames_he_made_up_himself_may_ask_for_his_balance(tony):
    """Like a get-up of his own: the first frame is played as it is, and once his feet carry him both ankles answer."""
    told, cal, stand = bus.subscribe("moving"), Calibration(), standing()
    up = [{"ms": ms, "pos": {str(i): cal.to_pulse(i, deg) for i, deg in stand.items()}} for ms in (300, 1500)]
    for wrong in ({"balance": "hands"}, {"balance": ["left"]}, {"balance": "both", "balance_from": 2}):
        with pytest.raises(TonydError, match="balance"):
            tony.c.play(up, **wrong)
    tony.puppet.tip(6, 0.2)  # backward
    assert tony.c.play(up, balance="both", balance_from=1)["state"] == "done"
    first, then = told.get(1).data, told.get(1).data
    assert [ms for ms, _ in first["frames"]] == [300] and "balance" not in first
    assert [ms for ms, _ in then["frames"]] == [1500] and then["balance"] == "both"
    off = {sid: [cal.to_deg(sid, goal) - stand[sid] for s, goal, _ in tony.moves() if s == sid] for sid in (2, 3, 10, 11)}
    assert min(off[2]) < -4 and min(off[10]) < -4 and max(map(abs, off[3] + off[11])) < 0.2


def test_idle_relaxes_torque_but_never_early(tony, monkeypatch):
    """Going limp right as a step ends once dropped Tony mid-sway."""
    monkeypatch.setattr(server, "IDLE_RELAX_S", 0.6)
    tony.c.run("wave")
    ended = time.monotonic()
    time.sleep(0.35)
    assert tony.torque() == 16
    until(lambda: tony.torque() == 0)
    assert time.monotonic() - ended > 0.55 and not tony.d.torque_maybe_on


def test_told_to_end_in_the_middle_of_a_move_he_goes_limp(tony, caplog):
    """systemctl stop: from here on nobody watches how warm his servos get."""
    tony.c.play(frames(900, ms=5000), wait=False)
    until(lambda: tony.torque() == 16)
    tony.d.close()
    until(lambda: tony.torque() == 0)
    assert tony.d.recent[-1]["state"] == "cancelled"
    assert not [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not {"servo-reader", "worker", "housekeeping", "postman", "neck"} & {t.name for t in threading.enumerate()}


def answers(c: TonydClient) -> bool:
    """The socket is there a moment before anybody listens on it."""
    with contextlib.suppress(OSError, TonydError):
        return bool(c.state())
    return False


@contextlib.contextmanager
def simulated(*args: str, **env: str):
    """The daemon as a program of its own, like on the robot: its process and a client."""
    p = subprocess.Popen([sys.executable, "-m", "tonypi.tonyd.server", "--sim", *args], text=True, stderr=subprocess.PIPE,
                         env={**os.environ, **env})
    try:
        with contextlib.closing(TonydClient()) as c:
            until(lambda: answers(c), 20)
            yield p, c
    finally:
        p.kill()


def test_a_simulated_tony_keeps_to_his_own_folder_and_systemctl_stop_ends_him_without_an_error(tmp_path):
    with simulated("--puppet", HOME=str(tmp_path)) as (p, c):
        assert c.play(frames(520, 500))["state"] == "done"
        p.terminate()
        assert "Traceback" not in p.communicate(timeout=10)[1] and p.returncode == 0
        assert len((run_dir() / "user/jobs.jsonl").read_text().splitlines()) == 1 and not list(tmp_path.iterdir())


@needs_model
@pytest.mark.parametrize("start", ["on_back", "face_down", "on_side"])
def test_asked_to_stand_he_gets_up_from_the_floor(start):
    """Everything at once, with a body in MuJoCo on a carpet. On 2026-12-23 every part passed its own tests and he could
    not get up: half way he was told his lying pose again."""
    with simulated("--start", start) as (_, c):
        until(lambda: c.state()["lying"])
        job = c.call("act", move="stand", wait=True, timeout=60)["job"]
        assert job["state"] == "done" and job["params"]["got_up_first"], job
        assert c.state()["tilt_deg"] < 10


@needs_model
def test_on_his_knees_his_arms_are_free_and_his_legs_rest():
    """He kneels, talks with his hands without getting up, and gets up before he does something with his legs. Whoever
    shoves him over there sees him get up by himself."""
    from tonypi.core.client import BodyClient

    with simulated() as (_, c):
        until(lambda: c.state()["posture"] == "standing")
        assert c.call("act", move="kneel", wait=True, timeout=30)["job"]["state"] == "done"
        until(lambda: not c.state(fresh=True)["torque_on"], 6)
        now = c.state()
        assert now["posture"] == "kneeling" and not now["lying"] and "kneeling" in BodyClient().context()
        time.sleep(c.call("aside", move="talk_beat_both")["ms"] / 1000)
        assert c.state(fresh=True)["torque_on"] == 6 and c.state()["posture"] == "kneeling"  # his arms, not his legs
        job = c.call("act", move="wave", wait=True, timeout=30)["job"]
        assert job["state"] == "done" and not job["params"]["got_up_first"] and c.state()["posture"] == "kneeling"
        shoulder = lambda: BodyClient().now().joints[7]  # noqa: E731
        hangs = shoulder()
        c.call("act", move="left_arm_up")
        until(lambda: abs(shoulder() - hangs) > 150, 5)
        c.stop(latch=False)
        job = c.call("act", move="kneel", wait=True, timeout=30)["job"]  # "arms down"
        assert job["state"] == "done" and abs(shoulder() - hangs) < 25 and c.state()["posture"] == "kneeling"
        bus.publish("sim.push", {"n": 9, "deg": 0})
        until(lambda: c.state()["lying"], 5)
        until(lambda: c.state()["posture"] == "standing" and not c.state()["busy"], 25)
        assert c.job()["skill"] == "get_up" and c.job()["state"] == "done"


@needs_model
def test_something_new_half_way_up_or_deep_in_a_bow():
    """He gets up first, and out of a bow he goes straight on. Before, he refused both and stayed bent as he was."""
    with simulated("--start", "on_back") as (_, c):
        until(lambda: c.state()["lying"])
        up = c.call("act", move="get_up")["job"]
        until(lambda: c.state()["tilt_deg"] < 60 or c.job(up["id"])["state"] != "running", 30)
        assert (half_way := c.job(up["id"]))["state"] == "running", half_way
        bow = c.call("act", move="bow")["job"]
        until(lambda: (now := c.state())["job"] and now["job"]["id"] == bow["id"] and now["tilt_deg"] > 24, 20)
        wave = c.call("act", move="wave", wait=True, timeout=30)["job"]
        assert [c.job(up["id"])["state"], c.job(bow["id"])["state"], wave["state"]] == ["done", "cancelled", "done"], wave
        assert not wave["params"]["got_up_first"] and not wave["params"]["recoveries"] and c.state()["tilt_deg"] < 10


def test_torque_left_on_by_somebody_is_switched_off(tony, monkeypatch):
    monkeypatch.setattr(server, "WATCH_S", 0.3)
    tony.puppet.servos.on[7] = True
    until(lambda: tony.torque() == 0, 8)


def test_no_automatic_settle(tony, monkeypatch):
    """After a raw job tonyd neither stands Tony up nor settles him, it only goes limp."""
    monkeypatch.setattr(server, "IDLE_RELAX_S", 0.1)
    tony.c.run("turn_left")
    until(lambda: tony.torque() == 0)
    time.sleep(0.2)
    assert len(tony.arm()) == 2


def test_tilt_guard_of_raw_jobs_is_opt_in(tony):
    tony.c.play(frames(700, 500, ms=400), wait=False)
    tony.puppet.tip(-50, 0.3)
    until(lambda: not tony.c.state()["busy"])
    assert tony.c.job()["state"] == "done" and 40 < tony.c.job()["max_tilt_deg"] < 56
    tony.puppet.tip(0, 0.01)
    until(lambda: tony.body.tilt_deg() < 5, 8)
    tony.c.play(frames(700, 500, ms=2000), wait=False, guard_tilt_deg=35)
    tony.puppet.tip(-50, 0.3)
    until(lambda: not tony.c.state()["busy"])
    job = tony.c.job()
    assert job["state"] == "failed" and "35 degrees" in job["said"][0] and job["seconds"] < 1
    until(lambda: tony.torque() == 0, 0.05)  # the servo bus needs a few ms for all 16


def test_play_frames_runs_as_a_job(tony, monkeypatch):
    monkeypatch.setattr(server, "IDLE_RELAX_S", 0.1)
    job = tony.c.play(frames(700, 600))
    assert job["skill"] == "_play" and job["state"] == "done" and job["max_tilt_deg"] < 2
    assert tony.arm() == [700, 600]
    until(lambda: tony.torque() == 0)


def test_pose_hold_keeps_torque(tony, monkeypatch):
    monkeypatch.setattr(server, "IDLE_RELAX_S", 0.1)
    tony.c.pose({"8": 900}, ms=100, hold_s=0.7)
    time.sleep(0.4)
    assert tony.puppet.servos.on[8] and tony.arm() == [900]
    until(lambda: not tony.puppet.servos.on[8])


def test_bad_frames_are_refused(tony):
    for bad in ([], [{"ms": 5, "pos": {"1": 500}}], [{"ms": 300, "pos": {"17": 500}}],
                [{"ms": 300, "pos": {"1": 1200}}], [{"ms": 300}]):
        with pytest.raises(TonydError):
            tony.c.play(bad)
    assert not tony.moves()


def test_his_cables_limit_how_far_he_walks(tony):
    c = tony.c
    assert c.call("tether")["tether"] | {"looking": False} == {
        "on": True, "max_steps": 10, "walked": 0, "away_cm": 0, "ahead_cm": 0, "left_cm": 0, "turned_deg": 0, "looking": False}
    c.run("walk_forward", 5)
    with pytest.raises(TonydError, match="50 cm from where my cables"):
        c.run("walk_forward", 5)
    c.run("walk_backward", 5)  # home again, and out once more
    c.run("walk_forward", 2)
    assert c.state()["tether"] | {"looking": False} == {
        "on": True, "max_steps": 10, "walked": 12, "away_cm": 10, "ahead_cm": 10, "left_cm": 0, "turned_deg": 0,
        "looking": False}
    c.call("tether", reset=True)
    assert c.state()["tether"]["away_cm"] == 0
    c.call("tether", on=False)
    c.run("walk_forward", 5)
    c.run("walk_forward", 5)
    assert not c.state()["tether"]["on"]


def test_his_cables_do_not_wind_around_him(tmp_path):
    leash, left = Leash(tmp_path / "tether.json", tmp_path / "leash.json"), Step(turn_deg=15)
    for _ in range(2):
        leash.check(left, 4)
        leash.moved(left, 4, 5.0, True, 57.0)
    with pytest.raises(ValueError, match="129 degrees to the left"):
        leash.check(left, 1)
    leash.check(Step(turn_deg=-15), 5)  # back is free
    leash.moved(Step(), 1, 2.0, True, 20.0)  # his feet slipped in a dance: still no further, but back
    with pytest.raises(ValueError):
        leash.check(left, 1)
    leash.check(Step(turn_deg=-15), 1)
    again = Leash(tmp_path / "tether.json", tmp_path / "leash.json")  # tonyd was started again
    assert again.public()["turned_deg"] == 134
    again.change(on=False)
    again.check(left, 5)


def test_his_cables_end_in_the_middle_of_a_move_too(tmp_path):
    leash = Leash(tmp_path / "tether.json", tmp_path / "leash.json")
    assert not leash.strained(At(0.3, -0.39)) and leash.strained(At(0.3, -0.41))  # half a metre from his place
    leash.x = 0.45
    assert not leash.strained(At(0.54)) and leash.strained(At(0.56))  # there he has some room left to turn round
    leash.change(on=False)
    assert not leash.strained(At(3.0))


def test_he_knows_less_and_less_where_he_is(tmp_path):
    leash, step = Leash(tmp_path / "tether.json", tmp_path / "leash.json"), Step(0.05)
    went = leash.moved(step, 4, 1.0, False, 0.0)  # stopped after one of four steps
    assert went == pytest.approx((0.05, 0, 0))
    assert leash.public() == {"on": leash.set["on"], "max_steps": 10, "walked": 1, "away_cm": 5, "ahead_cm": 5, "left_cm": 0,
                              "turned_deg": 0}
    leash.moved(Step(turn_deg=15), 5, 6.0, True, 90.0)  # a turn carries him off as much as a step may miss
    assert leash.public()["walked"] == 6
    assert leash.moved(step, 2, 2.0, True, 0.0) == pytest.approx((0.1, 0, 0))  # ahead of him, and that is to the left now
    assert (round(leash.x, 2), round(leash.y, 2)) == (0.05, 0.1)
    leash.moved(Step(), 1, 9.0, True, 0.0, [(0.27, 0.0)])  # he fell on his face: further on
    assert (round(leash.x, 2), round(leash.y, 2)) == (0.05, 0.37)
    leash.moved(Step(), 1, 9.0, True, 0.0, [(-0.03, 0.0)] * 3)
    with pytest.raises(ValueError, match="not sure enough"):
        leash.check(step, 1)
    leash.check(Step(-0.05), 2)  # home
    leash.seen()  # the desk camera: he is on his place and his cables are loose
    leash.check(step, 1)
    assert leash.public()["walked"] == 0 and leash.public()["left_cm"] == 28
    with pytest.raises(ValueError, match="too far"):
        leash.check(step, 5)


def test_a_fall_takes_him_the_way_he_faced_half_way_round(tmp_path):
    """Pushed over backward to the left he comes to lie turned to the right, and stands up like that."""
    leash = Leash(tmp_path / "tether.json", tmp_path / "leash.json")
    back = risen(["get_up_back"], fell=True)
    assert back < risen(["get_up_back"], fell=False) < 0  # he lies down with his feet ahead of him
    went = leash.moved(Step(), 1, 5.0, True, -60.0, [(back, -30.0)])
    assert went == pytest.approx((back * math.cos(math.radians(30)), -back * math.sin(math.radians(30)), -60.0))


def test_where_he_is_in_the_middle_of_a_move_is_what_counts_when_it_is_over(tmp_path):
    leash, step = Leash(tmp_path / "tether.json", tmp_path / "leash.json"), Step(0.05)
    leash.heading = 3.0
    leash.moved(step, 2, 2.0, True, 90.0)
    leash.heading = 93.0
    assert leash.now(100.0) == pytest.approx((*leash.at[:2], 97.0))  # hands turn him
    fell, way = [(-0.19, 40.0)], At(0.07, 0.01, 5.0)
    now = leash.now(112.0, 107.0, way, fell)
    leash.moved(step, 2, 9.0, True, leash.since(112.0), fell, At(turned=leash.since(107.0)).then(way))
    assert now == pytest.approx(leash.at)


def test_turning_often_carries_him_off(tmp_path):
    leash = Leash(tmp_path / "tether.json", tmp_path / "leash.json")
    assert Step(0.003, 0.0, 0.3).goes and not Step(seconds=4).goes  # stepping on the spot does, and a wave does not
    for way in (1, -1) * 10:
        leash.moved(Step(-0.004 - 0.004 * way, 0.0, 12.0 * way, 2.1), 4, 8.4, True, 48.0 * way)
    assert leash.public() | {"on": True} == {"on": True, "max_steps": 10, "walked": 80, "away_cm": 32, "ahead_cm": -29,
                                             "left_cm": -13, "turned_deg": 0}


def test_after_push_ups_he_stands_a_little_ahead(tmp_path):
    leash = Leash(tmp_path / "tether.json", tmp_path / "leash.json")
    leash.moved(older("push_ups"), 1, 13.0, True, 0.0)  # his feet slide back into the plank
    leash.moved(Step(), 1, 8.0, True, 0.0, [(risen(["get_up_front"], fell=False), 0.0)])
    assert round(leash.x, 2) == 0.13 and round(leash.y, 2) == 0


def test_put_on_his_feet_by_hand_he_may_walk_again(tony):
    tony.d.leash.x = 0.5
    tony.d.touch.feed = lambda *a: [("set_down", {"text": "down"})]
    until(lambda: tony.d.leash.x == 0, 2)


def test_stop_latch_refuses_motion_until_unlatched(tony):
    c = tony.c
    c.call("stop", latch=True)
    with pytest.raises(TonydError, match="stop latch"):
        c.run("wave")
    assert c.state()["stop_latched"] and until(lambda: BodyFeed().latest().latched)
    c.unlatch()
    assert c.run("wave")["state"] == "done"
    c.stop()  # a plain stop doesn't latch
    assert c.run("wave")["state"] == "done"


def test_a_stuck_caller_blocks_nobody(tony):
    """Someone subscribed to events and stopped reading."""
    import socket

    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(tony.c.path)
    s.sendall(b'{"op": "subscribe"}\n')
    for _ in range(600):  # far more than a socket buffer
        tony.d.emit("job", filler="x" * 1000)
    t = time.monotonic()
    tony.c.run("wave", wait=False)
    until(tony.arm)
    assert time.monotonic() - t < 0.2


# ---- records --------------------------------------------------------------------------------------------------------


def test_a_job_is_known_from_the_moment_it_is_asked_for(tony):
    """Also while it waits for the one before it: a get-up is finished first. Before, it was unknown until it began."""
    state = lambda job: tony.c.job(job["id"])["state"]  # noqa: E731
    with tony.d.body_lock:  # his body is still busy
        first = tony.c.play(frames(700, 500), wait=False)
        assert state(first) == "queued"
        second = tony.c.play(frames(600, 500), wait=False)
        assert state(first) in ("queued", "cancelled") and state(second) == "queued"
    until(lambda: state(second) == "done")
    assert state(first) == "cancelled" and not tony.d.unfinished


def test_finished_jobs_are_logged_and_answered_by_id(tony):
    c = tony.c
    first = c.run("wave", label="exp-1")
    assert first["t_start"] and first["t_end"] >= first["t_start"] and first["lying_after"] is False
    assert first["end_tilt_deg"] < 2 and first["hottest_after"][2] == 35 and first["battery_mv"] == 11500
    assert first["label"] == "exp-1"
    second = c.play(frames(700, 600, ms=300))
    assert second["params"]["frames"] == 2 and second["params"]["ms"] == 600 and len(second["params"]["hash"]) == 10
    assert second["hottest_before"][2] == 35
    assert c.job()["id"] == second["id"] and c.job(first["id"])["label"] == "exp-1"
    with pytest.raises(TonydError, match="no job"):
        c.job(9999)
    until(lambda: server.JOBS_LOG.exists() and len(server.JOBS_LOG.read_text().splitlines()) == 2)
    lines = [json.loads(x) for x in server.JOBS_LOG.read_text().splitlines()]
    assert [x["id"] for x in lines] == [first["id"], second["id"]] and lines[0]["state"] == "done"
    assert "frames" not in lines[1]  # the keyframes themselves stay out of the log
    assert server.Tonyd._last_logged_id() == second["id"]  # a restarted tonyd goes on counting


def test_cancelled_and_failed_jobs_are_recorded_too(tony):
    tony.c.play(frames(900, ms=5000), wait=False)
    until(tony.arm)
    tony.c.stop()
    until(lambda: not tony.c.state()["busy"])
    assert tony.c.job()["state"] == "cancelled"
    tony.puppet.temps[3] = 82
    until(lambda: tony.body.senses.temp[3] == 82)
    assert tony.c.run("squat")["state"] == "failed" and tony.c.job()["said"]


def test_job_trace_is_opt_in(tony):
    assert tony.c.run("wave")["trace"] is None
    job = tony.c.play(frames(700, 500, ms=150), trace=True)
    rows = [json.loads(x) for x in Path(job["trace"]).read_text().splitlines()]
    assert rows[0]["job"] == job["id"] and rows[0]["hz"] == server.TRACE_HZ
    assert len(rows) > 5 and rows[1]["tilt"] < 2 and len(rows[1]["gyro"]) == 3


# ---- what anybody can read or hear ----------------------------------------------------------------------------------


def test_every_sample_is_in_shared_memory_while_he_moves(tony):
    feed = BodyFeed()
    tony.c.play(frames(700, 500, ms=300), wait=False)
    seen = [s for s, _ in zip(feed.stream(1), range(50))]
    assert [s.seq for s in seen] == list(range(seen[0].seq, seen[0].seq + 50))
    assert any(s.busy and s.move == "_play" and s.goals[7] == 700 for s in seen)
    assert max(s.joints[7] for s in seen) > 550  # measured on the way, not only commanded
    assert max(s.joint_age[7] for s in seen[10:]) < 0.12 and seen[-1].battery_mv == 11500


def test_the_end_of_a_move_is_an_event(tony):
    with bus.subscribe("moved") as moved:
        job = tony.c.run("wave", label="x")
        ev = moved.get(1)
    assert ev.data["job"] == job["id"] and ev.data["move"] == "wave" and ev.data["result"] == "done"
    assert ev.data["label"] == "x" and ev.data["t_end"] >= ev.data["t_start"]
    with bus.subscribe("moved") as moved:
        tony.c.run("walk_forward", 2)
        tony.c.play(frames(540, ms=40), wait=True)
        assert [moved.get(1).data["went_cm"] for _ in range(2)] == [[10.0, 0.0], None]  # nobody knows about his own frames


def test_hands_are_felt(tony, monkeypatch):
    from tonypi.tonyd import touch

    monkeypatch.setattr(touch, "SETTLE_S", 0.4)
    time.sleep(0.4)
    with bus.subscribe("felt") as felt:
        tony.puppet.pos[16] = 620.0  # somebody lifts his right arm
        ev = felt.get(2)
        assert ev.topic == "felt.limb_moved" and ev.data["parts"] == ["right arm"]
        until(lambda: BodyFeed().latest().held)
        assert felt.get(2).topic == "felt.set_down"
        until(lambda: not BodyFeed().latest().held)
        tony.puppet.tip(-30, 0.8)
        assert felt.get(2).topic == "felt.tilted"


def test_a_joint_posed_by_hand_is_where_the_hand_left_it(tony):
    tony.c.play(frames(540, ms=100), wait=True, hold_s=30)
    until(lambda: tony.c.joints()["held"]["8"] == 540)
    tony.c.call("torque", ids=[8], on=False)
    until(lambda: not tony.puppet.servos.on[8])  # before that it would go back to 540
    tony.puppet.pos[8] = 520.0
    until(lambda: tony.c.joints()["raw"]["8"] == 520)
    assert tony.c.joints()["held"]["8"] == 520  # not the 540 it was told before


def test_mode_follows_what_happens(tony, monkeypatch):
    monkeypatch.setattr(server, "RESTING_S", 0.5)
    until(lambda: BodyFeed().latest().mode == "resting", 5)
    tony.c.play(frames(600, ms=300), wait=False)
    until(lambda: BodyFeed().latest().mode == "active")
    until(lambda: not tony.c.state()["busy"] and BodyFeed().latest().mode == "resting", 5)
    bus.publish("heard", {"text": "Tony?"})  # a word wakes him too
    until(lambda: BodyFeed().latest().mode == "active")


# ---- cameras --------------------------------------------------------------------------------------------------------


def test_state_and_no_camera(tony):
    st = tony.c.state(fresh=True)
    assert st["battery_mv"] == 11500 and st["hottest"][2] == 35 and st["camera"]["ok"] is False
    assert st["torque_on"] == 0 and st["temps"]["1"] == 35 and st["imu_age_s"] < 0.1
    with pytest.raises(TonydError, match="camera"):
        tony.c.snapshot()


@pytest.mark.parametrize("seen,told", [((True, True, False, False, True), [False, True]), ((False,), [False])])
def test_camera_lost_and_back_are_announced(seen, told):
    from tonypi.tonyd.camera import Camera

    said, cam = [], Camera()
    cam.on_change = said.append
    for ok in seen:  # opened fine at startup is no news, and a loss is told once
        cam._set_connected(ok)
    assert said == told


def test_a_camera_missing_from_the_start_is_told_once_somebody_hears_it(monkeypatch):
    from tonypi.tonyd import camera

    now, said, cam = [0.0], [], camera.Camera()
    monkeypatch.setattr(camera, "time", NS(monotonic=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s)))
    cam._open, cam._running = lambda: None, True

    def told(ok):
        said.append((ok, now[0]))
        cam._running = False

    cam.on_change = told
    cam._loop()
    assert said == [(False, pytest.approx(camera.HEARD_S, abs=4))]


def test_camera_changes_reach_subscribers(tony):
    with bus.subscribe("warn") as warn:
        tony.d._camera_changed(False)
        ev = warn.get(1)
    assert ev.data["kind"] == "camera" and "can't see" in ev.data["text"]


# ---- brains writing their own moves ---------------------------------------------------------------------------------

STEP = [{"ms": 300, "pos": {"4": 620, "12": 380}}, {"ms": 300, "pos": {"4": 600, "12": 400}}]


def test_user_motion_and_skill_round_trip(tony):
    c = tony.c
    r = c.call("motion_save", name="my_step", frames=STEP, description="test step")
    assert r["frames"] == 2 and not r["overrides_default"]
    assert any(m["name"] == "my_step" and m["source"] == "user" for m in c.call("motions")["motions"])
    assert c.call("motion_get", name="my_step")["frames"] == STEP
    # a factory motion copied verbatim (it carries the absent grippers 17/18) saves fine
    wave = c.call("motion_get", name="wave")["frames"]
    assert any("17" in f["pos"] for f in wave)
    assert c.call("motion_save", name="my_wave", frames=wave)["frames"] == len(wave)
    with pytest.raises(TonydError, match="no motion"):
        c.call("skill_save", name="shuffle", motions=["nope"])
    c.call("skill_save", name="shuffle", motions=["*my_step"], description="shuffle forward")
    assert c.call("skills")["details"]["shuffle"]["source"] == "user"
    assert c.run("shuffle", 1)["state"] == "done" and (4, 620, 300) in tony.moves()
    # under the name of a library move it is still only what `run` plays
    c.call("skill_save", name="bow", motions=["*my_step"])
    assert c.call("skills")["details"]["bow"]["motions"] == ["*my_step"] and c.run("bow")["state"] == "done"
    assert not any(m.name == "my_step" for m in tony.body.book.resolve("bow"))
    c.call("skill_delete", name="bow")
    assert c.call("skills")["details"]["bow"]["source"] == "library"


def test_calibration_trim_and_limits(tmp_path):
    st = Studio(tmp_path)
    cal = st.set_calibration(trim={"4": 12, "12": -8}, limits={"8": [200, 800]})
    assert st.to_servo(cal, {4: 600, 12: 400, 8: 950, 1: 1000}) == {4: 612, 12: 392, 8: 800, 1: 1000}
    cal = st.set_calibration(trim={"4": 0}, limits={"8": None})
    assert cal == {"trim": {12: -8}, "limits": {}}
    with pytest.raises(StudioError):
        st.set_calibration(trim={"4": 500})


def test_user_skills_reach_the_servos_with_the_trim(tony):
    c = tony.c
    c.call("motion_save", name="tiny_step", frames=[{"ms": 20, "pos": {"4": 600}}])
    c.call("skill_save", name="tiny_walk_in_place", motions=["*tiny_step"])
    c.call("calibration", trim={"4": 10})
    assert c.run("tiny_walk_in_place", 3)["state"] == "done"
    assert [m[:2] for m in tony.moves()] == [(4, 610)]  # told once, it goes there and holds on
    until(lambda: abs(BodyFeed().latest().joints[3] - tony.puppet.pos[4] + 10) <= 1)  # what is read is in motion space


# ---- the sense of balance -------------------------------------------------------------------------------------------


def senses():
    s = Senses(NS(imu_listeners=[]))
    s.acc_z0 = 0.0  # the samples below come from a perfect accelerometer
    return s


def test_lying_on_both_sides_he_measures_the_zero_point_of_his_accelerometer(tmp_path):
    """2026-12-22: on pictures from both sides he leaned 1.2 degrees back, and this sensor said 1.4 forward."""
    file, off = tmp_path / "accelerometer.json", 0.08
    s = Senses(NS(imu_listeners=[]), file)

    def rest(seconds, x, z):
        for _ in range(round(seconds * 100)):
            s.on_imu(NS(t=(s.t or 0.0) + 0.01, accel=(x, 0.0, z + off), gyro=(-1.05, 0.0, -0.37)))

    rest(3, 0.02, -1.0)
    rest(1, 0.12, 0.99)
    assert s.acc_z0 == ACC_Z0  # one side and a moment on the other say nothing
    rest(2, 0.12, 0.99)
    assert s.acc_z0 == pytest.approx(off, abs=0.006)
    rest(3, -1.0, 0.0)
    assert s.tilt < 0.4 and s.flat.keys() == {"on_back", "face_down"}
    s._keep()
    assert Senses(NS(imu_listeners=[]), file).acc_z0 == pytest.approx(s.acc_z0, abs=0.001)
    file.write_text("{")  # broken off: he starts all the same
    assert Senses(NS(imu_listeners=[]), file).acc_z0 == ACC_Z0


def test_gyro_heading_learns_bias_while_still_and_integrates_turns():
    s, t = senses(), 0.0
    s.bias = [0.0, 0.0, 0.0]
    for _ in range(500):  # still at a bias of +1 deg/s on X
        t += 0.01
        s.on_imu(NS(t=t, gyro=(1.0, 0.0, 0.0), accel=(-1.0, 0.0, 0.0)))
    assert abs(s.bias[0] - 1.0) < 0.05 and s.heading == 0.0
    s.moving = True
    for _ in range(100):  # 1 s at -9 deg/s above bias = 9 deg to the left
        t += 0.01
        s.on_imu(NS(t=t, gyro=(-8.0, 0.0, 0.0), accel=(-1.0, 0.0, 0.0)))
    assert abs(s.heading - 9.0) < 0.5  # + = left


def test_fused_tilt_ignores_short_accelerometer_spikes_but_follows_real_leans():
    s, t = senses(), 0.0
    s.bias, s.moving = [0.0, 0.0, 0.0], True

    def feed(n, accel, gyro=(0.0, 0.0, 0.0)):
        nonlocal t
        for _ in range(n):
            t += 0.01
            s.on_imu(NS(t=t, accel=accel, gyro=gyro))

    feed(50, (-1.0, 0.0, 0.0))
    assert s.tilt < 1
    feed(20, (-0.6, 0.0, 0.9))  # 0.2 s arm-swing jolt: the raw tilt says ~56 deg, the body didn't rotate
    assert s.tilt_raw > 50 and s.tilt < 15
    feed(100, (-1.0, 0.0, 0.0))
    # a real 45 deg lean: the gyro rotates about Y over 0.5 s, and the accelerometer agrees
    ahead = []
    for i in range(50):
        ang = math.radians(45 * (i + 1) / 50)
        feed(1, (-math.cos(ang), 0.0, math.sin(ang)), gyro=(0.0, -90.0, 0.0))
        ahead.append((s.tilt, s.ahead, s.tilt_rate))
    assert 35 < s.tilt < 55
    lean, ahead, rate = ahead[24]
    assert ahead - lean == pytest.approx(90 / 7, abs=2) and rate == pytest.approx(90, abs=5)  # it sees where he is going


def on_his_board(s, seconds, pitch=lambda t: 0.0, zero=0.0, coarse=True):
    """What Tony's sensor sends while he pitches (degrees, + = forward): the y axis in steps, its zero point off."""
    worst = 0.0
    for _ in range(round(seconds * 100)):
        t = s.t = (s.t or 0.0)
        a, rate = math.radians(pitch(t + 0.01)), -(pitch(t + 0.01) - pitch(t)) / 0.01 + zero
        gyro = (-1.05, 15.625 * round(rate / 15.625) if coarse else rate, -0.37)
        s.on_imu(NS(t=t + 0.01, accel=(-math.cos(a), 0.0, math.sin(a)), gyro=gyro))
        worst = max(worst, abs(math.degrees(math.atan2(s.up[2], -s.up[0])) - math.degrees(a)))
    return worst


@pytest.mark.parametrize("zero", [0.0, 7.0, 9.0, -11.0])
def test_standing_still_he_does_not_seem_to_lean_whatever_his_coarse_gyro_reads(zero):
    s = senses()
    on_his_board(s, 1.0, zero=2.8)
    s.moving = zero < 0  # also while a motion plays that only holds him
    on_his_board(s, 3.0, zero=zero)  # it warmed up: 9 reads as 15.6 all the time
    assert on_his_board(s, 2.0, zero=zero) < 0.5 and s.ahead < 0.5
    assert s.gyro == (0.0, 0.0, 0.0) and s.still_for() > 1.9  # so a fall is over when it is over, and he gets up
    assert s.heading == 0.0 and s.bias[0] == pytest.approx(-1.05) and s.bias[2] == pytest.approx(-0.37)


def test_zero_points_that_have_moved_far_are_found_at_rest():
    s, t = senses(), 0.0
    for _ in range(900):
        t += 0.01
        s.on_imu(NS(t=t, accel=(-1.0, 0.0, 0.0), gyro=(4.0, 15.625, -5.0)))
    assert s.tilt < 0.1 and s.bias[0] == pytest.approx(4.0, abs=0.1) and s.bias[2] == pytest.approx(-5.0, abs=0.1)
    assert 7.7 < s.bias[1] < 8.0  # half a step: the least that reads as 15.6


def test_while_he_moves_he_learns_the_zero_point_of_the_coarse_axis():
    s, sway = senses(), lambda t: 8 * math.sin(4.5 * t)
    on_his_board(s, 1.0, zero=6.0)
    s.moving = True
    on_his_board(s, 6.0, sway, zero=6.0)
    assert on_his_board(s, 3.0, sway, zero=6.0) < 2.0 and s.bias[1] == pytest.approx(6.0, abs=2.5)


def test_a_fine_gyro_is_taken_at_its_word():
    s = senses()
    on_his_board(s, 6.0, zero=3.0, coarse=False)
    assert s.step == [0.0, 0.0, 0.0] and s.bias[1] == pytest.approx(3.0, abs=0.1)
    s.moving = True
    assert on_his_board(s, 1.0, lambda t: 20 * (t - 6.0), zero=3.0, coarse=False) < 0.5  # he tips evenly: no rest
    assert s.gyro[1] == pytest.approx(-20, abs=0.5)


def test_lying_he_is_still_although_his_coarse_gyro_flickers():
    s, rnd = senses(), random.Random(1)
    on_his_board(s, 1.5, lambda t: max(0.0, 180 * (t - 1)), zero=7.9)  # onto his face; lying it reads 15.6
    s.bias[1] = 0.3  # the fall confused it
    on_his_board(s, 1.3, lambda t: 90.0, zero=7.9)
    assert s.still_for() > 0.8
    for _ in range(150):  # he rocks a little, and now and then it reads one step
        s.on_imu(NS(t=s.t + 0.01, accel=(rnd.uniform(-0.04, 0.04), 0.0, 1.0),
                    gyro=(rnd.uniform(-3, 1), 15.625 * (rnd.random() < 0.15), -0.37)))
    assert s.still_for() > 1


def test_a_trembling_floor_does_not_keep_him_from_lying_still():
    s = senses()
    on_his_board(s, 1.5, lambda t: min(0.0, 180 * (1 - t)))  # onto his back
    for i in range(150):  # ten little kicks a second
        z, x = (-0.8, -8.4) if i % 10 == 0 else (-1.0, -1.05)
        s.on_imu(NS(t=s.t + 0.01, accel=(0.0, 0.0, z), gyro=(x, 0.0, -0.37)))
    assert s.still_for() > 1
    for _ in range(20):  # somebody turns him
        s.on_imu(NS(t=s.t + 0.01, accel=(0.0, 0.0, -1.0), gyro=(11.0, 0.0, -0.37)))
    assert s.still_for() < 0.05


def test_one_broken_frame_does_not_make_a_fine_gyro():
    s = senses()
    on_his_board(s, 1.0, zero=9.0)
    s.on_imu(NS(t=s.t + 0.01, accel=(-1.0, 0.0, 0.0), gyro=(-1.05, 3.3, -0.37)))
    assert s.step[1] == 15.625
    on_his_board(s, 1.0, zero=9.0)
    assert s.tilt < 0.5


def test_joint_positions_are_ready_without_waiting(tony):
    t = time.monotonic()
    got = tony.body.joints()
    assert time.monotonic() - t < 0.005 and set(got["raw"].values()) == {500}
    tony.board.mute.add(5)  # a servo that stops answering is not reported with an old position
    until(lambda: tony.body.senses.raw[5] is None or tony.body.joints()["raw"][5] is None, 3)
    assert tony.body.joints()["raw"][6] == 500


def test_who_does_not_need_him_any_more_hangs_up(tony):
    def threads() -> tuple:  # one for each connection here, and one there
        names = [t.name for t in threading.enumerate()]
        return sum("(_client)" in n for n in names), sum("(_read)" in n for n in names)

    assert tony.c.call("ping")["pong"]
    was, path = threads(), tony.c.path
    closed, listens = TonydClient(path), TonydClient(path, on_event=print)
    assert closed.call("ping")["pong"] and TonydClient(path).call("ping")["pong"]  # the second one is only dropped
    until(lambda: listens._sock is not None)
    closed.close()
    listens.close()
    until(lambda: threads() == was)
    assert closed.call("ping")["pong"]  # it can still be used


def test_whoever_waits_on_a_connection_that_ends_hears_so_at_once(tony):
    said = []

    def wait() -> None:
        try:
            tony.c.act("squat", 3)
        except TonydError as e:
            said.append(str(e))

    waits = threading.Thread(target=wait)
    waits.start()
    until(lambda: tony.d.doing is not None)
    tony.c.close()
    waits.join(1)
    assert said == ["connection to tonyd lost"]


def test_too_many_connections_do_not_end_him(tony, monkeypatch):
    accept, sleep, full = server.socket.socket.accept, time.sleep, [2]

    def crowded(self):
        if full[0]:
            full[0] -= 1
            raise OSError(24, "Too many open files")
        return accept(self)

    monkeypatch.setattr(server.socket.socket, "accept", crowded)
    monkeypatch.setattr(server.time, "sleep", lambda s: sleep(min(s, 0.01)))
    for _ in range(2):  # he already waits for the first one with the real accept
        assert TonydClient(tony.c.path).call("ping")["pong"]
    assert full == [0]


def test_window_gives_the_last_seconds_as_arrays(tony):
    tony.c.play(frames(700, 500, ms=200))
    a = BodyFeed().window(0.3)
    assert 20 <= len(a) <= 35 and a["joints"].shape[1] == 16 and np.all(np.diff(a["mono"]) > 0)


def test_the_first_words_of_a_new_brain_are_answered(tony):
    assert tony.c.call("ping")["pong"]
    names = {m["name"]: m for m in tony.c.call("moves")["moves"]}
    assert names["nod"]["ok"] and not names["shake_head"]["ok"] and "pan servo" in names["shake_head"]["why"]
    assert STAND and names["wave"]["description"]
