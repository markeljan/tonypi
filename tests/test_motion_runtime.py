"""Everyday jobs: when they may start, what a guard does, and the one recovery a job gets. Above: the logic with fake
senses. Below: the same daemon on the simulated board, so timing and protocol are real."""

import math
import threading
import time
from types import SimpleNamespace

import pytest
from conftest import FakeSenses, until

from tonypi import config
from tonypi.core import bus
from tonypi.motion.gait import stand
from tonypi.motion.library import Frame, Motion
from tonypi.motion.recovery import TRIES, recovery
from tonypi.tonyd import body as body_module
from tonypi.tonyd import server, touch
from tonypi.tonyd.body import EVERYDAY_TILT, POSTURE_TILT, Body
from tonypi.tonyd.leash import At, Leash, Step
from tonypi.tonyd.motor import IDS
from tonypi.tonyd.server import Tonyd


@pytest.fixture
def everyday(tmp_path):
    robot = Body.__new__(Body)
    robot.cancelled, robot.abort_reason, robot._guard, robot._everyday = threading.Event(), None, None, False
    robot.overtaken = robot.rising = False
    robot._tripping, robot.asleep, robot.senses, robot.report = threading.Lock(), False, FakeSenses(), body_module.Report()
    robot.halts, robot.limps = [], []
    robot.motor = SimpleNamespace(halted=False, playing="step", halt=lambda freeze=True: robot.halts.append(freeze),
                                  limp=lambda: robot.limps.append(True), ready=lambda: None)
    robot.board = SimpleNamespace(battery_mv=11500)
    robot.studio = SimpleNamespace(calibration=lambda: {"trim": {}, "limits": {}}, user_dir=tmp_path)
    robot.notify, robot.in_hands = lambda topic, **data: None, lambda: False
    robot.legs = SimpleNamespace(at=At(), lost_t=0.0)
    robot._eeprom_t = time.monotonic()  # just checked
    robot._sleep = lambda s: not robot.cancelled.is_set()
    names = {"walk_forward": ["start", "step", "end"]}
    motion = lambda n: Motion(n, [Frame(20, {1: 500})])  # noqa: E731
    ends = {"lie_down": "lying", "push_ups": "lying", "kneel": "kneeling"}
    robot.book = SimpleNamespace(resolve=lambda name, count=1: [motion(n) for n in names.get(name, [name] * count)],
                                 ends=lambda name: ends.get(name, "standing"),
                                 is_way_down=lambda name: name in ("lie_down", "kneel"),
                                 is_aside=lambda name: name == "wave", degrees=lambda raw: robot.senses.joints,
                                 step=lambda name: Step(0.05) if name == "walk_forward" else None,
                                 recovery=lambda state: ["get_up_front" if state.up[2] > 0 else "get_up_back"]
                                 if abs(state.up[2]) > 0.35 else None)
    calls = []

    def motions(moves, say, guard_tilt=None):
        calls.append(([m.name for m in moves], guard_tilt))
        robot.abort_reason = None
        return True

    robot._motions = motions
    return robot, calls


def scripted(robot, calls, fn):
    """_motions that records the call and then does what the test says."""

    def motions(moves, say, guard_tilt=None):
        calls.append(([m.name for m in moves], guard_tilt))
        robot.abort_reason = None
        return fn(moves[0].name)

    robot._motions = motions


quiet = lambda text: None  # noqa: E731


@pytest.mark.parametrize("reason", ["cancelled", "stale_imu", "missing_imu", "low_battery", "unknown_battery", "hot", "missing_temp"])
def test_everyday_refuses_unsafe_start_without_playing(everyday, reason):
    robot, calls = everyday
    if reason == "cancelled":
        robot.cancelled.set()
    elif reason == "stale_imu":
        robot.senses.age = 2.0
    elif reason == "missing_imu":
        robot.senses.age = None
    elif reason == "low_battery":
        robot.board.battery_mv = 10899
    elif reason == "unknown_battery":
        robot.board.battery_mv = None
    elif reason == "hot":
        robot.senses.temp[1] = 70
    elif reason == "missing_temp":
        robot.senses.temp[16] = None
    with pytest.raises(ValueError):
        robot.perform("walk_forward", 1, quiet)
    assert calls == [] and not robot._everyday


def test_everyday_runs_resolved_segments_with_tilt_guard(everyday):
    robot, calls = everyday
    assert robot.perform("walk_forward", 1, quiet)
    assert calls == [(["start"], 40), (["step"], 40), (["end"], 40)] and robot.report.segments == 3


def test_on_his_knees_he_gestures_and_gets_up_before_anything_else(everyday):
    robot, calls = everyday
    said, told = [], []
    robot.notify = lambda topic, **data: told.append(topic)
    robot.book.recovery = recovery

    def moved(name):
        robot.senses.kneel() if name == "kneel" else None
        if name == "get_up_kneeling":
            robot.senses.joints = stand()
        return True

    scripted(robot, calls, moved)
    assert robot.perform("kneel", 1, said.append) and calls == [(["kneel"], POSTURE_TILT)]
    assert robot.posture() == "kneeling" and not robot.lying() and not robot.on_his_feet()
    assert robot.perform("wave", 1, said.append) and calls[1:] == [(["wave"], 40)] and robot.posture() == "kneeling"
    assert robot.perform("kneel", 1, said.append) and "already on my knees" in said[0]
    assert calls[2:] == [(["stand"], 40)] and robot.posture() == "kneeling"  # only his arms come down
    assert robot.perform("walk_forward", 1, said.append)
    assert [names[0] for names, _ in calls[3:]] == ["get_up_kneeling", "start", "step", "end"]
    assert robot.report.got_up_first and robot.report.recoveries == 0 and "fell" not in told
    robot.senses.kneel()
    calls.clear()
    assert robot.perform("stand", 1, said.append, aside=True) and calls == [(["stand"], 40)]  # only his arms come down
    robot.senses.kneel()
    calls.clear()
    assert robot.perform("stand", 1, said.append) and calls[0][0] == ["get_up_kneeling"]
    robot.senses.kneel()
    robot.in_hands = lambda: True
    with pytest.raises(ValueError, match="holding"):
        robot.perform("walk_forward", 1, said.append)


def test_lying_down_has_no_tilt_guard_and_is_done_once(everyday):
    robot, calls = everyday
    said = []

    def down(name):
        robot.senses.lie(-0.97)
        return True

    scripted(robot, calls, down)
    assert robot.perform("lie_down", 1, said.append) and calls == [(["lie_down"], None)] and not said
    assert robot.perform("lie_down", 1, said.append) and len(calls) == 1 and "already" in said[0]
    assert robot.report.recoveries == 0


def test_push_ups_end_on_the_floor_and_he_gets_up_to_do_them_again(everyday):
    robot, calls = everyday
    robot.book.recovery = recovery

    def moved(name):
        if name == "push_ups":
            robot.senses.lie(0.97)
        elif name.startswith("get_up"):
            robot.senses.tilt = 0
        return True

    scripted(robot, calls, moved)
    assert robot.perform("push_ups", 3, quiet) and calls == [(["push_ups"], None)]  # not from the floor again
    assert robot.posture() == "lying" and robot.report.recoveries == 0
    assert robot.perform("push_ups", 1, quiet) and [names for names, _ in calls[1:]] == [["get_up_front"], ["push_ups"]]


def test_cancel_during_segment_never_recovers(everyday):
    robot, calls = everyday

    def cancelled(name):
        robot.cancelled.set()
        robot.abort_reason, robot.senses.tilt = "tilt", 90
        return False

    scripted(robot, calls, cancelled)
    assert not robot.perform("walk_forward", 1, quiet)
    assert len(calls) == 1 and robot.report.recoveries == 0


@pytest.mark.parametrize("reason", ["hot", "low_battery", "no_imu", None])
def test_non_tilt_failure_never_recovers(everyday, reason):
    robot, calls = everyday

    def failed(name):
        robot.abort_reason = reason
        return False

    scripted(robot, calls, failed)
    assert not robot.perform("walk_forward", 1, quiet)
    assert len(calls) == 1


def fall_at(robot, name, times=1):
    """`name` falls the first `times` times, get-ups work."""
    left = [times]

    def play(what):
        if what.startswith("get_up"):
            robot.senses.tilt = 0
        elif what == name and left[0]:
            left[0] -= 1
            robot.abort_reason, robot.senses.tilt = "tilt", 90
            return False
        return True

    return play


def test_tilt_recovers_once_then_retries_only_interrupted_segment(everyday):
    robot, calls = everyday
    scripted(robot, calls, fall_at(robot, "step"))
    assert robot.perform("walk_forward", 1, quiet)
    assert [names for names, _ in calls] == [["start"], ["step"], ["get_up_front"], ["step"], ["end"]]
    assert robot.report.recoveries == 1 and robot.report.segments == 3 and not robot.report.got_up_first


def test_repeated_tilt_exhausts_single_recovery_budget(everyday):
    robot, calls = everyday
    scripted(robot, calls, fall_at(robot, "step", times=2))
    assert not robot.perform("walk_forward", 1, quiet)
    assert [names[0] for names, _ in calls] == ["start", "step", "get_up_front", "step"]


def test_a_start_from_the_floor_uses_up_the_recovery(everyday):
    robot, calls = everyday
    robot.senses.lie(-0.97)
    robot.senses.peak = 97.0
    scripted(robot, calls, fall_at(robot, "step"))
    assert not robot.perform("walk_forward", 1, quiet)
    assert [names[0] for names, _ in calls] == ["get_up_back", "start", "step"]
    assert robot.report.got_up_first and robot.report.recoveries == 0 and robot.senses.peak is None


@pytest.mark.parametrize("z,name", [(0.97, "get_up_front"), (-0.97, "get_up_back")])
def test_get_up_uses_measured_orientation_then_checks_upright(everyday, z, name):
    robot, calls = everyday
    robot.senses.lie(z)
    scripted(robot, calls, fall_at(robot, ""))
    assert robot.perform("get_up", 1, quiet)
    assert calls == [([name], None)]


def test_get_up_failure_to_become_upright_is_not_success(everyday):
    robot, calls = everyday
    robot.senses.lie(0.97)
    assert not robot.perform("get_up", 1, quiet)
    assert calls == [(["get_up_front"], None)] * TRIES


def test_each_try_is_chosen_from_how_he_lies_then(everyday):
    robot, calls = everyday
    robot.senses.lie(0.97)
    told = []
    robot.notify = lambda topic, **data: told.append((topic, data))

    def play(name):
        if name == "get_up_front":
            robot.senses.lie(-0.97)  # it rolled him over
        else:
            robot.senses.tilt = 3
        return True

    scripted(robot, calls, play)
    assert robot.perform("get_up", 1, quiet)
    assert [names[0] for names, _ in calls] == ["get_up_front", "get_up_back"]
    assert [t for t, _ in told] == ["fell", "recovered"] and told[1][1]["tries"] == 2 and robot.report.recoveries == 0


def test_he_does_not_struggle_in_somebodys_arms(everyday, monkeypatch):
    robot, calls = everyday
    robot.senses.lie(-1)
    robot.senses.still_for = lambda: 0.1
    clock = iter(range(1000))
    monkeypatch.setattr(body_module.time, "monotonic", lambda: next(clock))
    with pytest.raises(ValueError, match="holding or moving me"):
        robot.recover(quiet)
    assert calls == []


def test_get_up_refuses_when_no_get_up_fits(everyday):
    robot, calls = everyday
    robot.senses.up = [-math.cos(math.radians(90)), math.sqrt(0.99), 0.1]  # flat on his side
    with pytest.raises(ValueError, match="no get-up that fits"):
        robot.perform("get_up", 1, quiet)
    assert calls == []


def test_a_sagged_body_just_straightens_up(everyday):
    robot, calls = everyday
    robot.book.recovery = lambda state: None  # motion/recovery.py: less than 35 degrees is not lying
    robot.senses.up = [-math.cos(math.radians(30)), 0.0, math.sin(math.radians(30))]

    def play(name):
        robot.senses.tilt = 3
        return True

    scripted(robot, calls, play)
    assert robot.perform("get_up", 1, quiet)
    assert [names[0] for names, _ in calls] == ["ready"]


@pytest.mark.parametrize("battery_mv, hot, why", [
    (10_800, {}, "my battery is down to 10.80 V"), (None, {}, "how full my battery is"),
    (12_000, {6: 72}, "my left elbow has a temperature of 72 C"), (12_000, {11: None}, "the temperature of my right knee")])
def test_he_says_why_he_does_not_move(everyday, battery_mv, hot, why):
    robot, calls = everyday
    robot.board.battery_mv = battery_mv
    for servo, temp in hot.items():
        robot.senses.temp[servo] = temp
    with pytest.raises(ValueError, match=why):
        robot.perform("wave", 1, quiet)
    assert calls == []


def test_everyday_guard_scope_clears_on_preflight_exception(everyday):
    robot, _ = everyday
    robot.board.battery_mv = 10800
    with pytest.raises(ValueError, match="battery"):
        robot.perform("walk_forward", 1, quiet)
    assert not robot._everyday


def test_completed_falling_segment_is_not_replayed(everyday):
    robot, calls = everyday

    def play(name):
        robot.senses.tilt = 90 if name == "step" else 0
        return True

    scripted(robot, calls, play)
    assert robot.perform("walk_forward", 1, quiet)
    assert [names for names, _ in calls] == [["start"], ["step"], ["get_up_front"], ["end"]]


def test_failed_recovery_never_resumes_original_motion(everyday):
    robot, calls = everyday

    def play(name):
        robot.abort_reason, robot.senses.tilt = "tilt", 90
        return False

    scripted(robot, calls, play)
    assert not robot.perform("walk_forward", 1, quiet)
    assert [names[0] for names, _ in calls] == ["start", "get_up_front"]


def test_cancellation_during_get_up_prevents_success(everyday):
    robot, calls = everyday
    robot.senses.lie(0.97)

    def play(name):
        robot.cancelled.set()
        robot.senses.tilt = 0
        return True

    scripted(robot, calls, play)
    assert not robot.perform("get_up", 1, quiet)
    assert robot.cancelled.is_set() and len(calls) == 1


def test_a_newer_job_waits_until_he_has_got_up(everyday):
    robot, calls = everyday
    robot.senses.lie(0.97)

    def play(name):
        robot.cancel()  # half way up
        assert not robot.cancelled.is_set() and not robot.halts
        robot.senses.tilt = 0
        return True

    scripted(robot, calls, play)
    with pytest.raises(ValueError, match="cancelled"):
        robot.perform("wave", 1, quiet)
    assert [names for names, _ in calls] == [["get_up_front"]] and robot.senses.tilt == 0 and robot.cancelled.is_set()


def test_temperature_rise_at_fall_prevents_get_up(everyday):
    robot, calls = everyday

    def play(name):
        robot.abort_reason, robot.senses.tilt = "tilt", 90
        robot.senses.temp = dict.fromkeys(IDS, 70)
        return False

    scripted(robot, calls, play)
    with pytest.raises(ValueError, match="temperature"):
        robot.perform("walk_forward", 1, quiet)
    assert len(calls) == 1


@pytest.mark.parametrize("count", [True, False, 0, 6, -1, 1.5, "2", None])
def test_everyday_submit_rejects_invalid_count_before_touching_body(count):
    with pytest.raises(ValueError, match="count"):
        Tonyd.__new__(Tonyd).submit("walk_forward", count, everyday=True)


def test_everyday_submit_rejects_custom_frames_before_touching_body():
    with pytest.raises(ValueError, match="learning"):
        Tonyd.__new__(Tonyd).submit("wave", frames=[{"ms": 20, "pos": {1: 500}}], everyday=True)


def test_everyday_submit_honors_stop_latch_before_queueing(everyday):
    robot, _ = everyday
    daemon = Tonyd.__new__(Tonyd)
    daemon.body, daemon.stop_latched = robot, True
    with pytest.raises(ValueError, match="stop latch"):
        daemon.submit("walk_forward", everyday=True)
    assert not robot.cancelled.is_set()


def test_everyday_submit_honors_tether_before_queueing(everyday, tmp_path):
    robot, _ = everyday
    daemon = Tonyd.__new__(Tonyd)
    daemon.body, daemon.stop_latched, daemon.leash = robot, False, Leash(tmp_path / "tether.json", tmp_path / "leash.json")
    daemon.leash.x = 0.5
    with pytest.raises(ValueError, match="where my cables"):
        daemon.submit("walk_forward", everyday=True)
    assert not robot.cancelled.is_set()


def test_servo_calibration_drift_refuses_before_motion(everyday):
    robot, calls = everyday
    robot._eeprom_t = -1e9
    robot.servo_calibration = lambda: config.eeprom() | {3: {"offset": 7, "limits": [0, 1000]}}
    with pytest.raises(ValueError, match=r"servo 3 \(EEPROM calibration\)"):
        robot.perform("wave", 1, quiet)
    robot.servo_calibration = config.eeprom
    assert robot.perform("wave", 1, quiet)
    robot.servo_calibration = None  # not read again for every move
    assert robot.perform("wave", 1, quiet) and len(calls) == 2


@pytest.mark.parametrize("deg", [53, 35])
def test_propped_up_on_his_arm_he_gets_up_first(everyday, monkeypatch, deg):
    robot, calls = everyday
    robot.senses.tilt = deg

    def play(name):
        robot.senses.tilt = 0
        return True

    scripted(robot, calls, play)
    robot.in_hands = lambda: True
    with pytest.raises(ValueError, match="holding me"):
        robot.perform("wave", 1, quiet)
    robot.in_hands = lambda: False
    robot.senses.still_for = lambda: 0.5  # nobody told, but he does not come to rest
    with monkeypatch.context() as m, pytest.raises(ValueError, match="holding or moving me"):
        m.setattr(body_module.time, "monotonic", iter(range(1000)).__next__)
        robot.perform("wave", 1, quiet)
    assert calls == []
    robot.senses.still_for = lambda: 1.5
    assert robot.perform("wave", 1, quiet)
    assert [names for names, _ in calls] == [["get_up_front"], ["wave"]] and robot.report.got_up_first


def test_out_of_a_bow_he_goes_straight_on(everyday):
    robot, calls = everyday
    robot.book.degrees = lambda raw: stand() | {"left_hip_pitch": stand()["left_hip_pitch"] - 30}
    robot.senses.still_for = lambda: 0.0
    robot.senses.tilt = 30  # to the front, like his joints: a foot is flat on the floor
    assert robot.perform("wave", 1, quiet) and calls == [(["wave"], EVERYDAY_TILT)] and not robot.report.got_up_first
    robot.senses.up = [-math.cos(math.radians(30)), 0.5, 0.0]  # as far, but to the side: he tips over
    assert not robot.on_his_feet()
    robot.senses.tilt = 45
    robot.book.degrees = lambda raw: stand() | {"left_hip_pitch": stand()["left_hip_pitch"] - 45}
    assert not robot.on_his_feet()  # nothing he does every day bends him that far


# ---- the guards, on every IMU sample --------------------------------------------------------------------------------


def guarded(robot, everyday=True, tilt=EVERYDAY_TILT):
    robot._guard = body_module.Guard((1, 2), tilt, everyday)
    return robot


@pytest.mark.parametrize("battery", [10899, None])
def test_low_battery_midmotion_stops_unloads_and_never_recovers(everyday, battery):
    robot, calls = everyday
    robot.board.battery_mv = battery
    guarded(robot)._check()
    assert robot.abort_reason == "low_battery" and robot.halts == [True] and robot.limps == [True]
    robot._check()  # once is enough
    assert len(robot.halts) == 1 and calls == []


def test_raw_jobs_do_not_mind_the_battery(everyday):
    robot, _ = everyday
    robot.board.battery_mv = 10800
    guarded(robot, everyday=False, tilt=None)._check()
    assert robot.abort_reason is None


def test_cancellation_takes_precedence_over_low_battery(everyday):
    robot, _ = everyday
    robot.board.battery_mv, robot.motor.halted = 10800, True
    guarded(robot)._check()
    assert robot.abort_reason is None and robot.limps == []


def test_a_hot_servo_of_the_move_stops_it_and_another_one_does_not(everyday):
    robot, _ = everyday
    robot.senses.temp[9] = 84
    guarded(robot)._check()
    assert robot.abort_reason is None
    robot.senses.temp[2] = 83
    robot._check()
    assert robot.abort_reason == "hot" and robot.limps == [True]


def test_a_lean_past_the_guard_must_last_but_a_fall_is_seen_coming(everyday):
    robot, _ = everyday
    told = []
    robot.notify = lambda topic, **data: told.append(topic)
    robot.senses.tilt, robot.senses.ahead = 42, 42
    guarded(robot)
    for _ in range(29):
        robot._check()
    robot.senses.tilt = 39
    robot._check()  # he caught himself
    robot.senses.tilt = 42
    for _ in range(29):
        robot._check()
    assert robot.abort_reason is None
    robot._check()
    assert robot.abort_reason == "tilt"
    robot.abort_reason = None
    guarded(robot)
    robot.senses.tilt, robot.senses.ahead = 20, 47  # only 20 degrees, but going over
    robot._check(), robot._check()
    assert robot.abort_reason is None
    robot._check()
    assert robot.abort_reason == "tilt" and told == ["falling", "falling"]


def test_the_last_drop_onto_his_hands_is_no_fall(everyday):
    """150 degrees/s at 50 degrees, on every way to his knees: it looks as if he went right over."""
    robot, _ = everyday
    robot.senses.tilt, robot.senses.ahead = 52, 90
    guarded(robot, tilt=POSTURE_TILT)
    for _ in range(40):
        robot._check()
    assert robot.abort_reason is None
    robot.senses.tilt = 89  # flat on his face
    for _ in range(30):
        robot._check()
    assert robot.abort_reason == "tilt"


def test_a_servo_is_told_only_what_is_new():
    from tonypi.tonyd.motor import FAR_COUNTS, Motor

    sent, at = [], {1: 500, 2: 500}
    board = SimpleNamespace(move=lambda ms, pos: sent.append((ms, dict(pos))), stop=lambda ids: None,
                            torque=lambda ids, on: None)
    motor = Motor(board, SimpleNamespace(raw=at, moving=False))

    def told(ms, one, two):
        sent.clear()
        assert motor.send(ms, {1: one, 2: two})
        return list(sent)

    assert told(400, 500, 510) == [(400, {1: 500, 2: 510})]
    assert told(50, 500, 520) == [(50, {2: 520})]  # joint 1 holds on by itself
    assert told(900, 500, 520) == []  # a pause
    at[2] = 520 - FAR_COUNTS - 1
    assert told(900, 500, 520) == []  # it is still on its way
    motor._due[2] -= 1.0  # and now it should have been there long ago: that frame got lost, or something is in the way
    assert told(900, 500, 520) == [(49, {2: 520})]  # at a good pace, however long the pause is
    at[2] = 520
    motor.halt()  # the servos now hold where they were stopped
    motor.ready()
    assert told(400, 500, 520) == [(400, {1: 500, 2: 520})]
    motor.torque([1], False)
    assert told(400, 500, 520) == [(400, {1: 500})]
    motor.limp()
    assert told(400, 500, 520) == [(400, {1: 500, 2: 520})]


def test_a_slow_joint_is_not_a_caught_one():
    from tonypi.tonyd.motor import CAUGHT_READINGS, CAUGHT_S, Motor

    let_go, raw, raw_t = [], {8: 500}, {8: 0.0}
    board = SimpleNamespace(move=lambda ms, pos: None, stop=lambda ids: None, torque=lambda ids, on: let_go.append(ids))
    motor = Motor(board, SimpleNamespace(raw=raw, raw_t=raw_t, moving=False))
    assert motor.send(20, {8: 900})
    late = motor._due[8] + CAUGHT_S + 0.01

    def readings(*counts):
        for c in counts:
            raw[8], raw_t[8] = c, max(raw_t[8], late) + 0.05
            motor._free(raw_t[8])

    readings(*range(600, 700, 10))  # an arm lifts a load: far behind, but it comes closer
    assert not let_go
    readings(*[700] * CAUGHT_READINGS)
    assert not let_go  # the first of them was still closer than the one before
    readings(700)
    assert let_go == [[8]]


@pytest.mark.parametrize("age", [0.4, None])
def test_a_lost_sense_of_balance_ends_guarded_moves(everyday, age):
    robot, _ = everyday
    robot.senses.age = age
    guarded(robot)._check_imu()
    assert robot.abort_reason == "no_imu" and robot.halts == [True] and robot.limps == []  # stands still, holds


# ---- the whole daemon on the simulated board ------------------------------------------------------------------------


def move(name, *arm, ms=300):
    return Motion(name, [Frame(ms, {**dict.fromkeys(IDS, 500), 8: a}) for a in arm])


@pytest.fixture
def library(tony, monkeypatch):
    """Three small segments for a walk, and get-ups that put the puppet back on its feet."""
    moves = {"walk_forward": [move("start", 510), move("step", 520, 530, ms=700), move("end", 540)], "wave": [move("wave", 700, 500)],
             "get_up_front": [move("get_up_front", 610)], "get_up_back": [move("get_up_back", 620)]}
    monkeypatch.setattr(tony.body.book, "resolve", lambda name, count=1: moves[name])
    monkeypatch.setattr(tony.body, "check_eeprom", lambda max_age_s=0: None)
    tony.lib = moves
    return tony


@pytest.mark.parametrize("latch", [False, True])
def test_stop_after_dequeue_before_worker_start_does_not_restart_motion(library, latch):
    tony = library
    tony.d.body_lock.acquire()
    try:
        job = tony.d.submit("wave", everyday=True)
        until(tony.d.queue.empty)  # the worker has it and waits for the body
        tony.d.stop(latch=latch)
    finally:
        tony.d.body_lock.release()
    assert job.finished.wait(1) and job.state == "cancelled" and tony.body.cancelled.is_set()
    assert tony.d.current is None and not tony.moves()


def how_it_went(tony, name):
    return tony.d.record.of(name, tony.body.book.version(name))


def test_he_counts_how_his_moves_go_on_his_body(library):
    """On 2026-12-24 the simulator said 62 of 64 for one leg, and his body fell both times."""
    from tonypi.tonyd.record import Record

    tony, record = library, library.d.record
    for _ in range(2):
        tony.c.call("execute", skill="wave", wait=True)
    tony.c.call("execute", skill="wave")
    until(lambda: tony.d.current)
    tony.c.stop(latch=False)  # says nothing about the move
    until(lambda: not tony.c.state()["busy"])
    until(lambda: how_it_went(tony, "wave") == {"done": 2, "fell": 0})
    assert how_it_went(tony, "bow") is None
    record.count("wave", "made anew", fell=True)
    assert Record(record.path).of("wave", "made anew") == {"done": 0, "fell": 1} and how_it_went(tony, "wave") is None


def test_a_push_during_a_walk_is_caught_and_he_goes_on(library):
    tony = library
    tony.c.call("tether", on=False)
    with bus.subscribe("falling", "fell", "recovered", "moved") as told:
        tony.c.call("execute", skill="walk_forward")
        until(lambda: 520 in tony.arm())
        t = time.monotonic()
        tony.puppet.tip(-85, 0.5)
        let_go = until(lambda: next((at for at, kind, _ in list(tony.board.log) if kind == "torque" and at > t), None))
        until(lambda: tony.body.senses.tilt > 80)
        until(lambda: 610 in tony.arm())
        tony.puppet.tip(0, 0.25)
        until(lambda: not tony.c.state()["busy"], 6)
        events = [told.get(1) for _ in range(4)]
    job = tony.c.job()
    assert job["state"] == "done" and job["params"]["recoveries"] == 1 and job["max_tilt_deg"] > 80
    assert tony.arm() == [510, 520, 610, 520, 530, 540]  # the interrupted segment once more, then the rest
    assert let_go - t < 0.4  # soft before he is on the floor
    assert [ev.topic for ev in events] == ["falling", "fell", "recovered", "moved"]
    assert events[1].data["text"] == "I fell forward during walk forward."
    until(lambda: how_it_went(tony, "walk_forward") == {"done": 0, "fell": 1})


def test_peak_tilt_covers_all_segments(library):
    tony = library
    tony.c.call("tether", on=False)
    tony.c.call("execute", skill="walk_forward")
    until(lambda: 510 in tony.arm())
    tony.puppet.tip(-15, 0.05)
    until(lambda: tony.body.senses.tilt > 10)
    tony.puppet.tip(0, 0.05)
    until(lambda: not tony.c.state()["busy"])
    assert tony.c.job()["state"] == "done" and 10 <= tony.c.job()["max_tilt_deg"] < 20  # rounded: 10.04 is 10.0


def knock_over(tony, monkeypatch, hit=2.5, seconds=0.4):
    monkeypatch.setattr(touch, "SETTLE_S", 0.4)
    time.sleep(0.3)
    tony.puppet.hit = hit
    tony.puppet.tip(88, seconds)


@pytest.mark.parametrize("zero", [2.8, 9.0])
def test_he_gets_up_after_a_fall_nobody_asked_about(library, monkeypatch, zero):
    tony = library
    tony.board.gyro_zero[1] = zero  # 9: warmed up, his pitch gyro says 15.6 degrees/s while he lies still
    knock_over(tony, monkeypatch)
    until(lambda: tony.d.current, 5)
    assert tony.d.current.label == "reflex" and tony.d.current.skill == "get_up" and tony.body.senses.still_for() >= 1
    until(lambda: 620 in tony.arm())
    tony.puppet.tip(0, 0.25)
    until(lambda: not tony.c.state()["busy"], 5)
    assert tony.c.job()["state"] == "done" and 620 in tony.arm()


@pytest.mark.parametrize("why", ["stopped", "stopped on the floor", "latched", "posed by hand", "laid down", "picked up",
                                 "switched off"])
def test_he_stays_down_when_stopped_or_in_somebodys_hands(library, monkeypatch, why):
    tony = library
    if why in ("stopped", "latched"):
        tony.c.stop(latch=why == "latched")
    elif why == "posed by hand":
        tony.c.call("torque", ids=[1, 2], on=False)
    elif why == "switched off":
        monkeypatch.setattr(server, "SELF_RIGHT", False)
    knock_over(tony, monkeypatch, *((1.0, 2.0) if why == "laid down" else ()))
    until(lambda: tony.c.state()["lying"], 5)
    if why == "stopped on the floor":
        tony.c.stop()
    elif why == "picked up":  # carried around before he has lain still, then laid down somewhere else
        tony.puppet.hit = 1.0
        for deg in (45, 88):
            tony.puppet.tip(deg, 1.5)
            time.sleep(1.5)
    time.sleep(1.8)
    assert not tony.arm() and not tony.c.state()["busy"]
    if why.startswith("stopped") or why == "laid down":  # until somebody asks for a move
        with bus.subscribe("fell") as told:
            tony.c.call("execute", skill="wave")
            until(lambda: 620 in tony.arm())
            assert told.get(0.1) is None  # he has said so already, or it was no fall


def test_he_stays_down_when_he_lay_down(library, monkeypatch):
    tony = library
    tony.lib["lie_down"] = [move("lie_down", 630, ms=900)]
    with bus.subscribe("moving", "falling", "fell") as told:
        tony.c.call("execute", skill="lie_down")
        until(lambda: 630 in tony.arm())
        knock_over(tony, monkeypatch, seconds=0.3)  # harder than he ever lies down
        until(lambda: not tony.c.state()["busy"])
        assert tony.c.job()["state"] == "done" and tony.c.job()["lying_after"]
        time.sleep(1.8)
        assert not tony.c.state()["busy"] and tony.arm() == [630]
        assert told.get(1).data["to_floor"] and told.get(0.1) is None
        tony.c.call("execute", skill="wave")
        until(lambda: 620 in tony.arm())
        tony.puppet.tip(0, 0.25)
        until(lambda: 700 in tony.arm())
        assert [told.get(1).topic for _ in range(2)] == ["moving", "moving"]  # no fall: he lay there because he wanted to


@pytest.mark.parametrize("then", ["wave", "stop"])
def test_what_he_is_asked_while_he_gets_up_comes_after_it(library, then):
    tony = library
    tony.lib["get_up_back"] = [move("get_up_back", 620, 640, ms=400)]
    tony.puppet.tip(88, 1.0)
    until(lambda: tony.c.state()["lying"], 5)
    first = tony.c.call("act", move="get_up")["job"]
    until(lambda: 620 in tony.arm())
    second = tony.c.call("act", move="wave")["job"]
    tony.puppet.tip(0, 0.3)
    if then == "stop":
        tony.c.stop()
    until(lambda: not tony.c.state()["busy"], 5)
    states = [tony.c.call("job", id=j["id"])["job"]["state"] for j in (first, second)]
    assert (states, tony.arm()) == ((["done", "done"], [620, 640, 700, 500]) if then == "wave"
                                    else (["cancelled", "cancelled"], [620]))


@pytest.mark.parametrize("falls", [4, 5])
def test_after_five_falls_in_ten_minutes_he_asks_for_help(library, monkeypatch, falls):
    tony = library
    tony.d.falls.extend([time.monotonic() - 500] * falls)
    with bus.subscribe("fell", "warn", "moving") as told:
        knock_over(tony, monkeypatch)
        assert told.get(6).topic == "fell"
        then = told.get(1)
    assert then.topic == "moving" if falls == 4 else then.data["text"].startswith("I keep falling over")


def test_when_he_may_not_get_up_he_says_so(library, monkeypatch):
    tony = library
    tony.board.battery_mv = 10_800
    until(lambda: tony.c.state()["battery_mv"] == 10_800)
    with bus.subscribe("warn", "moved") as told:
        knock_over(tony, monkeypatch)
        warn, moved = told.get(6), told.get(1)
    assert warn.data["kind"] == "fall" and "10.9 V" in warn.data["why"]
    assert moved.data["label"] == "reflex" and moved.data["result"] == "failed" and not tony.arm()


def test_a_stop_beats_the_get_up_that_was_just_decided(library):
    tony = library
    decided = tony.d.generation
    tony.c.stop()
    with pytest.raises(ValueError, match="overtaken"):
        tony.d.submit("get_up", everyday=True, since=decided)
    assert tony.d.queue.empty() and tony.d.stay_down


def test_a_job_remembers_that_somebody_held_him_when_it_was_asked_for(library):
    tony = library
    tony.d.body_lock.acquire()
    try:
        tony.d.touch.held = True
        job = tony.d.submit("wave", everyday=True)
        until(lambda: not tony.d.touch.held)  # touch feels nothing while he moves
    finally:
        tony.d.body_lock.release()
    assert until(lambda: tony.d.current) is job and tony.body.in_hands()
    assert job.finished.wait(2) and not tony.body.in_hands()


def test_why_a_move_failed_is_in_its_record(library):
    tony = library
    tony.c.call("execute", skill="wave")
    until(lambda: 700 in tony.arm())
    tony.board.battery_mv = 10_800
    until(lambda: not tony.c.state()["busy"])
    assert tony.c.job()["state"] == "failed" and "battery" in tony.c.job()["error"]
    until(lambda: not tony.torque(), 0.1)
