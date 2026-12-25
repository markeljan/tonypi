"""Motion Lab: calibration mapping, move compilation, the simulation gate, the body executor and the dashboard.

MuJoCo tests run when the pinned PAB47 model is installed (tonypi-sim install) or TONYPI_LAB_MODEL points at it."""

import base64
import json
import math
import os
import subprocess
import time

import numpy as np
import pytest
from conftest import needs_model, until

from tonypi.core import bus
from tonypi.lab import gate
from tonypi.lab.calibration import (
    DEFAULT_ZERO,
    Calibration,
    CalibrationError,
    RangeRecorder,
    capture_zero,
    confirm_sign,
    nominal_zero,
)
from tonypi.lab.joints import JOINTS, mirror, resolve
from tonypi.lab.library import Library
from tonypi.lab.moves import MoveError, compile_move, mirror_move, read_file, standing, steering, validate
from tonypi.lab.robot import RobotError, RobotLink
from tonypi.lab.worlds import FIELDS
from tonypi.motion.body_model import range_deg
from tonypi.motion.library import REPO_DATA_DIR

HOME = {s: 0.0 for s in JOINTS}
ARM_UP = {"name": "salute_low", "keyframes": [{"ms": 1500, "pose": {"left_shoulder_pitch": -150}, "hold_ms": 400}],
          "return_to_start": True, "return_ms": 1500}


# ---- joints & calibration ----------------------------------------------------------------------------------------

def test_joint_table_and_mirror():
    assert resolve("left_shoulder_pitch").sid == 8 and resolve("r_knee").sid == 11 and resolve("16").sid == 16
    assert mirror({8: -120, 7: 40, 3: 30}) == {16: -120, 15: -40, 11: 30}
    with pytest.raises(ValueError):
        resolve("left_wrist")


def test_calibration_roundtrip_limits_and_digest(tmp_path):
    cal = Calibration(path=tmp_path / "cal.json")
    for sid in JOINTS:
        for deg in (-30.0, 0.0, 45.0):
            assert abs(cal.to_deg(sid, cal.to_pulse(sid, deg)) - deg) < 0.3
        lo, hi = cal.limits_deg(sid)
        assert lo < 0 < hi
    d0 = cal.digest()
    cal.set_joint("left_elbow", min_deg=-20, max_deg=30)
    assert cal.limits_deg(6) == (-20, 30) and cal.digest() != d0
    cal.save("test")
    other = Calibration.load(tmp_path / "cal.json")
    assert other.digest() == cal.digest()
    cal.set_joint(6, zero=510)
    time.sleep(0.01)
    cal.save("again")
    assert other.refresh() and other.digest() == cal.digest()
    with pytest.raises(ValueError):
        cal.set_joint(6, sign=2)


@pytest.fixture(autouse=True)
def soon(monkeypatch):
    monkeypatch.setattr(gate, "SETTLES_S", 0.0)  # this body never tips over slowly


class FakeRobot:
    """Enough of RobotLink for the lab: raw joints, state, play (records raw frames)."""

    available = True

    def __init__(self, raw=None, **state):
        self.raw, self.trim = dict(raw or {}), {}
        self.played, self.torqued = [], []
        self.state_ = {"busy": False, "stop_latched": False, "battery_mv": 11800, "hottest": [6, "elbow", 40],
                       "tilt_deg": 2.0, "lying": False, "posture": "standing", "tether": {"on": True}} | state

    def ping(self):
        return True

    def state(self, fresh=False):
        return dict(self.state_)

    def joints_raw(self):
        return dict(self.raw)

    joints_held = joints_raw

    def tonyd_calibration(self):
        return {"trim": self.trim, "limits": {}}

    def torque(self, ids, on, hold_s=0):
        self.torqued.append((list(ids), on))

    def play(self, frames, **kw):
        self.played.append((frames, kw))
        self.raw.update({int(k): v for k, v in frames[-1]["pos"].items()})
        return {"id": 7, "state": "done", "max_tilt_deg": 3.0, "end_tilt_deg": 1.0, "lying_after": False}

    def pose(self, raw, **kw):
        return self.play([{"ms": kw.get("ms", 600), "pos": raw}], **kw)

    def act(self, name, count=1, label=""):
        self.played.append(name)
        self.state_["posture"] = "standing"
        return {"id": 6, "state": "done"}

    def stay(self):
        """He stands ready already."""

    def stop(self, latch=False):
        self.state_["stop_latched"] = latch


def test_a_move_for_his_feet_is_refused_while_he_kneels():
    """His torso is upright on his knees, so the tilt alone does not tell."""
    from tonypi.lab.gate import preflight

    move = {"name": "hand_up", "keyframes": [{"ms": 800, "pose": {"left_shoulder_pitch": -20}}]}
    compiled = compile_move(move, cal := Calibration(), here := dict.fromkeys(JOINTS, 0.0))
    raw = {s: cal.to_pulse(s, 0.0) for s in JOINTS}
    with pytest.raises(RobotError, match="kneeling; get_up first"):
        preflight(FakeRobot(raw, posture="kneeling"), compiled)
    preflight(FakeRobot(raw, posture="standing"), compiled)
    down_there = compile_move(move | {"limits": {"allow_ground_contact": True}}, cal, here)
    preflight(FakeRobot(raw, posture="kneeling"), down_there)


def test_capture_zero_range_and_sign(tmp_path):
    cal = Calibration(path=tmp_path / "c.json")
    robot = FakeRobot({s: z + s for s, z in DEFAULT_ZERO.items()})
    out = capture_zero(cal, robot)
    assert cal.joint(8)["zero"] == DEFAULT_ZERO[8] + 8 and cal.joint(8)["zero_measured"]
    assert robot.torqued[0][1] is False
    rec = RangeRecorder(cal, robot, ["left_elbow"])
    rec.lo, rec.hi = {6: 400}, {6: 650}
    got = rec.finish()
    lo, hi = got[6]
    assert lo < hi and cal.joint(6)["range_measured"]
    sign = cal.joint(4)["sign"]
    confirm_sign(cal, "left_hip_pitch", same_direction=False)
    assert cal.joint(4)["sign"] == -sign and cal.joint(4)["sign_verified"]
    assert out["changed_counts"][1] == 1


def test_zeros_that_no_robot_has_are_not_saved(tmp_path):
    """2026-12-09: the zero pose was captured with a bent knee. All moves would have been bent by 24 degrees."""
    cal = Calibration(path=tmp_path / "c.json")
    robot = FakeRobot(DEFAULT_ZERO | {3: DEFAULT_ZERO[3] + 98, 5: DEFAULT_ZERO[5] + 3})
    with pytest.raises(CalibrationError, match="left_knee by 24 degrees") as e:
        capture_zero(cal, robot)
    assert "hip_roll" not in str(e.value) and cal.joint(3)["zero"] == DEFAULT_ZERO[3]
    capture_zero(cal, robot, force=True)
    assert cal.joint(3)["zero"] == DEFAULT_ZERO[3] + 98
    assert nominal_zero(cal)["changed_counts"][3] == -98 and cal.digest() == Calibration().digest()


def test_better_zeros_reach_him_with_an_update(tmp_path):
    """2026-12-22: the nominal zeros were wrong, and Tony had them stored. Only what was measured on him may stay."""
    was = Calibration(path=tmp_path / "c.json")
    for sid, row in was.data["joints"].items():
        row["zero"] = DEFAULT_ZERO[int(sid)] + 60  # what the older version called nominal
    for sid in (3, 6):
        was.set_joint(sid, min_deg=-10.0, max_deg=40.0, range_measured=True)
    ends = [was.to_pulse(3, deg) for deg in (-10, 40)]
    was.set_joint(4, zero=500)  # by hand, or fitted to his measured lean
    capture_zero(was, FakeRobot({6: DEFAULT_ZERO[6] + 5}), [6])
    was.save("written by an older version")

    now = Calibration.load(was.path)
    assert {s: now.joint(s)["zero"] for s in JOINTS} == DEFAULT_ZERO | {4: 500, 6: DEFAULT_ZERO[6] + 5}
    assert [now.to_pulse(3, deg) for deg in now.limits_deg(3)] == pytest.approx(ends, abs=1)  # the same way to turn it
    assert now.digest() != was.digest() and json.loads(was.path.read_text()) == was.data

    was.set_joint(5, zero=505)
    was.save("another process")
    os.utime(was.path, (1, 1))
    assert now.refresh() and now.joint(5)["zero"] == 505 and now.joint(3)["zero"] == DEFAULT_ZERO[3]
    assert not now.refresh()


@needs_model
def test_zeros_that_another_program_measures_count_at_once(world, tmp_path):
    """tools/find_middle.py writes them while the lab and the dreamer run."""
    from tonypi.lab.dream import Mind
    from tonypi.lab.service import Lab

    path = tmp_path / "calibration.json"
    lab, mind = Lab(world, root=tmp_path, live=False), Mind(world, Calibration.load(path), standing())
    knee, before = list(JOINTS).index(3), mind.hi.copy()
    other = Calibration.load(path)
    other.set_joint(2, zero=510)
    other.set_joint(3, min_deg=-5.0, max_deg=60.0, range_measured=True)
    other.save("find_middle")
    assert lab.cal.joint(2)["zero"] == 510 and lab.cal.digest() == other.digest()
    mind.round(kids=2)
    assert mind.hi[knee] == 59 - mind.stand[knee] < before[knee]


@needs_model
def test_a_real_stand_shows_whether_the_zeros_are_right(world):
    """Tony's own servo counts while he stood on his rug (2026-12-22), and the zeros captured on 2026-12-09."""
    stood = {1: 495, 2: 387, 3: 498, 4: 588, 5: 495, 6: 570, 7: 801, 8: 723,
             9: 505, 10: 608, 11: 498, 12: 406, 13: 499, 14: 428, 15: 196, 16: 274}
    captured = {1: 489, 2: 435, 3: 345, 4: 479, 5: 511, 6: 514, 7: 861, 8: 673,
                9: 518, 10: 473, 11: 750, 12: 544, 13: 493, 14: 473, 15: 151, 16: 327}
    from tonypi.lab.sim import radians

    cal = Calibration()
    assert world.physics.soles_off(radians(cal.pose_deg(stood))) < 0.003
    for sid, zero in captured.items():
        cal.set_joint(sid, zero=zero)
    assert world.physics.soles_off(radians(cal.pose_deg(stood))) > 0.008


# ---- moves -------------------------------------------------------------------------------------------------------

def test_validate_and_compile_full_body_frames():
    cal = Calibration()
    c = compile_move(ARM_UP, cal, HOME)
    assert not c["errors"]
    assert all(set(f["pos"]) == set(JOINTS) for f in c["raw_frames"])  # all 16 joints, every frame
    assert c["frames_deg"][-1]["pose"][8] == 0.0  # returned to start
    assert any(abs(f["pose"][8] + 150) < 1e-6 for f in c["frames_deg"])
    assert c["duration_ms"] == 1500 + 400 + 1500
    with pytest.raises(MoveError, match="unknown joint"):
        validate({"name": "x", "keyframes": [{"ms": 500, "pose": {"left_wrist": 3}}]})
    with pytest.raises(MoveError, match="ms"):
        validate({"name": "x", "keyframes": [{"ms": 5, "pose": {"left_elbow": 3}}]})


def test_compile_reports_instead_of_clamping():
    cal = Calibration()
    c = compile_move({"name": "too_far", "keyframes": [{"ms": 3000, "pose": {"left_shoulder_pitch": -172}}]}, cal, HOME)
    assert any("outside its calibrated range" in e for e in c["errors"])
    fast = compile_move({"name": "fast", "keyframes": [{"ms": 100, "pose": {"left_shoulder_pitch": -120},
                                                         "ease": "linear"}]}, cal, HOME)
    assert any("deg/s" in e for e in fast["errors"])


def test_symmetric_relative_and_mirror():
    cal = Calibration()
    sym = compile_move({"name": "both", "symmetric": True, "keyframes": [{"ms": 1200, "pose": {"left_shoulder_roll": 40}}]},
                       cal, HOME)
    end = sym["frames_deg"][-1]["pose"]
    assert end[7] == 40 and end[15] == -40
    start = HOME | {8: -10.0}
    rel = compile_move({"name": "rel", "relative": True, "keyframes": [{"ms": 800, "pose": {"left_shoulder_pitch": -20}}]},
                       cal, start)
    assert rel["frames_deg"][-1]["pose"][8] == -30
    m = mirror_move(ARM_UP, "right_arm_up")
    assert m["keyframes"][0]["pose"] == {"right_shoulder_pitch": -150}


# ---- gate --------------------------------------------------------------------------------------------------------

PHYS_OK = {"finite": True, "max_tilt_deg": 3, "end_tilt_deg": 1, "ground_contacts": [], "self_collisions": [],
           "feet_on_ground_at_end": 2, "torque_saturation_s": 0.0, "saturated_joint": None,
           "end_tracking_error_deg": 0.5, "airborne_s": 0, "displacement_m": 0.0, "yaw_deg": 0.0,
           "min_support_margin_mm": 40, "keyframe_lag_deg": 3, "end_ground_contacts": False, "end_speed_m_s": 0.0}


def test_gate_checks():
    c = compile_move(ARM_UP, Calibration(), HOME)
    assert gate.verdict(gate.checks(c, PHYS_OK))["passed"]
    for bad in ({"max_tilt_deg": 30}, {"ground_contacts": ["torso_col"]}, {"self_collisions": ["torso x l_elbow"]},
                {"torque_saturation_s": 1.0}, {"displacement_m": 0.2}, {"finite": False}):
        v = gate.verdict(gate.checks(c, PHYS_OK | bad))
        assert not v["passed"], bad
    v = gate.verdict(gate.checks(c, PHYS_OK | {"min_support_margin_mm": -3}))
    assert v["passed"] and "support margin" in v["warnings"]


def _passed(c):
    return {"verdict": {"passed": True}, "digest": c["digest"], "physics": PHYS_OK}


def test_executor_refuses_and_runs():
    cal = Calibration()
    start_raw = {s: cal.to_pulse(s, 0.0) for s in JOINTS}
    c = compile_move(ARM_UP, cal, HOME)
    robot = FakeRobot(start_raw)
    with pytest.raises(RobotError, match="did not pass"):
        gate.run_on_body(robot, c, {"verdict": {"passed": False}}, cal)
    with pytest.raises(RobotError, match="changed"):
        gate.run_on_body(robot, c, {"verdict": {"passed": True}, "digest": "other"}, cal)
    for state, match in (({"stop_latched": True}, "latch"), ({"battery_mv": 10500}, "battery"),
                         ({"hottest": [6, "elbow", 75]}, "75"), ({"lying": True}, "upright")):
        with pytest.raises(RobotError, match=match):
            gate.run_on_body(FakeRobot(start_raw, **state), c, _passed(c), cal)
    drifted = FakeRobot(start_raw | {8: start_raw[8] + 60})
    with pytest.raises(RobotError, match="moved since the simulation"):
        gate.run_on_body(drifted, c, _passed(c), cal)
    loco = compile_move(ARM_UP | {"limits": {"locomotion": True}}, cal, HOME)
    with pytest.raises(RobotError, match="tether"):
        gate.run_on_body(FakeRobot(start_raw), loco, _passed(loco), cal)
    trial = gate.run_on_body(robot, c, _passed(c), cal)
    assert trial["ok"] and robot.played[0][0] == c["raw_frames"]
    assert robot.played[0][1]["guard_tilt_deg"] == 30 and "balance" not in robot.played[0][1]


def test_a_move_has_worked_when_he_still_stands_a_second_later(tmp_path):
    """And what somebody broke off has not failed."""
    cal, library = Calibration(), Library(tmp_path)
    library.save(ARM_UP)
    c = compile_move(ARM_UP, cal, HOME)
    robot = FakeRobot({s: cal.to_pulse(s, 0.0) for s in JOINTS})
    play, preflight = robot.play, gate.preflight(robot, c)
    for job, after, ok, broken_off in (
            ({"state": "done"}, 2.0, True, False), ({"state": "done"}, 40.0, False, False),
            ({"state": "failed", "params": {"guard": "tilt"}}, 2.0, False, False),
            ({"state": "failed", "params": {"guard": "hot"}}, 2.0, False, True), ({"state": "cancelled"}, 2.0, False, True)):
        robot.raw, robot.state_ = {s: cal.to_pulse(s, 0.0) for s in JOINTS}, dict(preflight)
        robot.play = lambda frames, **kw: robot.state_.update(tilt_deg=after) or play(frames, **kw) | job
        trial = gate.run_on_body(robot, c, _passed(c), cal)
        assert (trial["ok"], trial["broken_off"]) == (ok, broken_off), job
        library.note_trial(c["move"], trial)
    library.note_trial(c["move"] | {"return_ms": 2000}, {"ok": True, "broken_off": False})  # another version of it
    assert library.get("salute_low")["trials"] == {"ok": 1, "failed": 2} and len(library.trials()) == 6


@pytest.mark.parametrize("name, legs", [("pose_crane", "left"), ("get_up_back", "both")])
def test_the_body_balances_from_the_same_frame_on_as_in_the_simulation(name, legs):
    cal, start = Calibration(), standing()
    c = compile_move(read_file(REPO_DATA_DIR / "moves" / f"{name}.json")["move"], cal, start)
    robot = FakeRobot({s: cal.to_pulse(s, v) for s, v in start.items()})
    gate.run_on_body(robot, c, _passed(c), cal)
    frames, how = robot.played[0]
    assert how["balance"] == legs and how["balance_from"] == steering(c)[0] < len(frames)


def test_robotlink_subtracts_trim_and_refuses_tonyd_clamp():
    class Client:
        def __init__(self):
            self.sent = None

        def call(self, op, **kw):
            assert op == "calibration"
            return {"calibration": {"trim": {"8": 5}, "limits": {"8": [100, 900]}}}

        def play(self, frames, **kw):
            self.sent = frames
            return {"state": "done"}

    link = RobotLink.__new__(RobotLink)
    link.client = Client()
    link.play([{"ms": 500, "pos": {8: 600}}])
    assert link.client.sent == [{"ms": 500, "pos": {"8": 595}}]
    with pytest.raises(RobotError, match="soft limits"):
        link.play([{"ms": 500, "pos": {8: 950}}])


# ---- MuJoCo --------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def world():
    from tonypi.lab.sim import World

    return World()


@needs_model
def test_model_matches_joint_table(world):
    m, mj = world.model, world.mj
    for sid, j in JOINTS.items():
        jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, j.sim)
        lo, hi = np.degrees(m.jnt_range[jid])
        exp = range_deg(j.sim)
        assert abs(lo - exp[0]) < 0.2 and abs(hi - exp[1]) < 0.2, j.name
        if j.side == "left":  # mirror sign follows from reflecting the axis across the sagittal (x) plane
            other = JOINTS[j.mirror_sid]
            a = m.jnt_axis[jid]
            b = m.jnt_axis[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, other.sim)]
            reflected = np.array([a[0], -a[1], -a[2]])
            assert np.allclose(reflected * j.mirror_sign, b), j.name


@needs_model
def test_gate_passes_slow_arm_and_fails_fast_kick(world):
    cal = Calibration()
    arm = world.evaluate(compile_move(ARM_UP, cal, HOME))
    c = compile_move(ARM_UP, cal, HOME)
    assert gate.verdict(gate.checks(c, arm))["passed"]
    assert arm["trajectory"] and len(arm["trajectory"][0]) == 1 + 7 + 16
    kick = {"name": "kick", "keyframes": [{"ms": 300, "pose": {"left_hip_pitch": -80}, "ease": "linear"}],
            "return_to_start": True}
    kc = compile_move(kick, cal, HOME)
    assert not gate.verdict(gate.checks(kc, world.evaluate(kc)))["passed"]
    # deterministic
    assert world.evaluate(c)["max_tilt_deg"] == arm["max_tilt_deg"]


@needs_model
def test_what_he_makes_up_on_one_leg_is_tried_with_the_ankle_that_will_balance(tmp_path, world):
    from tonypi.lab.service import Lab

    lab = Lab(world, None, Calibration(), root=tmp_path, live=False)
    lab.belief.rows[:, list(FIELDS).index("soft")] = 1.2  # mm: a deep carpet
    heron = lab.library.get("pose_crane")["move"] | {"name": "heron"}
    assert lab.simulate(heron)["passed"]
    without = lab.simulate({k: v for k, v in heron.items() if k != "balance"})
    assert not without["passed"] and "other worlds" in without["verdict"]


@needs_model
@pytest.mark.parametrize("name", ["get_up_front", "get_up_back", "get_up_kneeling", "get_up_sitting"])
def test_the_lab_shows_a_get_up_from_the_floor_to_his_feet(tmp_path, world, name):
    """The last two begin where the move that they name in "after" ends: on his knees, on his seat."""
    from tonypi.lab.service import Lab

    out = Lab(world, None, Calibration(), root=tmp_path, live=False).simulate(name=name)
    assert out["passed"], out["verdict"]
    assert out["metrics"]["max_tilt_deg"] > 60 and out["metrics"]["end_tilt_deg"] < 10
    assert out["metrics"]["sim_seconds"] == pytest.approx(out["duration_s"] + 1.0, abs=0.2)  # all of it, and a second after


@needs_model
def test_frames_that_nobody_checked_fall_over_in_the_simulator_and_nowhere_else(tmp_path, world):
    from tonypi.lab.service import Lab

    cal = Calibration()
    robot = FakeRobot({s: cal.to_pulse(s, 0.0) for s in JOINTS})
    lab = Lab(world, robot, cal, root=tmp_path, live=False)
    lift = [{"ms": 600, "pos": {"8": cal.to_pulse(8, -60), "17": 500}}]  # he has no servo 17, Hiwonder's files do
    fine = lab.simulate_frames(lift, render=True)
    assert fine["start"] == "measured body pose" and not fine["fell"] and fine["contacts"] == []
    assert fine["max_tilt_deg"] < 5 and base64.b64decode(fine["frame_b64"]).startswith(b"\xff\xd8")
    lean = [{"ms": 300, "pos": {"5": 700, "13": 700}}]
    over = lab.simulate_frames(lean, start="home")
    assert over["fell"] and over["max_tilt_deg"] > 60 and over["contacts"] and over["frame_b64"] is None
    assert lab.simulate_frames(lift, start="on_back")["fell"]  # he lay there before and still does
    assert lab.simulate_frames(lean, start="home", friction=0.1)["displacement_m"] != over["displacement_m"]
    robot.trim = {8: 20}  # tonyd adds it, so the simulator has to
    assert lab.in_degrees([[100, {"8": 500}]], HOME)[0]["pose"] == HOME | {8: cal.to_deg(8, 520)}
    for bad, why in ([], "1..400"), ([{"ms": 9999, "pos": {"1": 500}}] * 13, "longer than"), ([{"ms": 9}], "frame 0"):
        with pytest.raises(ValueError, match=why):
            lab.simulate_frames(bad)
    assert not robot.played


def test_the_model_is_one_revision_and_a_changed_one_is_left_alone(tmp_path, monkeypatch):
    from tonypi.lab import model

    def git(*args):
        who = "-c", "user.name=t", "-c", "user.email=t"
        return subprocess.run(["git", "-C", str(origin), *who, *args], check=True, capture_output=True, text=True).stdout.strip()

    (origin := tmp_path / "origin").joinpath("model").mkdir(parents=True)
    git("init", "-q")
    for text in "the pinned one", "a newer one":
        (origin / "model/scene.xml").write_text(text)
        git("add", ".")
        git("commit", "-qm", text)
    monkeypatch.setenv("TONYPI_SIM_DIR", str(tmp_path / "sim"))
    monkeypatch.setattr(model, "URL", str(origin))
    monkeypatch.setattr(model, "REVISION", git("rev-parse", "HEAD~1"))
    for _ in range(2):
        assert (model.install() / "model/scene.xml").read_text() == "the pinned one"
    monkeypatch.setattr(model, "REVISION", git("rev-parse", "HEAD"))
    scene = model.install() / "model/scene.xml"
    assert scene.read_text() == "a newer one"
    scene.write_text("mine")
    with pytest.raises(ValueError, match="was changed"):
        model.install()
    assert scene.read_text() == "mine"


@needs_model
def test_self_collision_is_caught(world):
    cal = Calibration()
    hug = {"name": "hug", "keyframes": [{"ms": 1500, "pose": {"left_elbow": -90}}]}  # forearm into the leg
    c = compile_move(hug, cal, HOME)
    if c["errors"]:
        pytest.skip(c["errors"][0])
    physics = world.evaluate(c)
    assert physics["self_collisions"] and not gate.verdict(gate.checks(c, physics))["passed"]


@needs_model
def test_lab_end_to_end_with_fake_body(tmp_path, world):
    from tonypi.lab.service import Lab

    cal = Calibration(path=tmp_path / "calibration.json")
    robot = FakeRobot({s: cal.to_pulse(s, 0.0) for s in JOINTS})
    lab = Lab(world, robot, cal, root=tmp_path, live=False)
    out = lab.try_move(ARM_UP, execute=True)
    assert out["executed"] and out["body"]["ok"] and out["simulation"]["start"] == "measured body pose"
    assert lab.library.trials()[-1]["move"] == "salute_low"
    bad = lab.try_move({"name": "kick", "keyframes": [{"ms": 300, "pose": {"left_hip_pitch": -60}, "ease": "linear"}]},
                       execute=True)
    assert not bad["executed"] and robot.played[1:] == ["ready"]  # it was tried from the stand too
    lab.save_move(ARM_UP)
    lab.mirror("salute_low", "salute_low_right")
    assert [m["name"] for m in lab.library.own()] == ["salute_low", "salute_low_right"]
    assert {"salute_low", "bow", "wave_left"} <= {m["name"] for m in lab.library.list()}  # with the basic moves
    with pytest.raises(ValueError, match="basic move"):
        lab.save_move(ARM_UP | {"name": "bow"})
    with pytest.raises(ValueError, match="not saved"):
        lab.save_move({"name": "kick", "keyframes": [{"ms": 300, "pose": {"left_hip_pitch": -60}, "ease": "linear"}]})


@needs_model
def test_arms_that_sink_while_he_thinks_are_no_reason_to_refuse(tmp_path, world):
    """1.5 s after a move his motors let go. What was simulated from the pose before that is simulated again."""
    from tonypi.lab.service import Lab

    robot = FakeRobot({s: Calibration().to_pulse(s, deg) for s, deg in standing().items()})
    lab, simulate = Lab(world, robot, Calibration(), root=tmp_path, live=False), Lab.simulate
    lab.library.save(ARM_UP)
    sinks = []

    def then_sink(*a, **k):
        out = simulate(lab, *a, **k)
        if sinks:
            robot.raw[15] += sinks.pop()
        return out

    lab.simulate = then_sink
    sinks.append(40)
    assert lab.run_move("salute_low")["executed"] and len(robot.played) == 1
    robot.raw[15], sinks[:] = robot.raw[15] - 40, [40]
    assert lab.run_move("salute_low", wait=False)["executed"]
    until(lambda: len(robot.played) == 2)
    sinks += [40, -40]  # it does not stop: somebody moves him
    with pytest.raises(RobotError, match="moved since the simulation"):
        lab.run_move("salute_low")


@needs_model
def test_he_gets_up_before_a_move_he_made_up(tmp_path, world):
    """As for his everyday moves. Whoever does not wait hears at once whether it will work."""
    from tonypi.lab.service import Lab

    robot = FakeRobot({s: Calibration().to_pulse(s, deg) for s, deg in standing().items()})
    lab = Lab(world, robot, Calibration(), root=tmp_path, live=False)
    lab.library.save(ARM_UP)
    for wait in (True, False):
        robot.state_["posture"] = "kneeling"
        robot.played.clear()
        assert lab.run_move("salute_low", wait=wait)["executed"]
        until(lambda: len(robot.played) >= 2)
        assert robot.played[0] == "get_up" and len(robot.played) == 2
    robot.state_["posture"], robot.act = "sitting", lambda *a, **k: {"state": "failed", "error": "a hand holds me"}
    with pytest.raises(RobotError, match="did not get up .a hand holds me"):
        lab.run_move("salute_low")
    told = bus.subscribe("warn")
    assert lab.run_move("salute_low", wait=False)["executed"]
    assert "could not do salute_low" in told.get(2).data["text"]
    robot.state_["stop_latched"] = True
    with pytest.raises(RobotError, match="stop latch"):
        lab.run_move("salute_low", wait=False)
    robot.state_["stop_latched"] = False
    robot.played.clear()
    lab.library.save(ARM_UP | {"name": "arm_up_down_there", "limits": {"allow_ground_contact": True}})
    lab.run_move("arm_up_down_there")  # may be done where he is
    assert "get_up" not in robot.played


@needs_model
def test_he_bends_his_knees_before_a_move_he_made_up(tmp_path, world):
    """Between two moves he stands as somebody has shown him (tonyd/stance.py), but his own moves are made for the stand. So
    he is asked to wait, ready, before one is tried from where he is."""
    from tonypi.lab.service import Lab

    ready = {s: Calibration().to_pulse(s, deg) for s, deg in standing().items()}
    robot, asked = FakeRobot(ready | {3: 330, 11: 625}, in_stance=True), []

    def stay():
        asked.append(len(robot.played))
        robot.raw.update(ready)
        robot.state_["in_stance"] = False

    robot.stay = stay
    lab, told = Lab(world, robot, Calibration(), root=tmp_path, live=False), bus.subscribe("skill_saved")
    lab.save_move(ARM_UP)
    assert told.get(2).data["name"] == "salute_low"  # whoever keeps a list of his moves asks for it again
    assert lab.run_move("salute_low")["executed"] and lab.run_move("salute_low")["executed"]
    assert asked == [0, 1] and len(robot.played) == 2
    robot.state_["in_stance"] = True  # to look at a move nobody has to bend his knees
    assert lab.simulate(name="salute_low", start="auto")["start"] == "pose stand" and len(asked) == 2


@needs_model
def test_while_he_gets_ready_his_next_move_is_tried_already(tmp_path, world):
    from tonypi.lab.service import Lab

    ready = {s: Calibration().to_pulse(s, deg) for s, deg in standing().items()}
    robot, lifted, begun = FakeRobot(dict(ready)), [], []

    def stay():
        time.sleep(0.3)
        robot.raw.update(ready | (lifted.pop() if lifted else {}))

    robot.stay = stay
    lab = Lab(world, robot, Calibration(), root=tmp_path, live=False)
    simulate = lab.simulate
    lab.simulate = lambda *a, start, **k: begun.append((start, time.monotonic())) or simulate(*a, start=start, **k)
    lab.library.save(ARM_UP)
    t = time.monotonic()
    assert lab.run_move("salute_low")["executed"] and begun[0][0] == "stand" and begun[0][1] - t < 0.2
    lifted.append({7: ready[7] - 60})  # somebody lifts his arm meanwhile, so it began otherwise than he stands
    assert lab.run_move("salute_low")["executed"] and [start for start, _ in begun[1:]] == ["stand", "stand"]
    robot.stay = lambda: (_ for _ in ()).throw(RobotError("not now"))
    with pytest.raises(RobotError, match="not now"):
        lab.run_move("salute_low")
    assert len(begun) == 3


@needs_model
def test_he_takes_up_his_stand_when_a_move_does_not_work_from_where_he_is(tmp_path, world):
    """Somebody has set him down with straight knees. A move that names his legs gives them no time to bend from there."""
    from tonypi.lab.service import Lab

    ready, straight = ({s: Calibration().to_pulse(s, deg) for s, deg in pose.items()}
                       for pose in (standing(), dict.fromkeys(JOINTS, 0.0)))
    robot, act = FakeRobot(straight), FakeRobot.act

    def gets_ready(name, count=1, label=""):
        robot.raw.update(ready)
        return act(robot, name, count, label)

    robot.act = gets_ready
    lab = Lab(world, robot, Calibration(), root=tmp_path, live=False)
    legs = {JOINTS[s].name: deg for s, deg in standing().items() if "knee" in JOINTS[s].name}
    lab.library.save({"name": "nod_low", "keyframes": [{"ms": 200, "pose": legs}, *ARM_UP["keyframes"]]})
    looked_at = lab.simulate(name="nod_low")
    assert looked_at["passed"] and looked_at["start"] == "pose stand" and not robot.played
    got = lab.run_move("nod_low")
    assert got["executed"] and got["simulation"]["start"] == "measured body pose" and robot.played[0] == "ready"
    robot.raw.update(straight)  # and what somebody has looked at in the simulator begins in the stand on him too
    assert lab.run_report(looked_at["report_id"])["ok"] and robot.played[2] == "ready" and len(robot.played) == 4
    robot.raw.update(straight)
    robot.act = lambda *a, **k: {"state": "cancelled"}  # somebody stopped him: then the answer is why it does not work
    assert "too close to" in lab.run_move("nod_low")["simulation"]["verdict"] and len(robot.played) == 4
    robot.raw.update(ready)
    robot.act = None  # he stands ready already, so nothing else would help
    lab.library.save(ARM_UP | {"name": "too_fast", "keyframes": [{"ms": 60, "pose": {"left_knee": 120}}]})
    assert not lab.run_move("too_fast")["executed"]


@needs_model
def test_refiner_improves_objective(tmp_path, world):
    from tonypi.lab.learn import Refiner
    from tonypi.lab.service import Lab

    lab = Lab(world, None, Calibration(), root=tmp_path, live=False)
    move = {"name": "reach_up", "keyframes": [{"ms": 1500, "pose": {"left_shoulder_pitch": -60}}]}
    r = Refiner(lab, move, {"type": "height", "body": "l_gripper"}, iterations=3, population=6).run()
    assert r["score_after"] >= r["score_before"]


@needs_model
def test_start_pose_overlap_is_a_baseline_not_a_failure(world):
    """A measured pose under a rough calibration can start with the feet overlapping in the model (the dashboard's
    pose button failed on 'l_ankle_pitch x r_ankle_pitch' at Tony's standing pose). Holding it, or moving an arm, passes
    with a warning; pressing the legs further together still fails."""
    cal = Calibration()
    start = {**HOME, 5: 4.0, 13: -4.0, 1: -4.0, 9: 4.0}  # hips rolled 4 deg inward: soles, ankles and knees overlap
    for extra in ({}, {8: -90.0}):
        move = {"name": "t", "keyframes": [{"ms": 1000, "pose": {**start, **extra}, "hold_ms": 300}]}
        c = compile_move(move, cal, start)
        physics = world.evaluate(c)
        rows = gate.checks(c, physics)
        assert physics["start_overlaps"] and not physics["self_collisions"]
        assert gate.verdict(rows)["passed"] and "start pose clear of itself" in gate.verdict(rows)["warnings"]
    worse = {"name": "t", "keyframes": [{"ms": 1000, "pose": {**HOME, 5: 10.0, 13: -10.0, 1: -10.0, 9: 10.0}}]}
    c = compile_move(worse, cal, start)
    assert world.evaluate(c)["self_collisions"]


@needs_model
def test_two_who_watch_do_not_crash_the_lab(world):
    """Two threads in the same MjData ended the process, and with it the gate of every brain."""
    from concurrent.futures import ThreadPoolExecutor

    from tonypi.lab.sim import LiveSim

    live = LiveSim(world, lambda: {"pose": HOME, "up": None, "place": (0.0, 0.0, 0.0), "head": None})
    live.viewers = 4
    try:
        end = time.monotonic() + 1.5
        with ThreadPoolExecutor(4) as pool:
            counts = list(pool.map(lambda _: sum(bool(live.frame()["ghost"]) for _ in iter(lambda: time.monotonic() < end, False)),
                                   range(4)))
        assert min(counts) > 10
    finally:
        live.running = False


@needs_model
def test_live_sim_and_mesh_payload(world, monkeypatch):
    from tonypi.lab import sim
    from tonypi.lab.sim import LiveSim

    monkeypatch.setattr(sim, "FRAME_S", 0)
    live = LiveSim(world)
    live.viewers = 1
    try:
        live.show_pose({8: -90}, 0.2)
        time.sleep(0.6)
        f = live.frame()
        assert len(f["poses"]) == 7 * len(world.visual) and f["joints"][8] < -60
        assert "ghost" not in live.frame() and live.frame()["head"] is None
        real = {"pose": HOME, "up": None, "place": (0.1, 0.05, 90.0), "head": (30.0, -20.0)}  # pan + = left, tilt + = up
        live.body = lambda: real
        frame = live.frame()
        assert len(frame["ghost"]) == len(frame["poses"]) and frame["head"]["pan"] == 30.0
        pan_adr, tilt_adr = world.head_qadr
        assert math.isclose(live.ghost.qpos[pan_adr], math.radians(30), abs_tol=1e-6)
        assert math.isclose(live.ghost.qpos[tilt_adr], math.radians(20), abs_tol=1e-6)  # model tilt + = down
        assert math.isclose(live.ghost.qpos[3], math.cos(math.radians(45)), abs_tol=1e-6)  # turned left by 90
        assert live.ghost.qpos[:2] == pytest.approx([sim.BESIDE_M + 0.05, -0.1])  # ahead of his place, and left of it
        real |= {"up": (0.0, 1.0, 0.0)}  # torso frame: he faces -y, so face down
        live.frame()
        assert live.ghost.xpos[world.physics.torso][2] < 0.12
    finally:
        live.running = False
    payload = world.mesh_payload()
    assert payload["geoms"] and payload["meshes"]


# ---- agent & dashboard -------------------------------------------------------------------------------------------

class _Block:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Resp:
    def __init__(self, content, stop):
        self.content, self.stop_reason = content, stop


class FakeClaude:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.beta = self
        self.messages = self

    def create(self, **kw):
        self.requests.append(kw | {"messages": list(kw["messages"])})
        return self.script.pop(0)


@needs_model
def test_agent_tool_loop_and_body_arming(tmp_path, world):
    from tonypi.lab.agent import LabAgent
    from tonypi.lab.service import Lab

    cal = Calibration()
    robot = FakeRobot({s: cal.to_pulse(s, 0.0) for s in JOINTS})
    lab = Lab(world, robot, cal, root=tmp_path, live=False)
    script = [_Resp([_Block(type="text", text="Simulating."),
                     _Block(type="tool_use", id="t1", name="simulate_move", input={"move": ARM_UP}),
                     _Block(type="tool_use", id="t2", name="try_move", input={"move": ARM_UP, "execute": True})], "tool_use"),
              _Resp([_Block(type="text", text="It passed; arm the body to run it.")], "end_turn")]
    client = FakeClaude(script)
    agent = LabAgent(lab, client=client)
    events = []
    reply = agent.chat("raise your left arm", on_event=events.append)
    assert reply.startswith("It passed")
    results = client.requests[1]["messages"][-1]["content"]
    assert not results[0]["is_error"] and json.loads(results[0]["content"][0]["text"])["passed"]
    assert results[1]["is_error"] and "not armed" in results[1]["content"][0]["text"]
    assert not robot.played
    assert client.requests[0]["model"] == "claude-opus-5-6" and client.requests[0]["fallbacks"] == "default"

    # a call in a reply that was cut off is not run; a refused message does not stay in the way of the next one
    client.script = [_Resp([_Block(type="tool_use", id="t3", name="stop", input={})], "max_tokens"), _Resp([], "refusal"),
                     _Resp([_Block(type="thinking", thinking="Looking at the joints."),
                            _Block(type="text", text="Done.")], "end_turn")]
    said = len(agent.messages)
    assert agent.chat("stop") == "(declined)" and len(agent.messages) == said and not robot.state_["stop_latched"]
    assert agent.chat("again", on_event=events.append) == "Done." and len(agent.messages) == said + 2
    assert events[-2] == {"event": "chat", "role": "note", "text": "Looking at the joints."}


@needs_model
def test_agent_on_the_claude_plan(tmp_path, world, monkeypatch):
    """Claude Code runs the conversation and the tools run here; the API key is for when it can't begin at all."""
    sdk = pytest.importorskip("claude_agent_sdk")
    from tonypi.lab import agent as module
    from tonypi.lab.service import Lab

    turns, seen = [], []

    class ClaudeCode:
        def __init__(self, options):
            self.options = options
            seen.append(options)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def query(self, prompt):
            self.said = [m async for m in prompt][0]["message"]["content"]

        async def receive_response(self):
            for m in turns.pop(0):
                if isinstance(m, tuple):  # a tool call, as Claude Code makes it
                    tools = {t.name: t for t in self.options.mcp_servers["lab"]}
                    seen.append(await tools[m[0]].handler(m[1]))
                else:
                    yield m

    def says(*blocks, error=None):
        return sdk.AssistantMessage(content=list(blocks), model="claude-opus-5-6", error=error)

    def result(**kw):
        return sdk.ResultMessage(**{"subtype": "success", "duration_ms": 1, "duration_api_ms": 1, "is_error": False,
                                    "num_turns": 1, "session_id": "s1"} | kw)

    monkeypatch.setattr(sdk, "ClaudeSDKClient", ClaudeCode)
    monkeypatch.setattr(sdk, "create_sdk_mcp_server", lambda name, tools: tools)
    monkeypatch.setattr(module, "on_plan", lambda: True)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    agent, events = module.LabAgent(Lab(world, None, Calibration(), root=tmp_path, live=False)), []

    turns.append([says(sdk.TextBlock("Trying it.")), ("simulate_move", {"move": ARM_UP}), says(sdk.TextBlock("It passes.")),
                  result()])
    assert agent.chat("raise your left arm", on_event=events.append) == "It passes."
    options, tool_said = seen
    assert options.tools == [] and options.setting_sources == [] and options.env["ANTHROPIC_API_KEY"] == ""
    assert not tool_said["is_error"] and json.loads(tool_said["content"][0]["text"])["passed"]
    assert [e["event"] for e in events] == ["chat", "tool", "tool_result", "chat"]

    turns.append([("get_move", {"name": "nothing"}), says(sdk.TextBlock("Not logged in"), error="authentication_failed"),
                  result(is_error=True)])
    with pytest.raises(RuntimeError, match="Not logged in"):  # it had begun: never the same work twice
        agent.chat("and?")
    assert seen[2].resume == "s1" and seen[3]["is_error"]

    limit = [says(sdk.TextBlock("You've hit your limit"), error="rate_limit"), result(is_error=True)]
    turns += [limit, limit]
    with pytest.raises(module.PlanUnavailable, match="hit your limit"):
        agent.chat("again")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    monkeypatch.setattr(module.LabAgent, "client", FakeClaude([_Resp([_Block(type="text", text="Here.")], "end_turn")]))
    assert agent.chat("again", on_event=events.append) == "Here." and "hit your limit" in events[-2]["text"]


def test_dashboard_buttons_use_the_routes_methods():
    """Every api() call without a body is a GET; it must not hit a POST-only route (Unlatch/Stop gave HTTP 405)."""
    import re
    from pathlib import Path

    import tonypi.lab.server as server

    web = Path(server.__file__).parent / "web" / "app.js"
    src = Path(server.__file__).read_text()
    post_only = set(re.findall(r'Route\("(/api/[^"]+)", \w+, methods=\["POST"\]\)', src))
    assert "/api/unlatch" in post_only and "/api/stop" in post_only
    gets = re.findall(r'api\([`"](/api/[^`"]+)[`"]\)', web.read_text())
    normalise = lambda p: re.sub(r"\$\{[^}]+\}", "{x}", p)
    post_norm = {re.sub(r"\{[^}]+\}", "{x}", p) for p in post_only}
    assert not [p for p in gets if normalise(p) in post_norm]


@needs_model
def test_dashboard_api(tmp_path, world):
    from starlette.testclient import TestClient

    from tonypi.lab.agent import LabAgent
    from tonypi.lab.server import create_app
    from tonypi.lab.service import Lab

    lab = Lab(world, None, Calibration(), root=tmp_path, live=True)
    try:
        agent = LabAgent(lab, client=FakeClaude([]))
        app = create_app(lab, agent)
        c = TestClient(app)
        assert c.get("/").status_code == 200 and c.get("/static/vendor/three.module.min.js").status_code == 200
        r = c.post("/api/simulate", json={"move": ARM_UP, "start": "home"}).json()
        assert r["passed"]
        assert "arm the body" in c.post("/api/run", json={"report_id": r["report_id"]}).json()["error"]
        assert "console ops" in c.post("/api/console", json={"op": "play"}).json()["error"]
        assert c.post("/api/moves", json={"move": ARM_UP}).json()["saved"] == "salute_low"
        rows = {m["name"]: m for m in c.get("/api/moves").json()["moves"]}
        assert rows["salute_low"]["last_sim"]["passed"]
        with c.websocket_connect("/ws") as ws:
            assert json.loads(ws.receive_text())["event"] in ("frame", "sim", "library")
        locked = TestClient(create_app(lab, agent, token="secret"))
        assert locked.get("/api/status").status_code == 401 and "needs Tony's key" in locked.get("/live").text
        assert locked.get("/api/joints?token=secret").status_code == 200
        assert "<svg" in locked.get("/api/phone.svg").text and locked.get("/desk/").status_code == 200
        assert TestClient(app).get("/desk/").status_code == 200 and TestClient(locked.app).get("/desk/").status_code == 401
    finally:
        lab.live.running = False


@needs_model
def test_a_warning_reaches_the_live_page(tmp_path, world):
    from tonypi.lab.service import Lab

    lab, told = Lab(world, None, Calibration(), root=tmp_path, live=False), []
    lab.listeners.append(told.append)
    lab._heard(bus.Event("warn", {"text": "My camera is gone.", "kind": "camera"}))
    assert told[0]["event"] == "warn" and told[0]["text"] == "My camera is gone."


@needs_model
def test_the_live_page_shows_and_does_every_move_by_name(tmp_path, world, monkeypatch):
    from starlette.testclient import TestClient

    from tonypi.core.client import BodyClient
    from tonypi.core.feed import EyeWriter
    from tonypi.lab.server import create_app
    from tonypi.lab.service import Lab

    robot, asked = FakeRobot({s: Calibration().to_pulse(s, 0.0) for s in JOINTS}), []
    robot.moves = lambda: [{"name": "wave_right", "ok": False, "why": "too warm", "description": "", "source": "basic moves"},
                           {"name": "walk_forward", "ok": True, "description": "walk", "source": "basic moves"},
                           {"name": "nod", "ok": True, "description": "", "source": "head"}]
    robot.act = lambda name, count: asked.append(name) or {"state": "done"}
    lab = Lab(world, robot, Calibration(), root=tmp_path, live=False)
    c = TestClient(create_app(lab, agent=None))
    assert c.get("/live").status_code == 200
    lab.library.save(validate(ARM_UP))
    can = {m["name"]: m for m in c.get("/api/can").json()["moves"]}
    assert can["wave_right"]["why"] == "too warm" and "nod" not in can and can["salute_low"]["own"]
    assert can["walk_forward"] == {"name": "walk_forward", "description": can["walk_forward"]["description"], "tags": ["walk"],
                                   "count": 3, "own": False, "done": False, "why": None}
    walk = c.post("/api/simulate", json={"name": "turn_left", "count": 3}).json()
    assert walk["passed"] and 30 < walk["metrics"]["yaw_deg"] < 60 and walk["metrics"]["max_tilt_deg"] < 25
    crane = c.post("/api/simulate", json={"name": "pose_crane", "count": 1}).json()  # on one leg: his ankle balances
    assert crane["passed"] and crane["metrics"]["max_tilt_deg"] < 25
    for name, m in can.items():
        if m["tags"] != ["walk"]:  # every one of them compiles: a page that offers it must be able to show it
            assert not compile_move(lab.resolve_move(name=name), lab.cal, lab.start_pose("stand")[0])["errors"], name
    assert c.post("/api/do", json={"move": "bow"}).json() == {"job": {"state": "done"}} and asked == ["bow"]
    assert c.post("/api/do", json={"move": "salute_low"}).json()["job"] and robot.played and asked == ["bow"]
    assert next(m["done"] for m in c.get("/api/can").json()["moves"] if m["name"] == "salute_low")  # his body has done it
    assert c.get("/api/practise").json() == {"moves": [], "minutes": 5}  # it is none of his dreams
    monkeypatch.setattr(BodyClient, "look_around", lambda self: {"jpeg": b"wide", "shows": "the room", "why": None})
    assert c.get("/desk/pictures/" + c.post("/api/around").json()["photo"]).content == b"wide"
    assert c.get("/eye/head.jpg").status_code == 404
    writer, told = EyeWriter("head", 64, 48), bus.subscribe("home.watch")
    writer.write(np.zeros((48, 64, 3), np.uint8))
    first = c.get("/eye/head.jpg")
    assert first.content[:2] == b"\xff\xd8" and c.get("/eye/passwd.jpg").status_code == 404
    writer.write(np.ones((48, 64, 3), np.uint8))
    assert int(c.get(f"/eye/head.jpg?after={first.headers['x-seq']}").headers["x-seq"]) > int(first.headers["x-seq"])
    writer.close()
    assert c.post("/api/desk", json={}).json()["seconds"] == told.get(2).data["seconds"]


@needs_model
def test_everyday_mcp_lab_tools(tmp_path, world):
    from mcp.server.mcpserver.exceptions import ToolError

    from tonypi import mcp_server as server
    from tonypi.lab.server import open_door
    from tonypi.lab.service import Lab

    cal = Calibration()
    robot = FakeRobot({s: cal.to_pulse(s, 0.0) for s in JOINTS})
    with pytest.raises(ToolError, match="does not answer"):
        server.lab_moves()
    door = open_door(there := Lab(world, robot, cal, root=tmp_path, live=False))
    try:
        assert server.lab_moves()["moves"] == [] and "left_knee" in server.lab_moves()["stand"]
        for r in json.loads((REPO_DATA_DIR / "dreams.json").read_text())["dreams"]:
            there.library.save(r["move"])
        there.library.note_trial(there.library.get("lean_back_10deg")["move"], {"ok": True, "broken_off": False})
        moves = server.lab_moves()
        assert moves["moves"] == []  # all of them are in rows, whatever is counted
        name, row = next(r for r in moves["dreamed"].items() if r[0].startswith("lean_back_"))
        assert name.startswith("lean_back_10/") and name.endswith("deg")
        assert row == {"does": "Lean so many degrees back and straighten up", "ok on the body": ["lean_back_10deg"]}
        assert server.lab_save(ARM_UP)["saved"] == "salute_low"
        out = server.lab_try(ARM_UP, execute=True)
        assert out["executed"] and robot.played
        with pytest.raises(ToolError, match="outside its calibrated range"):
            server.lab_save({"name": "bad", "keyframes": [{"ms": 3000, "pose": {"left_shoulder_pitch": -172}}]})
        assert "crouch" in server.lab_dream()["about"]
        assert server.simulate_motion([{"ms": 300, "pos": {"5": 700, "13": 700}}], start="home")["fell"]
        with pytest.raises(ToolError, match="unknown start pose 'prone'"):
            server.simulate_motion([{"ms": 300, "pos": {"5": 700}}], start="prone")
        robot.state_["stop_latched"] = True
        with pytest.raises(ToolError, match="latch"):
            server.lab_run("salute_low")
    finally:
        door.should_exit = True
