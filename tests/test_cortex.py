"""The brain-region harness (src/tonypi/cortex, docs/CORTEX.md): regions in isolation, the whole loop in simulation,
and the safety contract with tonyd."""

from __future__ import annotations

import fcntl
import os

import pytest

from tonypi.cortex import PRESETS, Brain, SimBody, SimObject
from tonypi.cortex.body import MotionRefused, Observation, TonydBody
from tonypi.cortex.brainstem import MOTION_FAMILIES, Hypothalamus, Interoception
from tonypi.cortex.cerebellum import Cerebellum
from tonypi.cortex.columns import ColumnEnsemble, to_points
from tonypi.cortex.experiment import CHAIR, SCENARIOS, TABLE, run, run_one, table
from tonypi.cortex.prefrontal import parse_goal
from tonypi.cortex.workspace import Content, Workspace


# ---- workspace ---------------------------------------------------------------------------------------------------

def test_workspace_ignition_slots_and_habituation():
    t = [0.0]
    ws = Workspace(ignition=0.4, slots=2, habituation_s=10, clock=lambda: t[0])
    heard = []
    ws.subscribe(heard.append)
    ws.post(Content("percept", "x", "a", salience=0.9))
    ws.post(Content("percept", "x", "b", salience=0.6))
    ws.post(Content("percept", "x", "c", salience=0.5))
    ws.post(Content("percept", "x", "weak", salience=0.1))
    won = ws.cycle()
    assert [c.key for c in won] == ["a", "b"]  # capacity 2, most salient first
    assert [c.key for c in heard] == ["a", "b"]
    t[0] = 1.0
    ws.post(Content("percept", "x", "a", salience=0.9))  # same thing again, 1 s later: habituated
    assert [c.key for c in ws.cycle()] == ["c"]
    assert ws.posts == 5 and ws.ignitions == 3


def test_surprise_raises_salience():
    ws = Workspace(ignition=0.5, slots=1, clock=lambda: 0.0)
    ws.post(Content("percept", "x", "boring", salience=0.45))
    ws.post(Content("prediction_error", "x", "surprising", salience=0.3, surprise=1.0))
    assert ws.cycle()[0].key == "surprising"


# ---- cerebellum ----------------------------------------------------------------------------------------------------

def test_cerebellum_learns_turn_asymmetry_and_goes_the_long_way():
    cb = Cerebellum(lr=0.4)
    # Untuned prior is symmetric: a 90 deg right turn goes right.
    assert cb.plan_turn(-90)[0] == "turn_right"
    for _ in range(15):
        cb.update({"skill": "turn_left", "count": 3, "state": "done", "yaw_deg": 27.0, "duration_s": 4.5})
        cb.update({"skill": "turn_right", "count": 3, "state": "done", "yaw_deg": -6.0, "duration_s": 4.5})
    assert cb.model("turn_left").yaw_per_step == pytest.approx(9.0, abs=0.3)
    assert cb.model("turn_right").yaw_per_step == pytest.approx(-2.0, abs=0.3)
    # 2 deg/step would need 45 steps; 270 deg left at 9 deg/step is 30: the learned model goes left.
    assert cb.plan_turn(-90)[0] == "turn_left"
    assert cb.plan_turn(-20)[0] == "turn_right"
    assert cb.errors[-1] < cb.errors[0]


def test_cerebellum_falls_raise_risk_and_surprise():
    ws = Workspace(clock=lambda: 0.0)
    cb = Cerebellum(ws)
    p0 = cb.predict("walk_forward", 3).fall_p
    s = cb.update({"skill": "walk_forward", "count": 3, "state": "failed", "said": ["fell"], "lying_after": True})
    assert cb.predict("walk_forward", 3).fall_p > p0
    assert s > 0.5 and any(c.kind == "prediction_error" for c in ws.pending)


def test_cerebellum_seeds_from_tonyd_job_log(tmp_path):
    log = tmp_path / "jobs.jsonl"
    log.write_text("\n".join('{"skill": "turn_left", "count": 2, "state": "done", "yaw_deg": 20.0}' for _ in range(20))
                   + "\nnot json\n")
    cb = Cerebellum()
    assert cb.seed_from_jobs(log) == 20
    assert cb.model("turn_left").yaw_per_step == pytest.approx(10.0, abs=0.2)
    assert cb.errors == []
    cb.save(tmp_path / "cb.json")
    cb2 = Cerebellum()
    cb2.load(tmp_path / "cb.json")
    assert cb2.model("turn_left").yaw_per_step == cb.model("turn_left").yaw_per_step


# ---- thousand-brains columns ---------------------------------------------------------------------------------------

def _look(ens, objects, x=0.0, y=0.0, heading=0.0, seed=0):
    body = SimBody(objects, seed=seed, x=x, y=y, heading_deg=heading)
    return ens.sense(to_points(body.observe(), x, y, heading))


def test_columns_tell_a_chair_from_a_table_by_their_features():
    ens = ColumnEnsemble(n_columns=3)
    ens.learn("chair", CHAIR)
    ens.learn("table", TABLE)
    objects = [SimObject("chair", 1.4, -0.2, CHAIR), SimObject("table", 1.6, 0.6, TABLE)]
    recs = {}
    for i in range(3):
        recs = {r.name: r for r in _look(ens, objects, seed=i)}
    assert {"chair", "table"} <= set(recs)
    assert abs(recs["chair"].x - 1.4) < 0.25 and abs(recs["chair"].y + 0.2) < 0.25
    assert abs(recs["table"].x - 1.6) < 0.25 and abs(recs["table"].y - 0.6) < 0.25


def test_legs_alone_do_not_make_a_table():
    ens = ColumnEnsemble(n_columns=3)
    ens.learn("table", TABLE)
    ens.learn("chair", CHAIR)
    for i in range(3):
        names = {r.name for r in _look(ens, [SimObject("chair", 1.2, 0.0, CHAIR)], seed=i)}
    assert "chair" in names and "table" not in names


def test_unexplained_features_become_a_new_object():
    ens = ColumnEnsemble(novelty_repeats=2)
    first = _look(ens, [SimObject("duck", 1.0, 0.1)], seed=1)
    second = _look(ens, [SimObject("duck", 1.0, 0.1)], seed=2)
    assert not first and any(r.name == "duck" and r.novel for r in second)
    assert "duck" in ens.known


def test_lateral_voting_boosts_shared_hypotheses():
    def evidence(lateral):
        ens = ColumnEnsemble(n_columns=3, lateral=lateral)
        ens.learn("table", TABLE)
        for i in range(2):
            recs = _look(ens, [SimObject("table", 1.5, 0.0, TABLE)], seed=i)
        return next(r.evidence for r in recs if r.name == "table")

    assert evidence(0.5) > evidence(0.0)


# ---- hypothalamus ------------------------------------------------------------------------------------------------

def test_stop_latch_vetoes_all_motion():
    h = Hypothalamus(Workspace(clock=lambda: 0.0), auto_get_up=True)
    d = h.update(Interoception(battery_v=12.3, hottest_c=40, latched=True, lying=True), 0.2)
    assert MOTION_FAMILIES <= d.vetoes


def test_low_battery_and_heat_veto_body_work_but_not_rest():
    h = Hypothalamus(Workspace(clock=lambda: 0.0))
    for intero in (Interoception(battery_v=10.8, hottest_c=40), Interoception(battery_v=12.0, hottest_c=72)):
        d = h.update(intero, 0.2)
        assert {"move", "gesture", "get_up"} <= d.vetoes and "posture" not in d.vetoes


def test_lying_vetoes_get_up_unless_policy_allows():
    ws = Workspace(clock=lambda: 0.0)
    assert "get_up" in Hypothalamus(ws).update(Interoception(lying=True), 0.2).vetoes
    assert "get_up" not in Hypothalamus(ws, auto_get_up=True).update(Interoception(lying=True), 0.2).vetoes


# ---- prefrontal ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,kind,target", [
    ("Hey Tony, go to the red ball", "approach", "red_ball"),
    ("find the chair", "find", "chair"),
    ("look at the door", "face", "door"),
    ("wave", "gesture", "wave"),
    ("greet the cat", "approach", "cat"),
    ("go explore", "explore", ""),
])
def test_parse_goal(text, kind, target):
    spec = parse_goal(text)
    assert spec["kind"] == kind and spec.get("target", "") == target


def test_turn_parse_and_unknown_requests():
    assert parse_goal("turn right 45 degrees")["args"]["deg"] == -45
    assert parse_goal("turn around")["args"]["deg"] == 180
    assert parse_goal("compose a sonnet") is None


def test_system2_deliberates_only_when_system1_cannot():
    calls = []

    def deliberator(situation):
        calls.append(situation)
        return {"thought": "the ball is the toy", "goals": [{"kind": "approach", "target": "red_ball"},
                                                             {"kind": "fly"}]}

    brain = Brain(SimBody([SimObject("red_ball", 0.8, 0.0)]), PRESETS["balanced"], deliberator=deliberator)
    assert brain.request("wave") and not calls
    goals = brain.request("bring me your toy")
    assert len(calls) == 1 and calls[0]["request"] == "bring me your toy" and "map" in calls[0]
    assert [g.label() for g in goals] == ["approach:red_ball"]  # the invalid "fly" goal is dropped


# ---- the whole loop ------------------------------------------------------------------------------------------------

def test_fetch_behind_reaches_the_ball_and_learns():
    r = run_one(PRESETS["balanced"], SCENARIOS["fetch_behind"], seed=1)
    assert r["success"] and r["reached"]
    assert r["learned_turn_deg_per_step"]["turn_left"] > 6.5  # prior was 6, true ~9


def test_cluttered_needs_object_models():
    assert run_one(PRESETS["balanced"], SCENARIOS["cluttered"], seed=0)["reached"]
    assert not run_one(PRESETS["reflexive"], SCENARIOS["cluttered"], seed=0)["reached"]


def test_prediction_error_messaging_sends_fewer_messages():
    pe = run_one(PRESETS["balanced"], SCENARIOS["cluttered"], seed=3)
    chatty = run_one(PRESETS["chatty"], SCENARIOS["cluttered"], seed=3)
    assert pe["reached"] == chatty["reached"]
    assert pe["messages"] < chatty["messages"] / 2


def test_latched_robot_never_moves():
    body = SimBody([SimObject("red_ball", 1.0, 0.0)])
    body.latch()
    brain = Brain(body, PRESETS["balanced"])
    brain.request("go to the red ball")
    brain.run(max_seconds=60, until_idle=False)
    assert not body.jobs and all(not c.startswith("head") for c in body.calls)


def test_fall_then_library_get_up_then_continue():
    body = SimBody([SimObject("red_ball", 1.2, 0.0)], seed=0, fall_scale=8.0)
    brain = Brain(body, PRESETS["balanced"], seed=0)
    brain.request("go to the red ball")
    brain.run(max_seconds=900)
    assert brain.falls >= 1
    assert "get_upx1" in body.calls
    skills = {j["skill"] for j in body.jobs}
    assert skills <= set(body.available())  # only library actions


def test_stream_and_episodes_are_logged(tmp_path):
    cfg = PRESETS["balanced"].with_(log_dir=str(tmp_path))
    brain = Brain(SimBody([SimObject("red_ball", 0.9, 0.2)], seed=2), cfg, seed=2)
    brain.request("go to the red ball")
    brain.run(max_seconds=300)
    assert (tmp_path / "stream.jsonl").read_text().count("\n") == brain.ws.ignitions
    assert (tmp_path / "episodes.jsonl").exists() and (tmp_path / "cerebellum.json").exists()


def test_experiment_table(tmp_path):
    rows = run(["balanced", "reflexive"], ["fetch_behind"], [0], tmp_path)
    assert len(rows) == 2 and (tmp_path / "results.jsonl").exists()
    assert "| fetch_behind | balanced | 1 |" in table(rows)


# ---- the real robot's port ------------------------------------------------------------------------------------------

class FakeTonyd:
    def __init__(self):
        self.calls = []

    def call(self, op, timeout=10.0, **kw):
        self.calls.append((op, kw))
        if op == "catalog":
            return {"skills": {"wave": {"available": True}, "turn_left": {"available": True},
                               "dance": {"available": True}, "kick_left": {"available": False}}}
        if op == "execute":
            return {"job": {"skill": kw["skill"], "count": kw["count"], "state": "done"}}
        raise AssertionError(op)

    def state(self):
        return {"battery_mv": 12000, "stop_latched": False}

    def stop(self, latch=False):
        self.calls.append(("stop", {"latch": latch}))

    def head(self, pan_deg, tilt_deg):
        return {"pan": pan_deg, "tilt": tilt_deg}

    def snapshot(self):
        return {"path": "/nonexistent.jpg", "head_deg": {"pan": 10}}


def test_tonyd_body_is_observe_only_by_default():
    t = FakeTonyd()
    body = TonydBody(client=t)
    with pytest.raises(MotionRefused):
        body.execute("wave")
    assert not any(op == "execute" for op, _ in t.calls)


def test_tonyd_body_uses_everyday_execute_only(tmp_path):
    t = FakeTonyd()
    body = TonydBody(client=t, allow_motion=True, lock_path=str(tmp_path / "robot.lock"),
                     vision=lambda path, pan: [Observation("vision", "red", pan, 1.0)])
    assert body.available() == {"wave", "turn_left"}  # "dance" isn't everyday, kick_left isn't available
    with pytest.raises(MotionRefused):
        body.execute("dance")
    assert body.execute("turn_left", 9)["count"] == 5  # tonyd's count limit
    assert [op for op, _ in t.calls if op not in ("catalog",)] == ["execute"]
    body.stop()
    assert t.calls[-1] == ("stop", {"latch": False})  # the cortex never sets or clears the owner's latch
    assert body.observe()[0].bearing_deg == 10
    body.close()


def test_tonyd_body_respects_the_shared_robot_lock(tmp_path):
    lock = tmp_path / "robot.lock"
    fd = os.open(lock, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        with pytest.raises(MotionRefused):
            TonydBody(client=FakeTonyd(), allow_motion=True, lock_path=str(lock))
    finally:
        os.close(fd)


def test_claude_deliberator_uses_opus_with_structured_goals():
    from types import SimpleNamespace

    from tonypi.cortex.prefrontal import CLAUDE_DEFAULT_MODEL, claude_deliberator

    sent = {}

    class Messages:
        def create(self, **kw):
            sent.update(kw)
            text = ('{"thought": "the toy is the ball", "goals": [{"kind": "approach", "target": "red_ball", '
                    '"args": {"deg": null, "then": "wave", "seconds": null, "text": null}}]}')
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)])

    client = SimpleNamespace(beta=SimpleNamespace(messages=Messages()))
    plan = claude_deliberator(client=client)({"request": "bring me your toy"})
    assert sent["model"] == CLAUDE_DEFAULT_MODEL == "claude-opus-5-6"
    assert sent["output_config"]["format"]["type"] == "json_schema" and sent["fallbacks"] == "default"
    assert plan["goals"] == [{"kind": "approach", "target": "red_ball", "args": {"then": "wave"}}]

    for reason in ("refusal", "schema_enforcement_failed", "max_tokens"):
        Messages.create = lambda self, **kw: SimpleNamespace(stop_reason=reason, content=[
            SimpleNamespace(type="text", text='{"thought": "cut o')])
        assert claude_deliberator(client=client)({"request": "x"})["goals"] == []


def test_claude_vision_turns_labels_into_bearings(tmp_path):
    from types import SimpleNamespace

    from tonypi.cortex.body import claude_vision

    img = tmp_path / "snap.jpg"
    img.write_bytes(b"\xff\xd8fake")
    sent = {}

    class Messages:
        def create(self, **kw):
            sent.update(kw)
            text = ('{"objects": [{"label": "Red Ball", "x_center": 0.25, "distance_m": 1.2, "confidence": 0.9},'
                    '{"label": "door", "x_center": 0.5, "distance_m": null, "confidence": 0.8}]}')
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)])

    obs = claude_vision(client=SimpleNamespace(beta=SimpleNamespace(messages=Messages())))(str(img), 10.0)
    assert sent["model"] == "claude-opus-5-6"
    assert sent["messages"][0]["content"][0]["type"] == "image"
    assert (obs[0].feature, obs[0].bearing_deg, obs[0].distance_m) == ("red_ball", 29.5, 1.2)
    # The middle of the picture is not quite the middle of the lens. No distance: less sure.
    assert obs[1].bearing_deg == pytest.approx(10, abs=3) and obs[1].confidence == pytest.approx(0.4)


def test_tonyd_body_reuses_a_look_until_something_moves(tmp_path):
    t = FakeTonyd()
    looks = []
    body = TonydBody(client=t, allow_motion=True, lock_path=str(tmp_path / "robot.lock"),
                     vision=lambda path, pan: looks.append(pan) or [Observation("vision", "red", pan, 1.0)])
    body.observe()
    body.observe()
    assert len(looks) == 1  # the second look reuses the first (cloud calls are slow and billed)
    body.head(20, 0)
    body.observe()
    body.execute("wave")
    body.observe()
    assert len(looks) == 3
    body.close()
