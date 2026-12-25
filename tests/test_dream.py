"""What the simulator does by itself: dream up moves, run ahead of real ones and learn from them, answer the brains."""

import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from conftest import until
from test_stance import LAID

from tonypi.brain import store
from tonypi.core import bus
from tonypi.core.client import BodyClient, BodyError, LabClient
from tonypi.lab import dream
from tonypi.lab.moves import compile_move, read_file, standing
from tonypi.lab.robot import RobotLink
from tonypi.lab.service import Lab
from tonypi.lab.sim import World, model_path
from tonypi.lab.worlds import FIELDS, sample, variant
from tonypi.motion.library import REPO_DATA_DIR
from tonypi.tonyd import server

if not Path(model_path()).exists():
    pytest.skip("no MuJoCo model of Tony here (tools/fetch_model.py)", allow_module_level=True)


@pytest.fixture(scope="module")
def world():
    return World(threads=3)


@pytest.fixture
def idle(world, tmp_path, monkeypatch):
    voice = {"session": "off", "busy": False, "companion": {"speaking": False}}
    monkeypatch.setattr(dream.VoiceClient, "status", lambda self: voice)
    monkeypatch.setattr(dream, "cpu_celsius", lambda: 45)
    store.set_autonomy(dream_mode="until-stop", body_paused_until=time.time() + 600)
    d = dream.Dreamer(tmp_path / "lab", world=world, seed=1)
    monkeypatch.setattr(d, "why_not", lambda: None)
    try:
        yield d, voice
    finally:
        d.close()


def test_dreams_need_a_quiet_voice_and_idle_body(idle, monkeypatch):
    d, voice = idle
    assert d._idle_mode() == "until-stop"  # a sleeping voice and a body pause allow simulation
    voice.update(session="on", idle_s=dream.IDLE_S)
    assert d._idle_mode() == "until-stop"
    for busy in ({"busy": True}, {"session": "starting"}, {"autonomy": {"session": {"goal": "g1"}}},
                 {"idle_s": 1}, {"companion": {"speaking": True}},
                 {"companion": {"speaking": False, "ago_s": {"addressed": 2}}, "session": "off"}):
        with monkeypatch.context() as m:
            m.setattr(dream.VoiceClient, "status", lambda self: voice | busy)
            with pytest.raises(dream.InterruptedDream):
                d._idle_mode()
    store.set_autonomy(paused_until=time.time() + 60)
    with pytest.raises(dream.InterruptedDream, match="paused"):
        d._idle_mode()
    store.set_autonomy(paused_until=0)
    monkeypatch.setattr(d, "why_not", lambda: "saving the battery")
    with pytest.raises(dream.InterruptedDream, match="battery"):
        d._idle_mode()


def test_no_unattended_loop_when_voice_is_unreachable():
    assert dream.voice_busy() == "waiting for voice status"


def test_repeat_without_backoff_yields_to_speech_and_stays_stopped(idle, monkeypatch):
    d, voice = idle
    seen, waits = [], []

    def simulate(about, another):
        assert not another  # nobody waits for anything
        seen.append(about)
        d.mind.rounds += 1
        if len(seen) == 2:
            voice["companion"]["speaking"] = True
        if len(seen) == 4:
            store.set_autonomy(dream_mode="off")
        return []

    def wait(seconds):
        waits.append(seconds)
        if d.state == "waiting for quiet":
            voice["companion"]["speaking"] = False
        if len(waits) == 5:
            d.running = False

    monkeypatch.setattr(d.mind, "round", simulate)
    monkeypatch.setattr(d, "_sleep", wait)
    monkeypatch.setattr(d, "harvest", lambda **kw: pytest.fail("harvested after interruption"))
    d.run()
    assert seen == ["crouch", "lean_forward", "lean_back", "lean_left"]
    assert waits == [0, 2, 0, 2, 2] and d.state == "idle dreams stopped"
    assert {dream.next_effect(i) for i in range(len(dream.EFFECTS))} == {e.name for e in dream.EFFECTS.values() if not e.travels}


def test_speech_interrupts_a_real_simulation_between_batches(idle, monkeypatch):
    d, voice = idle
    run, batches = d.mind.world.run, []

    def speak(moves, *args, **kwargs):
        batches.append(len(moves))
        result = run(moves, *args, **kwargs)
        voice["companion"]["speaking"] = True
        return result

    monkeypatch.setattr(d.mind.world, "run", speak)
    d.mind.checkpoint = d._checkpoint
    with pytest.raises(dream.InterruptedDream, match="quiet"):
        d.mind.play([d.mind.ideas[0]] * 100)
    assert len(batches) == 1 and batches[0] < 100


def test_one_request_does_not_reenable_idle_dreams(idle, monkeypatch):
    d, _ = idle
    store.set_autonomy(dream_mode="off")
    d._asked.put({"about": "crouch", "seconds": 60, "idea": {"name": "nod", "keyframes": [{"ms": 600, "pose": {"left_knee": 60}}]}})
    seen = []

    def simulate(about, another):
        assert another
        seen.extend([about, d.mind.wish.origin])
        d.until = 0
        return []

    monkeypatch.setattr(d.mind, "round", simulate)
    monkeypatch.setattr(d, "harvest", lambda ripe, wish: seen.append((ripe, wish)))
    monkeypatch.setattr(d, "_sleep", lambda seconds: setattr(d, "running", not seconds))
    d.run()
    assert seen == ["crouch", "nod", (0, True)] and d.mind.wish is None and d.state == "idle dreams stopped"


def test_a_stop_for_his_body_does_not_end_the_dreams(idle):
    """Nothing moves while he dreams, and "stop!" on the way across the carpet has nothing to do with it. They end when
    somebody says so in words."""
    from tonypi.brain import cli

    d, _ = idle
    heard = bus.subscribe("stopped")
    bus.publish("stopped", {"latched": True}, src="tonyd")
    assert heard.get(2).data["latched"] and d._idle_mode() == "until-stop"
    assert cli.main(["autonomy", "wander", "60"]) == cli.main(["autonomy", "stop"]) == 0
    assert d._idle_mode() == "until-stop"  # that was about the wandering
    assert cli.main(["autonomy", "stop"]) == 0
    with pytest.raises(dream.InterruptedDream, match="stopped"):
        d._idle_mode()


def test_repeat_only_saves_moves_passing_at_least_58_of_64_worlds(idle, monkeypatch):
    d, _ = idle
    d.mind.checkpoint = d._checkpoint
    d.mind.elites = {("crouch", step): dream.Elite(d.mind.ideas[0], step, 10, 1) for step in (2, 3)}

    def shares(ideas, n):
        assert n == 64
        return [57 / n, 58 / n], [3, 2]

    monkeypatch.setattr(d.mind, "shares", shares)
    monkeypatch.setattr(d, "_save", lambda key, *args: dream.called(*key))
    assert d.harvest(ripe=0) == ["crouch_2cm"]
    assert ("crouch", 3) not in d.mind.elites


def test_the_more_he_found_the_more_he_checks_and_an_interruption_costs_little(idle, monkeypatch):
    d, _ = idle
    d.mind.checkpoint = d._checkpoint
    d.mind.elites = {(kind, step): dream.Elite(d.mind.ideas[0], 99, 10, 1) for kind in ("lean_back", "bob") for step in range(2, 18)}
    d.library.save(d.mind.move_of(d.mind.ideas[0], "bob_17x", dream.EFFECTS["bob"]))
    checked, before = [], len(d.library.own())

    def shares(ideas, n):
        if len(checked) == 1:
            store.set_autonomy(dream_mode="off")
            raise dream.InterruptedDream("someone needs him")
        checked.append(len(ideas))
        return [1.0] * len(ideas), [99] * len(ideas)

    monkeypatch.setattr(d.mind, "shares", shares)
    with pytest.raises(dream.InterruptedDream):
        d.harvest(ripe=0)
    assert checked == [4] and len(d.library.own()) - before == 4
    assert {dream.called(*k) for k, e in d.mind.elites.items() if e.saved} == {
        "lean_back_85deg", "lean_back_80deg", "bob_16x", "lean_back_75deg"}  # bob_17x he only does better now: it waits
    store.set_autonomy(dream_mode="until-stop")
    checked += [0]
    assert len(d.harvest(ripe=0)) == 7 and checked[2:] == [4, 3]  # a quarter of the 28 that wait


def test_stop_during_final_worlds_prevents_save(idle, monkeypatch):
    d, _ = idle
    key = ("go_forward", 100)
    d.mind.elites[key] = dream.Elite(d.mind.ideas[0], 200, 10, 1)
    d.mind.checkpoint = d._checkpoint

    def shares(ideas, n):
        assert n == 64
        store.set_autonomy(dream_mode="off")
        return [1.0], [200]

    monkeypatch.setattr(d.mind, "shares", shares)
    with pytest.raises(dream.InterruptedDream, match="stopped"):
        d.harvest(ripe=0)
    assert not d.library.has(dream.called(*key)) and not d.mind.elites[key].saved


def test_what_holds_up_in_a_dream_is_kept(world, tmp_path, monkeypatch):
    from tonypi.lab.dream import EFFECTS, Dreamer, called, what_for

    (tmp_path / "none.json").write_text('{"made": null, "dreams": []}')
    monkeypatch.setattr("tonypi.lab.dream.GIVEN", tmp_path / "none.json")  # all that is found is his own
    dreamer = Dreamer(tmp_path / "lab", world=world, seed=1)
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
    again = Dreamer(tmp_path / "lab", world=world, seed=2)  # he remembers after a restart
    again.close()
    assert again.mind.elites.keys() == dreamer.mind.elites.keys() and again.mind.tried == dreamer.mind.tried
    move = again.library.get(names[0])["move"]
    given_up = what_for(move)
    assert called(*given_up) == names[0] and what_for(move | {"author": "claude"}) is None
    again.library.delete(names[0])  # his body could not do it: he looks for another way
    again.harvest(most=0)
    assert given_up not in again.mind.elites and len(again.mind.elites) == len(dreamer.mind.elites) - 1


def test_he_takes_over_once_what_a_faster_computer_dreamed(world, tmp_path):
    """All of it is there to practise at once, nothing of his own gets lost, and what he gave up does not come back."""
    from tonypi.lab.check import simulator
    from tonypi.lab.dream import EFFECTS, GIVEN, Dreamer, called, what_for
    from tonypi.lab.practice import plan

    file = json.loads(GIVEN.read_text())
    given = file["dreams"]
    assert file["stand"] == [round(standing()[s], 1) for s in range(1, 17)]  # else: tonypi-lab dream, then dream --pass-on
    assert file["simulator"] == simulator(world.physics)  # the same after a correction of the simulator
    assert len(given) > 40 and all(r["share"] >= 0.9 and not EFFECTS[r["effect"]].travels for r in given)
    assert all(what_for(r["move"]) == (r["effect"], r["step"]) for r in given)
    lab, heard = tmp_path / "lab", bus.subscribe("dreamed", "skill_saved")
    (lab / "moves").mkdir(parents=True)
    his, other = (next(r["move"] for r in given if r["effect"] == e) for e in ("crouch", "lean_back"))
    his = his | {"description": "His own way to crouch"}
    (lab / "moves" / f"{his['name']}.json").write_text(json.dumps({"move": his, "trials": {"ok": 3, "failed": 0}}))
    first = Dreamer(lab, world=world, seed=1)
    first.close()
    assert {r["name"] for r in first.library.own()} == {called(r["effect"], r["step"]) for r in given}
    assert first.library.get(his["name"])["move"] == his and first.library.get(other["name"])["move"] == other
    assert len(first.mind.elites) == len(given) - 1 and heard.get(0.1) is None  # no news: nobody has to hear it all
    assert not any(e.doubted for e in first.mind.elites.values())
    assert len(plan(first.library)) > 20
    first.library.delete(other["name"])  # his body could not do it
    again = Dreamer(lab, world=world, seed=1)
    again.close()
    again.harvest(most=0)
    assert not again.library.has(other["name"]) and what_for(other) not in again.mind.elites


def test_when_he_stands_differently_every_dream_has_to_hold_up_again(world, tmp_path, monkeypatch):
    """The same once he has found out something about himself. What does not hold up any more loses its place, but not what
    his body has done."""
    from tonypi.lab.dream import Dreamer, Elite, called
    from tonypi.lab.worlds import Belief

    (tmp_path / "none.json").write_text('{"made": null, "dreams": []}')
    monkeypatch.setattr("tonypi.lab.dream.GIVEN", tmp_path / "none.json")
    lab, heard = tmp_path / "lab", bus.subscribe("dreamed", "skill_saved")
    bent = {**standing(), 3: standing()[3] + 8, 11: standing()[11] + 8}  # how he stood before
    fine, shaky, proven, forgotten = keys = [("both_hands_up", 4), ("crouch", 3), ("crouch", 4), ("lean_left", 5)]
    with monkeypatch.context() as before:
        before.setattr("tonypi.lab.dream.standing", lambda: bent)
        dreamer = Dreamer(lab, world=world, seed=1)
        dreamer.close()
        for key in keys:
            idea = dreamer.mind.ideas[0].copy(angles=np.full((1, 16), 5.0))
            dreamer.mind.elites[key] = Elite(idea, 1.0, -5.0, 0.95, saved=True)
            dreamer._save(key, dreamer.mind.elites[key], 0.95, 1.0)
        del dreamer.mind.elites[forgotten]
        dreamer._write()
    file = lambda key: lab / "moves" / f"{called(*key)}.json"  # noqa: E731
    file(proven).write_text(json.dumps(json.loads(file(proven).read_text()) | {"trials": {"ok": 1, "failed": 0}}))
    while heard.get(0.1):
        pass

    checked = []

    def shares(ideas, n):
        checked.append(len(ideas))
        return [0.95 if e.name == "both_hands_up" else 0.5 for e, _ in ideas], [e.step * 5.0 for e, _ in ideas]

    now = Dreamer(lab, world=world, seed=1)
    now.close()
    monkeypatch.setattr(now.mind, "shares", shares)
    assert not file(forgotten).exists() and all(e.doubted for e in now.mind.elites.values())
    assert now.harvest(most=9) == [called(*fine)] and [*now.mind.elites] == [fine] and heard.get(0.1) is None  # no news
    knees = json.loads(file(fine).read_text())["move"]["keyframes"][-1]["pose"]
    assert knees["left_knee"] == pytest.approx(standing()[3], abs=0.1)  # it ends in the pose he stands in now
    assert file(proven).exists() and not file(shaky).exists() and len([*(lab / "deleted").iterdir()]) == 2
    now.harvest()
    assert checked == [3]  # once

    learned = Belief(lab / "worlds.json", centre=world.physics.centre_mm)
    learned.told["ahead"] += 12
    learned.save()
    now.harvest()
    assert checked == [3, 1] and not now.mind.elites[fine].doubted

    monkeypatch.setattr("tonypi.lab.physics.SPRINGY", 0.5)  # somebody corrects the carpet of the simulator
    corrected = Dreamer(lab, world=world, seed=1)
    corrected.close()
    assert corrected.mind.elites[fine].doubted


def test_what_counts_is_how_long_how_far_and_that_he_stands(world):
    """One leg, a kick, arms spread, a foot put ahead: each of the kinds sees what it is about, and its mirror image does not."""
    from tonypi.lab.calibration import Calibration
    from tonypi.lab.dream import Idea, Mind
    from tonypi.lab.physics import Variant

    mind = Mind(world, Calibration(), standing(), seed=1)

    def known(name):
        return mind.idea_of(read_file(REPO_DATA_DIR / "moves" / f"{name}.json")["move"])

    def feet(**where):
        pose = mind.reach.move(mind.stand, feet={side: [left, ahead, 0] for side, (left, ahead) in where.items()})
        return Idea((pose - mind.stand)[None], np.array([900]), np.array([600]))

    names = ("one_leg_left", "kick_right", "arms_out", "sway", "flap_wings", "squat")
    like_his = variant([typical for typical, _ in FIELDS.values()])
    _, _, got = mind.play([known(name) for name in names], [like_his] * len(names))
    assert 5 < got["on_left_leg"][0] < 7 and got["on_right_leg"][0] < 0.3
    assert 4 < got["right_kick"][1] < 7 and got["left_kick"][1] < 1 and 2 < got["on_left_leg"][1] < 4
    assert got["both_hands_out"][2] > 8 and got["both_hands_out"][1] < 4
    assert [[got[k][i] for k in ("sway", "flap", "bob")] for i in (3, 4, 5)] == [[2, 0, 0], [0, 4, 0], [0, 1, 1]]
    polished = [Variant(friction=0.2, stiffness=2.3)] * 2  # there his feet slide where they are told
    _, _, got = mind.play([feet(left=(0, 2), right=(0, -2)), feet(left=(2, 0), right=(-2, 0))], polished)
    assert 2 < got["left_foot_ahead"][0] < 4.5 and got["right_foot_ahead"][0] < 0.5 and got["feet_apart"][0] < 0.5
    assert 2 < got["feet_apart"][1] < 4.5 and abs(got["left_foot_ahead"][1]) < 0.5
    apart, feet, tilt = np.zeros((4, 300)), np.ones((4, 300, 2), bool), np.zeros((4, 300))  # simulator steps of 4 ms
    apart[0, 100:150], apart[1:, 100:200] = 5, 5  # the first only passes through it, the others stay
    feet[2, 140:160], tilt[3, 100:200] = False, 40  # but one lifts a foot meanwhile, and one is falling
    assert dream._stood(apart, feet, tilt).round(1).tolist() == [0, 5, 0, 0]
    assert dream._longest(np.array([[1, 1, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], bool)).tolist() == [3, 0, 6]
    there_and_back = np.array([[0, 3, 0, 3, 1, 3, 0], [0, 2, -2, 2, -2, 0, 0], [0, 1, 0, 1, 0, 1, 0]], float).repeat(20, axis=1)
    assert [n.tolist() for n in dream._swings(there_and_back, 3)] == [[2, 1, 0], [2, 2, 0]]


def test_he_builds_on_what_he_found_however_many_moves_he_knows(world):
    from tonypi.lab.calibration import Calibration
    from tonypi.lab.dream import Elite, Mind

    mind = Mind(world, Calibration(), standing(), seed=1)
    mind.ideas *= 150
    mind.elites = {("crouch", cm): Elite(mind.ideas[0].copy(origin=str(cm)), cm, 0, 1.0, drive=0.1) for cm in range(1, 9)}
    of = lambda about: [i.origin for i, _ in mind._parents(3000, about)]  # noqa: E731
    crouch, other = of("crouch"), of("lean_back")
    assert 0.55 < sum(o != "standing" for o in crouch) / 3000 < 0.65 and {*crouch} == {"standing", *"345678"}  # his best six
    assert {*other} == {"standing"}
    mind.wish = mind.ideas[0].copy(origin="asked")
    assert of("crouch").count("asked") == 1000


def test_some_of_his_ideas_are_the_same_once_more(world):
    """That is how a crouch becomes a rhythm."""
    from tonypi.lab.calibration import Calibration
    from tonypi.lab.dream import Mind

    mind = Mind(world, Calibration(), standing(), seed=1)
    crouch = mind.idea_of({"name": "crouch", "keyframes": [{"ms": 600, "hold_ms": 120, "pose": {"left_knee": 60, "right_knee": -60}}]})
    kids = [k for k in (mind.vary(crouch, crouch) for _ in range(300)) if len(k.ms) == 3]
    assert kids
    for k in kids:
        assert np.allclose(k.angles[[0, 2]], crouch.angles) and (np.abs(k.angles[1]) <= 0.31 * np.abs(crouch.angles[0]) + 0.01).all()
        assert k.hold.tolist() == [120, 0, 120]
    twice = kids[0].copy(angles=kids[0].angles[:2], ms=kids[0].ms[:2], hold=kids[0].hold[:2])
    again = [k for k in (mind.vary(twice, twice) for _ in range(300)) if len(k.ms) == 4]
    assert again and all(np.allclose(k.angles[:2], k.angles[2:]) for k in again)
    long = mind._possible(crouch.copy(angles=np.ones((8, 16)), ms=np.full(8, 4000), hold=np.full(8, 2000)))
    assert len(long.ms) == 3 and compile_move(mind.move_of(long), Calibration(), standing())["duration_ms"] <= 20_000


def test_moves_that_take_about_as_long_are_simulated_together(world):
    from tonypi.lab.calibration import Calibration
    from tonypi.lab.dream import SETTLES_S, SHORT_S, TOGETHER_S, Idea, Mind

    mind = Mind(world, Calibration(), standing(), seed=1)
    ideas = [Idea(np.zeros((1, 16)), np.array([1000 * s - 1000 * SETTLES_S]), np.zeros(1), leg=leg)
             for s in (1.6, 10, 1.8, 20) for leg in ("", "left") for _ in range(30)]
    takes = lambda i: ideas[i].ms.sum() / 1000 + SETTLES_S  # noqa: E731

    def pieces(most_s: float) -> list[tuple[int, float]]:
        got = list(mind._side_by_side(ideas))
        assert sorted(i for some in got for i in some) == list(range(len(ideas)))
        assert all(len({ideas[i].leg for i in some}) == 1 for some in got)  # who balances is simulated apart
        out = [(len(some), round(max(map(takes, some)), 1)) for some in got]
        assert all(n * s <= most_s for n, s in out)
        return out

    big = pieces(TOGETHER_S)
    assert big[:2] == [(60, 1.8), (25, 10)] and len(big) == 2 * 5
    assert sum(n * s for n, s in big) < 1.1 * sum(map(takes, range(len(ideas))))  # hardly anybody waits
    mind.checkpoint = lambda: None  # somebody may call him away
    assert len(pieces(SHORT_S)) > 2 * len(big)


def test_a_move_he_could_not_do_is_a_start_for_dreams(world, tmp_path):
    from tonypi.lab.calibration import Calibration
    from tonypi.lab.dream import Mind

    mind = Mind(world, Calibration(), standing(), seed=1)
    hasty = {"name": "hasty", "keyframes": [{"ms": 100, "pose": {"left_shoulder_pitch": -400, "left_knee": 60}}]}
    move = mind.move_of(mind.idea_of(hasty))
    assert not compile_move(move, Calibration(), standing())["errors"]
    assert move["keyframes"][0]["pose"]["left_shoulder_pitch"] < -90 and move["keyframes"][0]["ms"] > 600


def test_an_idea_keeps_the_leg_that_carries_him(world):
    """What lifts a foot stands on a carpet only while the other ankle balances: he can find that out, and remembers it."""
    from tonypi.lab.calibration import Calibration
    from tonypi.lab.dream import Elite, Mind

    mind, again = (Mind(world, Calibration(), standing(), seed=1) for _ in range(2))
    crane = mind.idea_of(read_file(REPO_DATA_DIR / "moves" / "pose_crane.json")["move"])
    assert crane.leg == "left" == mind.move_of(crane)["balance"] and "balance" not in mind.move_of(crane.copy(leg=""))
    worlds = [w for w in sample(64, 3) if w.soft > 0.6][:8]
    _, rows, _ = mind.play([crane, crane.copy(leg="")] * 8, [w for w in worlds for _ in range(2)])
    fell = [r["max_tilt_deg"] > 40 for r in rows]
    assert sum(fell[::2]) <= 1 < 3 <= sum(fell[1::2])
    mind.elites["right_foot_up", 3] = Elite(crane, 3.2, -9.0, 0.95)
    again.recall(json.loads(json.dumps(mind.to_json())))
    assert again.elites["right_foot_up", 3].idea.leg == "left"
    assert {mind.vary(crane, crane.copy(leg="")).leg for _ in range(300)} >= {"", "left", "right"}


def test_he_does_not_dream_his_battery_away(monkeypatch):
    from types import SimpleNamespace

    from tonypi.core.feed import BodyState, flags
    from tonypi.lab import dream

    monkeypatch.setattr(dream, "cpu_celsius", lambda: 40.0)
    why = lambda s: dream.Dreamer.why_not(SimpleNamespace(feed=SimpleNamespace(latest=lambda max_age: s)))  # noqa: E731
    assert why(BodyState(battery_mv=12_100)) is None
    for s in (BodyState(battery_mv=11_050), BodyState(battery_mv=12_100, flags=flags(draining=True))):
        assert why(s) == "saving the battery"


def test_dreams_leave_a_warm_computer_time_to_cool(monkeypatch):
    from tonypi.lab import dream

    rests = []
    for celsius in (0, 50, 66.5, 74, 90):
        monkeypatch.setattr(dream, "cpu_celsius", lambda c=celsius: c)
        rests.append(dream.cooling(2.0))
    assert rests[:3] == [0, 0, 2.0] and rests[2] < rests[3] <= rests[4] < 20


@pytest.fixture
def lab(tony, world, tmp_path):
    lab = Lab(world, RobotLink(), root=tmp_path / "lab", live=False)
    stand = {i: lab.cal.to_pulse(i, deg) for i, deg in standing().items()}
    tony.puppet.pos.update(stand)
    until(lambda: lab.feed.latest().joints == tuple(stand[i] for i in range(1, 17)))  # whoever reads the feed knows it, too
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
    for guard in ("cables", "hot"):  # cut short, so he has nothing to compare it with
        bus.publish("moving", {"job": 910, "move": "nod", "frames": [[300, held]]})
        bus.publish("moved", {"job": 910, "move": "nod", "result": "failed", "max_tilt_deg": 2.0, "turn_deg": 0.0, "guard": guard})
    bus.publish("moving", {"job": 911, "move": "nod", "frames": [[300, held]]})
    bus.publish("moved", {"job": 911, "move": "nod", "result": "done", "max_tilt_deg": 2.0, "turn_deg": 0.0})
    assert heard.get(10).data["job"] == 911
    twin.close()


def test_lying_down_is_no_fall_and_the_twin_begins_before_the_first_frame(lab, tony):
    from tonypi.lab.twin import Twin

    twin, began = Twin(lab), time.monotonic()
    held = tony.c.joints()["pos"]
    down = held | {"2": held["2"] + 140, "10": held["10"] - 140}  # both ankles: he topples
    tony.puppet.pos.update({2: down["2"], 10: down["10"]})  # by the time the twin looks, his servos have gone ahead
    until(lambda: tony.body.senses.positions()[10] == down["10"])
    twin.ahead({"job": 901, "move": "lie_down", "to_floor": True, "frames": [[2000, down], [1500, down]]}, began)
    ankles = twin.jobs[901]["parts"][0][2][:, 0, [1, 9]]
    assert abs(ankles - [standing()[2], standing()[10]]).max() < 3
    with bus.subscribe("foreseen", "compared") as heard:
        bus.publish("moved", {"job": 901, "move": "lie_down", "result": "done", "max_tilt_deg": 90.0, "turn_deg": 0.0,
                              "recoveries": 0, "lying": True})
        ev = heard.get(10)
    assert ev.topic == "compared" and ev.data["expected"]["p_fall"] < 0.1 and not ev.data["real"]["fell"]
    assert ev.data["expected"]["tilt_deg"] > 45
    twin.close()


def test_the_twin_balances_as_he_does(lab, tony):
    """On one leg nearly every world falls without it. The moments of the move stay comparable."""
    from tonypi.lab.twin import Twin

    lab.belief.rows[:, list(FIELDS).index("soft")] = 1.2  # mm: a deep carpet
    crane = read_file(REPO_DATA_DIR / "moves" / "pose_crane.json")["move"]
    frames = compile_move(crane, lab.cal, standing())["raw_frames"]
    moving = {"move": "pose_crane", "frames": [[f["ms"], {str(i): v for i, v in f["pos"].items()}] for f in frames]}
    twin = Twin(lab)
    twin.ahead({"job": 902, "balance": "left"} | moving, time.monotonic())
    twin.ahead({"job": 903} | moving, time.monotonic())
    fell = {job: float((twin.jobs[job]["tilt"] > 40).mean()) for job in (902, 903)}
    lasts = {job: twin.jobs[job]["parts"][0][1].shape[1] * twin.every * twin.p.dt for job in (902, 903)}
    assert fell[902] < 0.15 and fell[903] > 0.5 and lasts[902] == pytest.approx(lasts[903], abs=0.2)
    twin.close()


def fed(world, root, rows):
    """A lab without a body. What the body feed says is rows[0], which the test fills."""
    from tonypi.lab.calibration import Calibration
    from tonypi.lab.worlds import Belief

    robot = SimpleNamespace(available=True, tonyd_calibration=lambda: {"trim": {}})
    lab = Lab(world, robot, Calibration(), root=root, live=False)
    lab.belief, lab.feed = Belief(seed=3), SimpleNamespace(window=lambda s: rows[0], latest=lambda max_age: None)
    return lab


@pytest.mark.parametrize("then, fell", [("he stands", False), ("he tips over", True), ("somebody takes him", False),
                                        ("he does something else", False), ("he had given up", True)])
def test_a_fall_in_the_second_after_a_move_counts(world, tmp_path, then, fell):
    """With weak servos he tips over slowly, with the last pose already reached."""
    from tonypi.core.feed import BODY_DTYPE, flags
    from tonypi.lab.physics import SIDS
    from tonypi.lab.twin import Twin

    lab = fed(world, tmp_path, rows := [np.zeros(200, BODY_DTYPE)])  # two seconds
    twin, heard, ended = Twin(lab), bus.subscribe("compared"), 1.0
    now, pose = rows[0], {s: round(lab.cal.to_pulse(s, a)) for s, a in standing().items()}
    now["mono"], now["up"], now["joints"] = np.arange(200) / 100, (-1, 0, 0), [pose[s] for s in SIDS]
    now["goals"] = now["joints"]
    if then not in ("he stands", "he had given up"):
        now["tilt"][now["mono"] > 1.5] = 70
    if then == "somebody takes him":
        now["flags"][now["mono"] > 1.2] = flags(held=True)
    gave_up = {"result": "failed", "guard": "tilt", "max_tilt_deg": 41.0} if then == "he had given up" else {}
    twin.ahead({"job": 1, "move": "wave", "frames": [[1000, pose]]}, 0.0)
    twin.after({"job": 1, "move": "wave", "result": "done", "max_tilt_deg": 2.0, "turn_deg": 0.0} | gave_up, ended)
    twin.learn(1.4 if then == "he does something else" else np.inf)
    said = heard.get(5).data
    assert said["real"]["fell"] == fell and said["expected"]["p_fall"] < 0.1
    assert (said["surprise"] > 3) == fell and twin.over is None
    twin.close()


def on_the_feed(felt, cal, late):
    """What the body feed says of a simulated move that begins at 0: how he stood, and then every step of it."""
    from tonypi.core.feed import BODY_DTYPE
    from tonypi.lab.physics import SIDS

    counts = lambda rad: np.array([[round(cal.to_pulse(s, a)) for s, a in zip(SIDS, q)] for q in np.degrees(rad)])  # noqa: E731
    now, told, steps = np.zeros(felt.state.shape[1], BODY_DTYPE), felt.programs[0], np.arange(felt.state.shape[1])
    now["mono"], now["up"], now["tilt"] = steps * felt.p.dt + late, felt.up[0], felt.tilt[0]
    now["joints"] = counts(felt.joints[0])
    now["goals"] = counts(told.goals)[np.minimum(np.searchsorted(told.ends, steps, side="right"), len(told.ends) - 1)]
    stand = standing()
    now["mono"][0], now["goals"][0] = 0, [round(cal.to_pulse(s, stand[s])) for s in SIDS]
    return now


@pytest.mark.parametrize("ahead", [-9.0, 13.0])
def test_he_learns_from_a_few_steps_where_his_weight_sits(world, ahead, tmp_path):
    """Every world walks in its own rhythm, but how far the joints give way under him says it."""
    from tonypi.lab.physics import SIDS
    from tonypi.lab.sim import controller
    from tonypi.lab.twin import Twin
    from tonypi.lab.worlds import variant
    from tonypi.motion import gait

    lab = fed(world, tmp_path, rows := [])
    p, cal, stand, rng = world.physics, lab.cal, standing(), np.random.default_rng(1)
    twin, before, heard = Twin(lab), lab.belief.summary()["ahead"], bus.subscribe("learned")
    for job, walk in enumerate(["turn_left", "turn_right", "walk_forward"] * 2):
        hidden = variant([ahead if name == "ahead" else typical for name, (typical, _) in FIELDS.items()], rng)
        model = p.variant(hidden)
        start = p.settle(np.radians([stand[s] for s in SIDS]), [hidden], [model], seconds=0.5)
        felt = p.steer(start, [controller(gait.MOVES[walk](1), cal)], [hidden], [model], gait.FRAME_S, settle_s=0.0)
        rows[:] = [on_the_feed(felt, cal, 0.02)]
        twin.ahead({"job": job, "move": walk, "gait": walk, "count": 1}, 0.0)
        twin.after({"job": job, "move": walk, "result": "done", "max_tilt_deg": float(felt.tilt.max()),
                    "turn_deg": float(felt.yaw()[0, -1])}, rows[0]["mono"][-1])
        twin.learn()
    twin.close()
    said = [heard.get(1.0).data] if abs(ahead) > 10 else []
    assert [n["what"] for n in said] == ["ahead"] * len(said) and all("further in front than I thought" in n["text"] for n in said)
    now = lab.belief.summary()["ahead"]
    assert abs(now["believes"] - ahead) < abs(before["believes"] - ahead) / 2 and now["give_or_take"] < 3.5 < before["give_or_take"]


@pytest.mark.parametrize("late", [0.01, 0.04])
def test_he_learns_how_stiffly_his_servos_hold(world, late, tmp_path):
    """The same moves in a hidden world; all he gets to know is what the body feed says, and that is always late: by the
    way over the servo bus and back, and by what a servo itself may take to start."""
    from tonypi.lab.moves import compile_move
    from tonypi.lab.physics import SIDS, Program
    from tonypi.lab.twin import Twin
    from tonypi.lab.worlds import variant

    lab = fed(world, tmp_path, rows := [])
    p, cal, belief, stand = world.physics, lab.cal, lab.belief, standing()
    hidden = variant([1.8 if name == "stiffness" else typical for name, (typical, _) in FIELDS.items()])
    model, q = p.variant(hidden), np.radians([stand[s] for s in SIDS])
    start = p.settle(q, [hidden], [model], seconds=0.5)
    twin = Twin(lab)
    before = belief.summary()["stiffness"]
    for job, name in enumerate(["bow", "crouch"] * 6):
        c = compile_move(read_file(REPO_DATA_DIR / "moves" / f"{name}.json")["move"], cal, stand)
        felt = p.run(start, [Program.of(c["frames_deg"], p.dt)], [hidden], [model], settle_s=0.0)
        rows[:] = [on_the_feed(felt, cal, late)]
        twin.ahead({"job": job, "move": name, "frames": [[f["ms"], f["pos"]] for f in c["raw_frames"]]}, 0.0)
        done = {"job": job, "move": name, "result": "done", "max_tilt_deg": float(felt.tilt.max()), "turn_deg": 0.0}
        twin.after(done, rows[0]["mono"][-1])
        twin.learn()
    twin.close()
    now = belief.summary()["stiffness"]
    assert before["believes"] > 2.2 and abs(now["believes"] - 1.8) < 0.3 and now["give_or_take"] < before["give_or_take"]


def test_his_body_practises_what_he_has_dreamed(lab, tony, monkeypatch):
    """From the request to the counted trials, with the twin beside it. He has a stance of his own, and the simulator takes
    longer than his motors stay on after a move, as on his own computer. A move somebody asks for ends it."""
    from tonypi.lab.server import open_door
    from tonypi.lab.twin import Twin

    monkeypatch.setattr(server, "IDLE_RELAX_S", 0.1)
    tony.body.book.stance.take(LAID)
    monkeypatch.setattr(tony.d.touch, "feed", lambda *a: [])  # the fixture has just put his joints where they are ...
    tony.d.touch.held = False  # ... and that felt like hands
    for cm, deg in ((12, -40), (16, -60)):
        lab.library.save({"name": f"left_hand_up_{cm}cm", "description": f"Raise the left hand {cm} cm", "author": "dream",
                          "tags": ["dreamed", "left_hand_up"], "keyframes": [{"ms": 900, "pose": {"left_shoulder_pitch": deg}},
                                                                             {"ms": 900, "pose": {"left_shoulder_pitch": 0}}]})
    door, twin, body, told = open_door(lab), Twin(lab), BodyClient(), bus.subscribe("practising", "practised", "compared")
    until(lambda: _answers(body.lab))
    assert body.call_tool("practise", {"minutes": 1}) == {
        "ok": True, "will_try": ["left_hand_up_12cm", "left_hand_up_16cm"], "for_minutes_at_most": 1}
    with pytest.raises(BodyError, match="practising already"):
        body.lab.practise()
    heard = []
    while not heard or heard[-1].data.get("state") != "over":
        assert (ev := told.get(20)), heard
        heard.append(ev)
    assert [ev.data["worked"] for ev in heard if ev.topic == "practised"] == [True, True], heard[-1].data
    assert [ev.topic for ev in heard if ev.data.get("move") != "stand"] == [  # the twin has learned before the next one begins
        "practising", "compared", "practised", "compared", "practised", "practising"]
    assert [m["trials"]["ok"] for m in body.lab.moves()] == [1, 1] and body.lab.practise()["moves"] == []
    for name in ("left_hand_up_12cm", "left_hand_up_16cm"):  # once more, as if they were new
        lab.library.save(lab.library.get(name)["move"] | {"description": "again"})
    body.lab.practise(1)
    until(lambda: (tony.c.state()["job"] or {}).get("label") == "lab:left_hand_up_12cm")
    assert body.act("left_hand_up_16cm", wait=True)["state"] == "done"  # it waits for the move that is running
    assert not lab.practice.is_alive()
    twin.close()
    door.should_exit = True


def _answers(client: LabClient) -> bool:
    try:
        return bool(client.moves())
    except BodyError:
        return False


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
    client.save({"name": "nod_arms", "keyframes": [{"ms": 700, "pose": {"left_shoulder_pitch": -10}}], "return_to_start": True})
    assert [m["name"] for m in client.moves()] == ["nod_arms"] and client.dreams()["moves"] == []
    new = {"name": "crouch_3cm", "says": "crouch 3 cm", "holds_up": "60 of 64"}
    for topic, data in (("dreaming", {"tried": 100}), ("dreamed", new | {"effect": "crouch"}), ("dreaming", {"tried": 160})):
        bus.publish(topic, data)
    assert client.dreams(since=time.time() - 60)["lately"] == {"tried": 60, "new": [new]}
    assert client.dreams(since=time.time())["lately"] == {"tried": 0, "new": []}
    body = BodyClient()
    assert next(m for m in body.moves() if m["name"] == "nod_arms")["source"] == "self-made"
    ended = bus.subscribe("moved")
    assert body.act("nod_arms", wait=True)["state"] == "done" and ended.get(2).data["move"] == "nod_arms"
    assert "crouch" in body.tools()["daydream"].schema["properties"]["about"]["enum"]
    assert "dreamer is not running" in body.call_tool("daydream", {"about": "crouch"})["why"]
    door.should_exit = True
    until(lambda: not _answers(client))
    assert BodyClient().act("bow")["skill"] == "bow" and "daydream" not in BodyClient().tools()
