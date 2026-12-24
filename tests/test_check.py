"""Moves are checked in many worlds, and Tony learns which worlds are likely."""

import json
from dataclasses import replace

import numpy as np
import pytest
from test_lab import needs_model

from tonypi.lab.calibration import Calibration
from tonypi.lab.check import ITS_WAY, _its_way, check, from_recording, get_ups, on_his_body, parts, simulator
from tonypi.lab.moves import ends, file_digest, read_file, standing
from tonypi.lab.physics import SIDS
from tonypi.lab.worlds import FIELDS, Belief, sample
from tonypi.motion.library import REPO_DATA_DIR
from tonypi.tonyd.movebook import MoveBook
from tonypi.tonyd.studio import Studio


@pytest.fixture(scope="module")
def world():
    from tonypi.lab.sim import World

    return World()


def write(path, pose, **more):
    path.write_text(json.dumps({"name": path.stem, "keyframes": [{"ms": 800, "pose": pose, "hold_ms": 200}],
                                "return_to_start": True, "return_ms": 800, **more}))
    return path


@needs_model
def test_a_good_move_is_marked_with_what_it_is_and_a_bad_one_is_not(world, tmp_path):
    write(tmp_path / "stand.json", {"left_shoulder_roll": 12, "right_shoulder_roll": -12}, return_to_start=False)
    good = write(tmp_path / "arm.json", {"left_shoulder_pitch": -60})
    bad = write(tmp_path / "tip.json", {"left_ankle_pitch": 40, "right_ankle_pitch": -40})
    twice = tmp_path / "twice.json"
    twice.write_text(json.dumps({"sequence": ["arm", "*arm"], "description": "the arm, twice and more"}))
    got = check(world, [good, bad, twice], n=8, write=True)
    assert got["arm"]["ok"] and got["twice"]["ok"] and not got["tip"]["ok"] and got["tip"]["why_not"]
    proof = json.loads(good.read_text())["verified"]
    assert proof["digest"] == file_digest(good) and proof["simulator"] == simulator(world.physics)
    assert "verified" not in json.loads(bad.read_text())
    assert len(parts(twice)) == 4
    before = file_digest(twice)
    write(good, {"left_shoulder_pitch": -65})  # a sequence is what its parts are
    assert file_digest(twice) != before


@needs_model
def test_all_his_moves_were_checked_in_the_simulator_of_today(world):
    """Fails after a correction of the simulator until `tonypi-lab check --write data/moves/*.json` has been run again."""
    checked_in = {read_file(p)["verified"].get("simulator") for p in (REPO_DATA_DIR / "moves").glob("*.json")}
    assert checked_in in ({None}, {simulator(world.physics)})  # None: before December 24 the proofs did not say


@needs_model
def test_a_corrected_simulator_has_another_name(world, monkeypatch):
    name = simulator(world.physics)
    for what, value in (("physics.SPRINGY", 0.5), ("physics.LIMP_FRICTION", 0.4), ("worlds.SLOPE_DEG", 1.0)):
        with monkeypatch.context() as m:
            m.setattr(f"tonypi.lab.{what}", value)
            assert simulator(world.physics) != name, what
    assert simulator(world.physics) == name


@needs_model
def test_a_move_is_not_to_blame_for_how_he_stood_before_it(world, tmp_path):
    """His soles stick to the carpet a degree or two off, and as he takes up the stand his hips press them against each
    other, at their limit for up to a second. An arm that moves meanwhile has nothing to do with that."""
    write(tmp_path / "stand.json", {}, return_to_start=False)
    arm = write(tmp_path / "arm.json", {"left_shoulder_pitch": -60})
    apart = write(tmp_path / "apart.json", {"left_hip_roll": -12, "right_hip_roll": 12})  # this one works against the floor
    got = check(world, [arm, apart], n=64)
    assert "servo torque headroom" not in got["arm"]["why_not"] and got["arm"]["passed"] >= 60
    assert got["apart"]["why_not"]["servo torque headroom"] > 20


@needs_model
def test_the_way_up_from_his_knees_is_checked_from_where_he_gets_down(world, tmp_path):
    for name in ("kneel", "get_up_kneeling"):
        move = json.loads((REPO_DATA_DIR / "moves" / f"{name}.json").read_text())
        (tmp_path / f"{name}.json").write_text(json.dumps({k: v for k, v in move.items() if k != "verified"}))
    down, up = tmp_path / "kneel.json", tmp_path / "get_up_kneeling.json"
    got = check(world, [down, up], n=8, write=True)
    assert got["kneel"]["ok"] and got["get_up_kneeling"]["ok"] and got["get_up_kneeling"]["worlds"] >= 7
    before = file_digest(up)
    assert ends(json.loads(down.read_text())) == "kneeling" and ends(json.loads(up.read_text())) == "standing"
    move = json.loads(down.read_text())
    move["keyframes"][-1]["pose"]["left_knee"] -= 20
    down.write_text(json.dumps(move))
    assert file_digest(up) != before  # who kneels in another way has to try getting up again
    move["keyframes"].pop()  # he stays bent over his hands
    down.write_text(json.dumps(move))
    assert "ends upright" in check(world, [down], n=4)["kneel"]["why_not"]


@needs_model
def test_a_recording_in_servo_counts_can_become_an_everyday_move(world, tmp_path):
    """What a learning brain tuned on the body: as a file in degrees, checked, and tonyd plays the very same counts."""
    studio, cal = Studio(tmp_path), Calibration()
    studio.set_calibration(trim={"8": 6})
    stand = {s: cal.to_pulse(s, deg) for s, deg in standing().items()}
    arm = [cal.to_pulse(8, deg) - 6 for deg in (-60, -30)]
    studio.save_motion("reach", [{"ms": 900, "pos": {"8": arm[0]}}, {"ms": 400, "pos": {"8": arm[1]}}], "an arm forward")
    book = MoveBook(studio, lambda: {"raw": stand, "held": stand}, shipped=tmp_path / "nothing")
    path = from_recording("reach", studio)
    with pytest.raises(ValueError, match="never was"):
        book.resolve("reach")
    assert check(world, [path], n=8, write=True)["reach"]["ok"]
    frames = book.resolve("reach")[0].make().frames
    assert [(f.ms, f.pos[8]) for f in frames[:2]] == [(900, arm[0]), (400, arm[1])]
    assert frames[-1].pos == stand | {8: stand[8] - 6}  # and back into the stand
    with pytest.raises(FileExistsError):
        from_recording("reach", studio)


@needs_model
def test_lying_down_is_not_falling_down(world, tmp_path):
    floor = {"limits": {"objective": "lie_down", "allow_ground_contact": True}, "return_to_start": False}
    drop = write(tmp_path / "drop.json", {"left_ankle_pitch": 25, "right_ankle_pitch": 25}, **floor)  # tips over, stiff
    stay = write(tmp_path / "stay.json", {"left_shoulder_pitch": -60}, **floor)
    got = check(world, [REPO_DATA_DIR / "moves" / "lie_down.json", drop, stay], n=8)
    assert got["lie_down"]["passed"] == 8 and not got["drop"]["ok"] and not got["stay"]["ok"]
    assert "goes down gently" in got["drop"]["why_not"] and "ends lying" in got["stay"]["why_not"]


@needs_model
def test_on_a_carpet_he_gets_up_with_ankles_that_are_off(world, monkeypatch):
    """By 3 degrees, or his weight 7 mm too far back: once that alone tipped him over again as soon as he was up."""
    soft = [replace(w, ahead=0.0, offsets=tuple(o + 3 * (s in (2, 10)) for s, o in zip(SIDS, w.offsets)))
            for w in sample(200, 3) if w.soft > 0.8][:24]
    monkeypatch.setattr("tonypi.lab.check.sample", lambda n, seed: soft)
    paths = [REPO_DATA_DIR / "moves" / f"{name}.json" for name in ("get_up_back", "get_up_front")]
    tries = get_ups(world, paths, Calibration(), n=24)["get_up_back"]["up_after_tries"]
    assert len(soft) == 24 and tries[0] >= 21 and tries[-1] >= 23, tries


def test_a_turn_the_wrong_way_does_not_count():
    went = lambda forward, left, yaw: {"forward_m": forward, "left_m": left, "yaw_deg": yaw}  # noqa: E731
    turns = [went(0.02, 0.01, 38.0)] * 5 + [went(0.01, 0.0, 6.0), went(0.0, 0.03, -20.0), went(*[float("nan")] * 3)]
    assert list(_its_way(turns) >= ITS_WAY) == [True] * 5 + [False] * 3
    back = [went(-0.09, 0.0, 2.0), went(-0.05, 0.01, -9.0), went(-0.01, 0.0, 3.0)]
    assert list(_its_way(back) >= ITS_WAY) == [True, True, False]
    assert list(_its_way([went(0.01, 0.0, 1.0), went(-0.01, 0.0, -2.0)])) == [1, 1]  # he steps on the spot


def test_belief_moves_towards_the_world_he_is_in(tmp_path):
    belief, true = Belief(tmp_path / "worlds.json"), 0.55  # a slippery floor
    guess = belief.summary()["friction"]
    for _ in range(12):
        idx, worlds = belief.suspects(48)
        belief.learn(idx, np.array([(w.friction - true) / 0.1 for w in worlds]))
    assert [(n["what"], n["text"]) for n in belief.news()] == [("friction", "The floor here is more slippery than I thought.")]
    assert not belief.news() and not Belief(tmp_path / "worlds.json").news()  # he has said so
    now = Belief(tmp_path / "worlds.json").summary()  # and he remembers it
    assert now["moves_seen"] == 12 and abs(now["friction"]["believes"] - true) < 0.1
    assert now["friction"]["give_or_take"] < guess["give_or_take"] and set(FIELDS) < set(now)
    old = json.loads((tmp_path / "worlds.json").read_text())  # a file that does not know yet that a floor can be soft
    at = old["fields"].index("soft")
    old["fields"], old["rows"] = [f for f in old["fields"] if f != "soft"], [row[:at] + row[at + 1:] for row in old["rows"]]
    (tmp_path / "old.json").write_text(json.dumps(old))
    then = Belief(tmp_path / "old.json").summary()
    assert then["friction"] == now["friction"] and then["soft"]["believes"] == pytest.approx(FIELDS["soft"][0], abs=0.03)
    ahead = lambda **kw: Belief(tmp_path / "worlds.json", **kw).summary()["ahead"]["believes"]  # noqa: E731
    assert ahead(centre=4.0) == pytest.approx(ahead() - 4, abs=0.2)  # the model has been put right: he is as he was
    unsaid = {k: v for k, v in json.loads((tmp_path / "worlds.json").read_text()).items() if k != "centre"}
    unsaid["rows"] = [row[:-1] + [20.0] for row in unsaid["rows"]]
    (tmp_path / "worlds.json").write_text(json.dumps(unsaid))
    assert abs(ahead()) < 3  # 20 mm in front of what? Nobody knows any more
    likely = [w.friction for w in belief.worlds(40, seed=1)]
    assert np.mean(likely) < 0.8 and max(likely) > 0.75  # some worlds still come from the first guess
    assert belief.worlds(40, seed=1) == belief.worlds(40, seed=1) and sample(4, 2) == sample(4, 2)


@needs_model
def test_what_he_has_learned_says_which_moves_to_be_careful_with(world, tmp_path):
    """Somebody has tied something to his chest: he can still wave mostly, but with both arms up he falls every other time."""
    belief = Belief(tmp_path / "worlds.json", centre=world.physics.centre_mm)
    belief.rows[:, list(FIELDS).index("ahead")] = 15
    belief.save()
    wave, stretch = (REPO_DATA_DIR / "moves" / f"{name}.json" for name in ("wave", "stretch"))
    before = stretch.read_bytes()
    got = on_his_body(world, tmp_path, [wave, stretch], n=16)
    assert list(got) == ["stretch", "wave"] and got["stretch"]["passed"] < 12 < got["wave"]["passed"]
    assert check(world, [stretch], n=16)["stretch"]["passed"] > got["stretch"]["passed"] and stretch.read_bytes() == before
