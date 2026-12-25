"""Dances that he makes up from his dreams (lab/dance.py), and the tunes to them (motion/tunes.py)."""

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from tonypi.core import bus
from tonypi.lab import dance, dream
from tonypi.lab.dream import EFFECTS, Dreamer, Idea, _few, what_for
from tonypi.lab.joints import JOINTS, mirror
from tonypi.lab.practice import plan
from tonypi.lab.sim import World, model_path
from tonypi.motion.tunes import RATE, Tunes, tune, tune_to

if not Path(model_path()).exists():
    pytest.skip("no MuJoCo model of Tony here (tools/fetch_model.py)", allow_module_level=True)


@pytest.fixture(scope="module")
def world():
    return World(threads=3)


@pytest.fixture
def dreamer(world, tmp_path, monkeypatch):
    for name, n in {"TRIES": 24, "FURTHER": 5, "ENDS": 4, "WORLDS": 6}.items():
        monkeypatch.setattr(dance, name, n)  # half as many ideas, twice as fast
    d = Dreamer(tmp_path / "lab", world=world, seed=1)
    d.close()
    return d


def test_he_makes_up_a_dance_and_a_tune_to_it(dreamer, world, tmp_path, monkeypatch):
    mind = dreamer.mind
    while not (made := dance.compose(mind, EFFECTS)):
        assert mind.tried < 3000, "he has no idea"
    idea, lively = made
    beat = idea.ms.min()
    assert beat in dance.BEATS_MS and set(idea.ms) <= {beat, 2 * beat}  # every pose on a beat
    assert not idea.hold[:-1].any() and idea.hold[-1] % beat == 0 and 9 < idea.seconds < 18
    assert not idea.angles[np.cumsum(idea.ms) % (8 * beat) == 0].any()  # each figure ends in the stand
    assert lively > 20
    _, (row,), _ = mind.play([idea])
    assert row["max_tilt_deg"] < 20 and row["feet_on_ground_at_end"] == 2 and row["displacement_m"] < 0.03

    monkeypatch.setattr(dance, "compose", lambda mind, effects: made)
    monkeypatch.setattr(dream, "HOLDS_UP", 0.5)  # with so few ideas the first dance need not be a safe one
    (key,) = mind.round("dance")
    name, seconds = f"dance_{key[1]}", int(idea.seconds)
    mind.elites = {key: mind.elites[key]}
    assert dreamer.harvest(ripe=0) == [name]
    move = dreamer.library.get(name)["move"]
    assert what_for(move) == key and move["description"] == f"Dance for {seconds} seconds to a tune of its own"
    again = Dreamer(tmp_path / "lab", world=world, seed=2)  # after a restart it still is in time
    again.close()
    assert np.array_equal(again.mind.elites[key].idea.ms, idea.ms) and np.array_equal(again.mind.elites[key].idea.hold, idea.hold)

    tunes = Tunes(dreamer.library.moves_dir)
    assert tunes.get(name) is None and tunes.get("dance_disco") is None  # none is written while he dances
    tunes.write()
    assert tunes.get("dance_disco") is tune("dance_disco") and tunes.get("wave") is None
    pcm, there = tunes.get(name), np.cumsum(idea.ms) / 1000
    assert pcm.dtype == np.int16 and 8_000 < np.abs(pcm).max() < 20_000
    assert idea.seconds < len(pcm) / RATE < idea.seconds + 3
    loud = lambda t: np.sqrt(np.mean(pcm[round(t * RATE):][:RATE // 20].astype(float) ** 2))  # noqa: E731
    assert np.mean([loud(t) > 1.5 * loud(t - 0.05) for t in there]) > 0.8  # something is struck when he gets there
    dreamer.library.save(move | {"keyframes": move["keyframes"][8:]})
    assert tunes.get(name) is None  # he has another dance of that name now, and this was the tune to the old one
    tunes.write()
    assert len(tunes.get(name)) < len(pcm)


@pytest.fixture
def quick(dreamer, monkeypatch):
    """A dreamer without a simulator: every idea holds up, and the next dance is as lively as it is told."""
    monkeypatch.setattr(dreamer.mind, "shares", lambda ideas, n: ([1.0] * len(ideas), [1.0] * len(ideas)))
    idea = dreamer.mind.elites["dance", 1].idea
    dreamer.lively = 30.0
    monkeypatch.setattr(dance, "compose", lambda mind, effects: dreamer.lively and (idea, dreamer.lively))
    return dreamer


def danced(dreamer, number: int) -> None:
    """His body has done it."""
    dreamer.library.note_trial(dreamer.library.get(f"dance_{number}")["move"], {"ok": True, "broken_off": False})


def test_he_keeps_a_few_dances_ready_and_never_loses_one_that_he_has_danced(quick):
    mind, given = quick.mind, sum(kind == "dance" for kind, _ in quick.mind.elites)
    make = lambda lively: setattr(quick, "lively", lively) or [n for _, n in mind.round("dance")]  # noqa: E731
    more = [make(30.0) for _ in range(given, dance.DANCES)]
    assert more == [[n] for n in range(given + 1, dance.DANCES + 1)]
    assert quick.harvest(most=9, ripe=0) == [f"dance_{n}" for (n,) in reversed(more)]
    danced(quick, given + 1)
    assert make(30.5) == [] and make(40.0) == [given + 2]  # in the place of the dullest that he has not danced
    for number in range(1, dance.DANCES + 1):
        danced(quick, number)
    assert make(99.0) == []


def test_a_few_dances_are_passed_on_from_the_calmest_to_the_liveliest():
    quality = lambda q: SimpleNamespace(quality=q)  # noqa: E731
    seventeen = [(("dance", n), quality(n * 7 % 17), 0.98 if n * 7 % 17 % 3 == 1 else 0.91, 12.0) for n in range(1, 18)]
    few = _few(seventeen)
    assert [key for key, *_ in few] == [("dance", n) for n in range(1, 7)]
    assert [e.quality for _, e, _, _ in few] == [1, 4, 7, 10, 13, 16]  # of each three the safest
    assert [key for key, *_ in _few(seventeen[:2])] == [("dance", 1), ("dance", 2)] and _few([]) == []


def test_whoever_asks_for_a_dance_gets_another_one(quick, monkeypatch):
    """However many he has, as soon as he has it, and with a word about it. What comes of any other wish he says as well.
    What he doubts since he knows himself better has to wait."""
    d, tries = quick, []
    monkeypatch.setattr(dance, "DANCES", 1)
    compose = dance.compose

    def not_at_once(mind, effects):
        tries.append(d.until - time.monotonic())
        return compose(mind, effects) if len(tries) == 3 else None

    monkeypatch.setattr(dance, "compose", not_at_once)
    monkeypatch.setattr(d, "why_not", lambda: "he is busy")  # which does not matter to who waits for it
    monkeypatch.setattr(d, "_sleep", lambda seconds: setattr(d, "running", not seconds))  # once he is through
    another = max(n for kind, n in d.mind.elites if kind == "dance") + 1
    for e in d.mind.elites.values():
        e.doubted = True
    doubts = len(d.mind.elites)
    heard = bus.subscribe("dreamed", "dreaming")
    d._asked.put({"about": "dance", "seconds": 20})
    d.running = True
    d.run()
    told = [e.data for e in iter(lambda: heard.get(0.2), None)]
    assert len(tries) == 3 and min(tries) > 200  # a minute may be too short for it
    assert [e["name"] for e in told if "name" in e] == [f"dance_{another}"] and d.library.has(f"dance_{another}")
    assert [e["found"] for e in told if e.get("state") == "over"] == [[f"dance_{another}"]]

    monkeypatch.setattr(d.mind, "round", lambda about, another: setattr(d, "until", 0) or [])
    d._asked.put({"about": "crouch"})
    d.running = True
    d.run()
    (over,) = [e.data for e in iter(lambda: heard.get(0.2), None) if e.data.get("state") == "over"]
    assert over["about"] == "crouch" and over["found"] == []
    assert sum(e.doubted for e in d.mind.elites.values()) == doubts


def test_dances_come_late_in_his_practice(dreamer):
    """After everything else that he does with both feet on the floor and without his ankles' help, and each for itself."""
    lib = dreamer.library
    order = [(kind, lib.get(name)["move"]) for name, kind in plan(lib)]
    first = [kind for kind, _ in order].index("dance")
    calm = {kind for kind, move in order if not (EFFECTS[kind].lifts or EFFECTS[kind].composed or move.get("balance"))}
    assert len(calm) > 8 and calm <= {kind for kind, _ in order[:first]}
    last = max(n for kind, n in dreamer.mind.elites if kind == "dance")
    danced(dreamer, last)  # which says nothing about the others
    assert {f"dance_{last - 1}"} <= {name for name, kind in plan(lib) if kind == "dance"} <= {f"dance_{n}" for n in range(1, last)}


def test_the_other_side_of_what_has_no_sides_is_the_stand():
    up = np.array([-90.0 if JOINTS[s].part == "shoulder_pitch" else 0.0 for s in sorted(JOINTS)])
    left = np.where(dance.IS_LEFT, up, 0)
    assert not dance.other_side(up).any()  # or he would only keep his arms up
    assert dict(zip(sorted(JOINTS), dance.other_side(left))) == pytest.approx(mirror(dict(zip(sorted(JOINTS), left))))


def test_what_is_too_far_for_a_beat_becomes_smaller(dreamer):
    mind, beat = dreamer.mind, np.array([480])
    far = mind.speed * 0.48
    assert np.allclose(dance._in_time(mind, np.zeros((1, 16)), beat), 0)
    one = np.zeros(16)
    one[list(sorted(JOINTS)).index(8)] = -1  # the left arm forward
    assert np.allclose(dance._in_time(mind, 0.9 * far * one[None], beat), 0.9 * far * one)
    assert np.allclose(dance._in_time(mind, 1.4 * far * one[None], beat), dance.ALMOST * far * one)
    assert dance._in_time(mind, 2 * far * one[None], beat) is None


def test_the_higher_his_hand_the_higher_the_note(monkeypatch):
    """The left one plays the music box: which pitch is there when he lifts it that is not there when he does not?"""
    monkeypatch.setattr("tonypi.motion.tunes.zlib.crc32", lambda data: 12)  # the same chords and key for all of them

    def tune_with(pitch: float) -> np.ndarray:
        beats = [(480, 0, 0), (480, 0, pitch)] * 4 + [(960, 0, 0), (960, 480, 0), (600, 0, 0)]
        return tune_to({"keyframes": [{"ms": ms, "hold_ms": hold, "pose": {"left_shoulder_pitch": deg}}
                                      for ms, hold, deg in beats]}).astype(float)

    def rings(pitch: float) -> float:
        sound = (tune_with(pitch) - tune_with(0))[round(2 * 0.48 * RATE):][:RATE // 5]
        return np.argmax(np.abs(np.fft.rfft(sound))) * RATE / len(sound)

    assert rings(-60) < rings(-100) < rings(-170)


def test_an_idea_knows_how_long_it_takes():
    assert Idea(np.zeros((2, 16)), np.array([480, 960]), np.array([0, 480])).seconds == 1.92
