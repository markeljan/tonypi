"""Practising (lab/practice.py): his body does what he has only dreamed so far. Here with a stand-in for the lab; through
the whole daemon in test_dream.py."""

import threading
import time
from types import SimpleNamespace

import pytest

from tonypi.brain import live_dir, store
from tonypi.core import bus
from tonypi.core.files import keep
from tonypi.lab import practice
from tonypi.lab.gate import Moved
from tonypi.lab.library import Library
from tonypi.lab.moves import MoveError
from tonypi.lab.practice import Practice, plan

STANDS = {"busy": False, "job": None, "held": False, "stop_latched": False, "lying": False, "tilt_deg": 2.0,
          "battery_mv": 11_800, "hottest": [6, "left elbow", 40], "tether": {"away_cm": 12}}


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(practice, "LEARNS_S", 0.0)  # there is no twin here


class Lab:
    """What a round needs of the lab. ends: how the next tries of a move go: "ok", "tips", "cancelled", "refused" or
    "moved" (somebody moved him while it was simulated)."""

    def __init__(self, root, **state) -> None:
        self.library, self.ends, self.did, self.now = Library(root), {}, [], STANDS | state
        self.waited = 0  # so often he stayed ready for the next one
        self.robot = SimpleNamespace(state=lambda fresh: dict(self.now), act=self.act, stay=self.stay)

    def stay(self) -> None:
        self.waited += 1

    def act(self, name: str, label: str) -> None:
        self.did.append(name)
        self.now["tilt_deg"] = 2.0

    def dreamt(self, name: str, tilt: float = 20, balance: str | None = None, travels: bool = False, author: str = "dream",
               done: bool = False) -> None:
        move = {"name": name, "description": f"Do {name}", "author": author, "tags": ["dreamed", name.rsplit("_", 1)[0]],
                "keyframes": [{"ms": 900, "pose": {"left_elbow": 5}}], "limits": {"max_tilt_deg": tilt, "locomotion": travels}}
        self.library.save(move | ({"balance": balance} if balance else {}))
        if done:
            self.run_move(name)
            self.did.clear()

    def run_move(self, name: str) -> dict:
        self.did.append(name)
        end = self.ends[name].pop(0) if self.ends.get(name) else "ok"
        if end == "refused":
            return {"executed": False}
        if end == "moved":
            raise Moved("the body moved since the simulation")
        if end == "tips":
            self.now["tilt_deg"] = 37.0  # he is still falling
        trial = {"ok": end == "ok", "broken_off": end == "cancelled", "job": {"id": len(self.did)}}
        self.library.note_trial(self.library.get(name)["move"], trial)
        return {"executed": True, "body": trial}

    def practise(self, minutes: float = 1) -> tuple[list[dict], dict]:
        """What he tells after every move, and in the end."""
        told, ended = bus.subscribe("practised"), bus.subscribe("practising")
        Practice(self, minutes).run()
        assert ended.get(2).data["state"] == "begins"
        over, rows = ended.get(2).data, []
        while ev := told.get(0.1):
            rows.append(ev.data)
        return rows, over


@pytest.fixture
def lab(tmp_path):
    return Lab(tmp_path)


def test_gentle_things_first_and_only_beyond_what_his_body_has_done(lab):
    for cm in (2, 3, 4, 5, 10):
        lab.dreamt(f"crouch_{cm}cm", done=cm == 2)
    lab.dreamt("lean_forward_10deg", tilt=45)
    lab.dreamt("left_foot_up_2cm", balance="right")
    lab.dreamt("turn_left_20deg", travels=True)  # his steered turns do that better
    lab.dreamt("hello", author="claude")  # a brain made it
    assert plan(lab.library) == [("crouch_4cm", "crouch"), ("lean_forward_10deg", "lean_forward"),
                                 ("left_foot_up_2cm", "left_foot_up"), ("crouch_10cm", "crouch")]
    rows, over = lab.practise()
    assert lab.did == ["crouch_4cm", "lean_forward_10deg", "left_foot_up_2cm", "crouch_10cm"]
    assert all(r["worked"] and not r["gone"] for r in rows) and rows[0]["says"] == "Do crouch_4cm"
    assert (over["worked"], over["tried"], over["why"]) == (4, 4, "I have tried them all") and lab.waited == 3
    assert plan(lab.library) == []  # nothing is left beyond the farthest that worked


def test_what_tips_him_over_twice_is_no_move_of_his(lab):
    lab.dreamt("crouch_4cm"), lab.dreamt("crouch_6cm"), lab.dreamt("lean_back_10deg")
    lab.ends["crouch_4cm"] = ["tips", "tips"]
    rows, over = lab.practise()
    assert lab.did == ["crouch_4cm", "ready", "lean_back_10deg"]  # the farther one would not work either
    assert [(r["worked"], r["gone"], r["why"]) for r in rows] == [(False, False, "it tipped me over"), (True, False, None)]
    assert lab.library.get("crouch_4cm")["trials"] == {"ok": 0, "failed": 1} and over["worked"] == 1
    lab.dreamt("lean_back_20deg")
    rows, _ = lab.practise()  # next time that comes last
    assert [(r["name"], r["gone"]) for r in rows] == [("lean_back_20deg", False), ("crouch_4cm", True)]
    with pytest.raises(MoveError):
        lab.library.get("crouch_4cm")


def test_he_gives_up_what_does_not_work_in_his_head_any_more(lab):
    lab.dreamt("crouch_4cm"), lab.dreamt("lean_back_10deg")
    lab.ends |= {"crouch_4cm": ["refused", "ok"], "lean_back_10deg": ["refused", "refused"]}
    rows, _ = lab.practise()  # the first time it may be only because of the way he stands
    assert lab.did == ["crouch_4cm", "ready", "crouch_4cm", "lean_back_10deg", "ready", "lean_back_10deg"]
    assert [(r["worked"], r["gone"]) for r in rows] == [(True, False), (False, True)]


@pytest.mark.parametrize("how", ["cancelled", "moved"])
def test_an_interrupted_move_has_not_failed(lab, how):
    lab.dreamt("crouch_4cm"), lab.dreamt("lean_back_10deg"), lab.dreamt("lean_left_10deg")
    lab.ends |= {"crouch_4cm": [how], "lean_back_10deg": [how]}
    rows, over = lab.practise()
    assert rows == [] and over["why"] == "Something keeps interrupting me" and lab.did[-1] == "lean_back_10deg"
    assert lab.library.get("crouch_4cm")["trials"] == {"ok": 0, "failed": 0}


@pytest.mark.parametrize("state, why", [
    ({"stop_latched": True}, "told to stop"), ({"held": True}, "holding me"), ({"battery_mv": 11_000}, "battery"),
    ({"busy": True, "job": {"label": "voice"}}, "something else"), ({"lying": True}, "cannot get up")])
def test_what_ends_a_round(tmp_path, state, why):
    lab = Lab(tmp_path, **state)
    lab.dreamt("crouch_4cm")
    rows, over = lab.practise()
    assert rows == [] and why in over["why"] and "crouch_4cm" not in lab.did


def test_he_rests_when_he_is_warm(lab, monkeypatch):
    lab.dreamt("crouch_4cm")
    lab.now["hottest"], told = [6, "left elbow", 64], bus.subscribe("practising")
    round_ = Practice(lab, 1)
    monkeypatch.setattr(round_.wanted, "wait", lambda s: lab.now.update(hottest=[6, "left elbow", 55]))
    round_.run()
    assert [told.get(2).data["state"] for _ in range(3)] == ["begins", "rests", "over"] and round_.worked == 1


def test_who_wants_his_body_gets_it_after_the_move_that_is_running(lab):
    lab.dreamt("crouch_4cm"), lab.dreamt("lean_back_10deg")
    begun, go, run_move = threading.Event(), threading.Event(), lab.run_move
    lab.run_move = lambda name: begun.set() or go.wait(5) and run_move(name)
    round_ = Practice(lab, 1)
    round_.start()
    assert begun.wait(5)
    threading.Timer(0.1, go.set).start()
    round_.give_way()
    assert not round_.is_alive() and lab.did == ["crouch_4cm"]


@pytest.fixture
def keeps_on(lab, monkeypatch):
    """"Keep trying new things until I stop you", in hundredths of a second."""
    monkeypatch.setattr(practice, "EVERY_S", 0.1)
    monkeypatch.setattr(practice, "QUIET_S", 0.1)
    monkeypatch.setattr(practice, "LOOKS_S", 0.0)
    monkeypatch.setattr(practice, "voice_busy", lambda: lab.now.get("talks"))
    told, on = bus.subscribe("practising"), Practice(lab, keep_on=True)
    on.told = lambda state: next(ev.data for ev in iter(lambda: told.get(5), None) if ev.data["state"] == state)
    yield on
    on.told_to_stop = True
    on.join(5)


def test_until_he_is_stopped_he_tries_what_he_dreams_meanwhile(lab, keeps_on):
    lab.dreamt("crouch_4cm")
    keeps_on.todo = plan(lab.library)
    keeps_on.start()
    assert keeps_on.told("waits") == {"state": "waits", "worked": 1, "tried": 1, "why": "I have tried them all"}
    lab.dreamt("crouch_6cm"), lab.dreamt("lean_back_10deg")
    assert keeps_on.told("begins")["moves"] == 2 and keeps_on.told("waits")["worked"] == 2
    assert lab.did == ["crouch_4cm", "crouch_6cm", "lean_back_10deg"]
    bus.publish("stopped", {"latched": False})  # somebody shouted
    time.sleep(0.1)
    assert keeps_on.is_alive()
    bus.publish("stopped", {"latched": True})
    assert keeps_on.told("over") == {"state": "over", "worked": 3, "tried": 3, "why": "I was told to stop"}


@pytest.mark.parametrize("now, then", [({"talks": "someone needs him"}, {"talks": None}), ({"held": True}, {"held": False}),
                                       ({"busy": True, "job": {"label": "voice"}}, {"busy": False}),
                                       ({"battery_mv": 11_000}, {"battery_mv": 11_800})])
def test_he_goes_on_only_when_nobody_needs_him(lab, keeps_on, now, then):
    keeps_on.start()
    keeps_on.told("waits")  # there was nothing to try yet
    lab.now |= now
    lab.dreamt("crouch_4cm")
    time.sleep(0.4)
    assert lab.did == [] and keeps_on.is_alive()
    lab.now |= then
    assert keeps_on.told("waits")["worked"] == 1


def test_asked_again_he_begins_at_once(lab, keeps_on):
    practice.EVERY_S = 1000
    lab.now["talks"] = "someone needs him"
    keeps_on.start()
    keeps_on.told("waits")
    lab.dreamt("crouch_4cm")
    keeps_on.again(Practice(lab, 5))
    assert keeps_on.told("waits")["worked"] == 1 and keeps_on.minutes > 5


def test_who_wants_his_body_gets_it_and_he_goes_on_later(lab, keeps_on):
    lab.dreamt("crouch_4cm"), lab.dreamt("lean_back_10deg")
    keeps_on.todo, begun, go, run_move = plan(lab.library), threading.Event(), threading.Event(), lab.run_move
    lab.run_move = lambda name: begun.set() or go.wait(5) and run_move(name)
    keeps_on.start()
    assert begun.wait(5)
    threading.Timer(0.1, go.set).start()
    keeps_on.give_way()
    assert lab.did == ["crouch_4cm"] and keeps_on.told("waits")["why"] == "I am asked for something else"
    assert keeps_on.told("waits")["tried"] == 1 and lab.did == ["crouch_4cm", "lean_back_10deg"]


@pytest.mark.parametrize("why", ["sleep", "stop dreaming", "falls", "far", "time"])
def test_what_ends_it_for_good(lab, keeps_on, why):
    keeps_on.start()
    keeps_on.told("waits")
    if why == "sleep":
        keep(live_dir() / "asleep.json", {"since": time.time()})
    elif why == "stop dreaming":
        store.set_autonomy(dream_mode="until-stop", stop_at=time.time())  # "keep dreaming" is no stop
        time.sleep(0.1)
        assert keeps_on.is_alive()
        store.set_autonomy(dream_mode="off", stop_at=time.time())
    elif why == "falls":
        for deg in (10, 20, 30, 40, 50, 60):
            kind = ("lean_back", "lean_left", "lean_right")[deg // 10 % 3]
            lab.dreamt(name := f"{kind}_{deg}deg")
            lab.ends[name] = ["tips", "tips"]
    elif why == "far":
        lab.now["tether"] = {"away_cm": 45}
    else:
        keeps_on.until = time.monotonic()
    said = {"sleep": "sent to sleep", "stop dreaming": "told to stop", "falls": "fallen too often", "far": "away from my place",
            "time": "time is up"}[why]
    assert said in keeps_on.told("over")["why"]


@pytest.mark.parametrize("clock, asked, minutes", [("14:30", None, 450), ("10:00", None, 480), ("21:30", None, 60), ("23:10", None, 60),
                                                   ("14:30", 90, 90), ("20:00", 600, 120)])
def test_he_keeps_on_until_ten_in_the_evening(lab, monkeypatch, clock, asked, minutes):
    monkeypatch.setattr(practice.time, "localtime", lambda: time.strptime(clock, "%H:%M"))
    assert Practice(lab, asked, keep_on=True).minutes == minutes
    assert Practice(lab, asked).minutes == min(asked or 5, 30)
