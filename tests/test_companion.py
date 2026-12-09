"""The companion engine without hardware: attention, hearing, touch, sight and the local models switch."""
import asyncio
import json

import numpy as np
import pytest

from tonypi import local_models
from tonypi.companion import CompanionEngine, HandlingDetector, Hearing, MotionDetector, Percept, Social, judge
from tonypi.companion.sight import Motion, bearing


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def chunk(level):
    return np.full(320, level, np.int16).tobytes()


# ---- attention ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["Tony, wave", "hey Tony what time is it", "walk forward", "can you turn left?",
                                  "Tony stop"])
def test_speech_for_tony_is_addressed(text):
    assert judge(text, Social(), 0.0).addressed == "yes", judge(text, Social(), 0.0).reasons


@pytest.mark.parametrize("text", ["Sarah, did you take the keys", "mm", "the quarterly numbers were fine",
                                  "and in other news the storm moved east across the region overnight bringing heavy "
                                  "rain and strong winds to most of the coast while officials urged residents to stay "
                                  "indoors until the weather clears later this week"])
def test_background_talk_is_not(text):
    assert judge(text, Social(), 0.0).addressed == "no", judge(text, Social(), 0.0).reasons


def test_context_makes_plain_words_addressed():
    s = Social()
    assert judge("yes please", s, 100.0).addressed == "no"
    s.tony_asked_t = 95.0  # Tony just asked something: the answer needs no name
    assert judge("yes please", s, 100.0).addressed == "yes"
    s = Social(facing_t=99.0, addressed_t=90.0)  # someone facing Tony, mid-conversation
    assert judge("what about the red one", s, 100.0).addressed == "yes"


def test_stop_and_move_intents():
    v = judge("Whoa, stop!", Social(), 0.0)
    assert v.stop and not v.move
    assert not judge("don't stop the music", Social(), 0.0).stop
    assert judge("Tony, walk to the door", Social(), 0.0).move
    assert not judge("Tony, don't walk", Social(), 0.0).move
    assert judge("anything", Social(), 0.0, source="typed").addressed == "yes"


# ---- hearing --------------------------------------------------------------------------------------------------

def test_onset_offset_and_startle():
    c = Clock()
    h = Hearing(clock=c)
    events = []
    for level in [300] * 100 + [4000] * 30 + [300] * 60:
        c.t += 0.02
        events += h.feed(chunk(level))
    assert events.count("onset") == 1 and events.count("offset") == 1 and "startle" not in events
    assert h.last.peak_db > 15
    events = []
    for level in [300] * 50 + [30000] * 12:  # a shout from a quiet room
        c.t += 0.02
        events += h.feed(chunk(level))
    assert "startle" in events
    events = []
    for level in [300] * 50 + [30000, 300] * 10:  # servo clicks: short impulses, no startle
        c.t += 0.02
        events += h.feed(chunk(level))
    assert "startle" not in events


def test_habituation_and_muted_chunks():
    c = Clock()
    h = Hearing(clock=c)
    for level in [300] * 100 + [3000] * 30 + [300] * 40:
        c.t += 0.02
        h.feed(chunk(level))
    h.habituate()
    for level in [3000] * 20:
        c.t += 0.02
        h.feed(chunk(level))
    assert not h.salient()
    floor = h.floor
    for _ in range(200):
        h.feed(bytes(640), deaf=True)  # Tony talking: the mic sends zeros
    assert h.floor == floor
    h.dishabituate()
    assert h.salient()


# ---- touch ----------------------------------------------------------------------------------------------------

def st(tilt=90.0, raw=None, heading=0.0, busy=False):
    return {"tilt_deg": tilt, "tilt_raw_deg": tilt if raw is None else raw, "heading_deg": heading, "busy": busy}


def test_handling_is_felt_only_while_tony_is_still():
    c = Clock()
    d = HandlingDetector(clock=c)
    kinds = []

    def feed(s, joints=None):
        c.t += 0.2
        kinds.extend(e.kind for e in d.feed(s, joints))
    for _ in range(5):
        feed(st())
    for _ in range(5):
        feed(st(raw=110))  # lifted: accelerometer leaves the fused tilt
    for _ in range(15):
        feed(st())  # put down, still for 2 s
    assert kinds == ["lifted", "set_down"]
    kinds.clear()
    for _ in range(5):
        feed(st(busy=True, raw=130, heading=40))  # his own walk: nothing
    for _ in range(15):
        feed(st(heading=40))
    assert kinds == []
    for _ in range(3):
        feed(st(heading=40), {1: 500, 6: 500})
    feed(st(heading=40), {1: 500, 6: 620})  # someone bends the left elbow
    assert kinds == ["limb_moved"]


# ---- sight ----------------------------------------------------------------------------------------------------

def test_motion_detector():
    m = MotionDetector()
    a = np.full((60, 80), 100, np.uint8)
    assert m.feed(a) is None
    b = a.copy()
    b[10:40, 60:80] = 200  # something on the right
    got = m.feed(b)
    assert got.fraction > 0.1 and got.cx > 0.7
    assert m.feed(np.full((60, 80), 5, np.uint8)).dark
    assert bearing(0.0, 0.9) < 0 and bearing(50.0, 0.0) == 60.0


# ---- the engine -----------------------------------------------------------------------------------------------

class Fx:
    def __init__(self):
        self.calls = []
        self.state = {"busy": False, "body_work": False, "latched": False, "head_pan": 0.0}
        self.awake = False

    def stop_body(self, why, latch):
        self.calls.append(("stop", latch))

    def unlatch(self, why):
        self.calls.append(("unlatch",))

    def wake_voice(self, why):
        self.awake = True
        self.calls.append(("wake", why))

    def voice_awake(self):
        return self.awake

    def notice(self, text):
        self.calls.append(("notice", text))

    def attention(self, v):
        self.calls.append(("attention", v.addressed))

    def look_at(self, pan):
        self.calls.append(("look", round(pan)))

    def body(self):
        return dict(self.state)

    def kinds(self):
        return [c[0] for c in self.calls]


def test_engine_stops_moving_body_on_partial_and_idle_only_when_meant():
    c, fx = Clock(), Fx()
    e = CompanionEngine(fx, clock=c)
    fx.state["busy"] = True
    e.on_partial("Stop")
    e.on_utterance("Stop.")
    assert fx.kinds().count("stop") == 1
    fx.state["busy"], fx.calls = False, []
    c.t += 5
    e.on_utterance("Sarah, stop it, you're blocking the TV and I want to watch the rest of this game in peace")
    assert "stop" not in fx.kinds()
    e.on_utterance("Tony, stop")
    assert ("stop", True) in fx.calls


def test_engine_startle_pauses_only_a_moving_body():
    c, fx = Clock(), Fx()
    e = CompanionEngine(fx, clock=c)
    for level in [300] * 50 + [30000] * 12:
        c.t += 0.02
        e.on_mic(chunk(level))
    assert ("stop", False) not in fx.calls
    fx.state["busy"] = True
    for level in [300] * 50 + [30000] * 12:
        c.t += 0.02
        e.on_mic(chunk(level))
    assert ("stop", False) in fx.calls


def test_engine_reacts_to_people_and_handling_with_rate_limited_notices():
    c, fx = Clock(), Fx()
    e = CompanionEngine(fx, clock=c)
    e.on_percept(Percept(people=[{"facing": True, "x": 0.9, "distance_m": 1.5, "gesture": "none"}],
                         summary="A man is standing by the couch.", t=c.t))
    assert ("wake", "someone arrived") in fx.calls and fx.kinds().count("notice") == 1
    assert ("look", -24) in fx.calls  # head turns toward him
    c.t += 2
    e.on_percept(Percept(people=[{"facing": True, "x": 0.5, "distance_m": 1.0, "gesture": "waving"}], t=c.t))
    assert fx.kinds().count("notice") == 1  # too soon after the last notice
    c.t += 20
    e.on_percept(Percept(people=[{"facing": True, "x": 0.5, "distance_m": 1.0, "gesture": "waving"}], t=c.t))
    assert fx.kinds().count("notice") == 2 and "waving" in fx.calls[-1][1]
    assert judge("what's that", e.social, c.t).addressed == "yes"  # someone facing and waving: plain words count
    for s in [st()] * 15 + [st(raw=110)] * 3:
        c.t += 0.2
        e.on_body_state(s)
    assert any(k == "notice" and "picked me up" in t for k, t in [x for x in fx.calls if len(x) == 2])
    fx.state["busy"] = True
    e.on_body_state(st(busy=True))  # a move starts while he is held: paused, no latch
    assert ("stop", False) in fx.calls


def test_engine_orients_to_motion_and_asks_for_a_look():
    c, fx = Clock(), Fx()
    e = CompanionEngine(fx, clock=c)
    assert e.on_motion(Motion(0.01, 0.5, 0.5)) is None
    assert e.on_motion(Motion(0.2, 0.1, 0.5)) and ("look", 24) in fx.calls
    assert e.on_motion(Motion(0.2, 0.1, 0.5)) is None  # a look just happened
    fx.state["latched"] = True
    c.t += 10
    fx.calls = []
    e.on_motion(Motion(0.2, 0.9, 0.5))
    assert "look" not in fx.kinds()  # stopped: no orienting


# ---- local models ---------------------------------------------------------------------------------------------

def test_local_models_mode(tmp_path, monkeypatch):
    monkeypatch.delenv("TONYPI_LOCAL_MODELS", raising=False)
    monkeypatch.setattr(local_models, "CONFIG", tmp_path / "local-models.json")
    assert local_models.mode() == "off" and not local_models.allowed()
    local_models.set_mode("fallback")
    assert json.loads((tmp_path / "local-models.json").read_text())["mode"] == "fallback"
    health = local_models.CloudHealth(threshold=2)
    net = type("N", (), {"online": lambda self: True})()
    assert not local_models.use_local(health, net)
    health.failed("timeout")
    health.failed("timeout")
    assert local_models.use_local(health, net)
    health.ok()
    assert local_models.use_local(health, type("N", (), {"online": lambda self: False})())
    monkeypatch.setenv("TONYPI_LOCAL_MODELS", "on")
    assert local_models.local_only() and local_models.use_local()
    monkeypatch.setenv("TONYPI_LOCAL_MODELS", "off")
    assert not local_models.use_local(health, type("N", (), {"online": lambda self: False})())
    with pytest.raises(ValueError):
        local_models.set_mode("maybe")


# ---- the brain side -------------------------------------------------------------------------------------------

def test_brain_gets_doubt_and_notices(tmp_path, monkeypatch):
    from tonypi.voice import live

    monkeypatch.setattr(live, "DATA", tmp_path)
    hub = type("Hub", (), {"audio": type("A", (), {"voice_until": 0.0})()})()
    brain = live.LiveBrain(hub)
    brain.tid, calls = "L", []

    async def rpc(method, params=None, timeout=None):
        calls.append((method, params))
        return {"turn": {"id": "t1"}}
    brain._rpc = rpc

    async def run():
        await brain.attention(judge("Tony, wave", Social(), 0.0))
        assert calls == []  # sure it was for Tony: nothing to add
        await brain.attention(judge("the quarterly numbers were fine", Social(), 0.0))
        assert calls[-1][0] == "thread/inject_items" and "addressed=no" in json.dumps(calls[-1][1])
        brain.l_turn = "t9"
        await brain.attention(judge("what about lunch", Social(), 0.0))
        assert calls[-1][0] == "turn/steer"
        brain.l_turn = None
        await brain.notice("Someone is here: a man by the couch.")
        assert calls[-1][0] == "turn/start" and "<senses>" in json.dumps(calls[-1][1])
    asyncio.run(run())
