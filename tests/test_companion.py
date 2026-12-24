"""The companion engine without hardware: attention, hearing, touch, sight and the local models switch."""
import asyncio
import json

import numpy as np
import pytest

from tonypi import local_models
from tonypi.companion import CompanionEngine, Hearing, MotionDetector, Percept, Social, judge, sight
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
                                  "Tony stop", "Teddy, are you there", "Good night, Teddy", "Eddie, what are you doing",
                                  "Teddy stop", "Hey, can you dance?", "Yeah, just sit down.", "Fine. Now wave with both arms.",
                                  "Very good. Could you turn a little?", "Okay, cool, and then bow."])
def test_speech_for_tony_is_addressed(text):
    assert judge(text, Social(), 0.0).addressed == "yes", judge(text, Social(), 0.0).reasons


@pytest.mark.parametrize("text", ["Sarah, did you take the keys", "hey Sarah, have you seen it", "mm",
                                  "the quarterly numbers were fine",
                                  "and in other news the storm moved east across the region overnight bringing heavy "
                                  "rain and strong winds to most of the coast while officials urged residents to stay "
                                  "indoors until the weather clears later this week"])
def test_background_talk_is_not(text):
    assert judge(text, Social(), 0.0).addressed == "no", judge(text, Social(), 0.0).reasons


def test_what_speaks_against_it_can_be_told():
    assert judge("Sarah, did you take the keys?", Social(), 0.0).against == ["talking to Sarah"]
    assert judge("Teddy, wave", Social(), 0.0).against == []
    for hesitates in ("The, uh, the red one.", "Moving, no, turning to the left.", "Your, um, your left arm."):
        assert judge(hesitates, Social(), 0.0).against == []


@pytest.mark.parametrize("text", ["Teddy is new here.", "This is Teddy.", "Tony walks on carpets only.", "I like that Teddy.",
                                  "He can wave with both arms.", "Teddy's knees are still a bit weak."])
def test_talk_about_him_is_not_talk_to_him(text):
    """He answered everything that was said about him (2026-12-23)."""
    talking = Social(addressed_t=90.0)
    v = judge(text, talking, 100.0)
    assert v.addressed != "yes" and any("talking about" in why for why in v.against), v.reasons


@pytest.mark.parametrize("text", ["Teddy Pie, look at me.", "TeddyPi, sit down.", "Come here Teddy.", "Thanks Teddy.",
                                  "Okay. Teddy, turn around.", "Teddy, is it raining?", "What do you think Teddy?",
                                  "Teddy pass me the ball.", "Teddy yes please.", "I want you to turn around.",
                                  "So, Teddy, where", "Wave, and then bow.", "All right, stand up."])
def test_called_or_asked_he_is_meant(text):
    assert judge(text, Social(), 0.0).addressed == "yes", judge(text, Social(), 0.0).reasons


@pytest.mark.parametrize("text", ["See, it works.", "My sister called. He is with her.", "Careful, that is hot."])
def test_these_are_about_nobody_that_could_be_him(text):
    assert not any("talking" in why for why in judge(text, Social(), 0.0).against)


def test_a_sentence_that_breaks_off_is_doubted():
    talking = Social(addressed_t=75.0)
    assert judge("We would rather.", talking, 100.0).p > 2 * judge("We would rather", talking, 100.0).p
    assert judge("Teddy, lift your", talking, 100.0).addressed == "yes" == judge("Wave with both arms", talking, 100.0).addressed


def test_context_makes_plain_words_addressed():
    s = Social()
    assert judge("Yes, please.", s, 100.0).addressed == "no"
    s.tony_asked_t = 95.0  # Tony just asked something: the answer needs no name
    assert judge("Yes, please.", s, 100.0).addressed == "yes"
    s = Social(facing_t=99.0, addressed_t=90.0)  # someone facing Tony, mid-conversation
    assert judge("What about the red one?", s, 100.0).addressed == "yes"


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
    assert "startle" in events and "shout" not in events  # 40 dB over the quiet
    events = []
    for level in [60] * 200 + [4000] * 20 + [30000] * 12:  # talk that becomes a shout
        c.t += 0.02
        events += h.feed(chunk(level))
    assert events.count("startle") == events.count("shout") == 1 and h.segment.held_db > h.shout_db
    events = []
    for level in [60] * 200 + [0] * 20 + [4000] * 20 + [0] * 20 + [30000] * 12:  # while he talks or plays a tune himself
        c.t += 0.02
        events += h.feed(chunk(level), deaf=level != 60)
    assert events == ["offset", "shout"] or events == ["shout"]
    events = []
    for level in [300] * 400:
        h.feed(chunk(level))
    for level in [300] * 50 + [30000, 300] * 10:  # servo clicks: short impulses, no startle
        c.t += 0.02
        events += h.feed(chunk(level))
    for level, deaf in [(300, False)] * 50 + [(30000, True)] * 50 + [(30000, False)] * 12:  # his arms, while he talked
        c.t += 0.02
        events += h.feed(chunk(level), deaf)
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
        self.awake = self.reading = False

    def stop_body(self, why, latch):
        self.calls.append(("stop", latch))

    def unlatch(self, why):
        self.calls.append(("unlatch",))

    def wake_voice(self, why):
        self.awake = True
        self.calls.append(("wake", why))

    def voice_awake(self):
        return self.awake

    def reads_along(self):
        return self.reading

    def notice(self, text, aside=False):
        self.calls.append(("notice by the way" if aside else "notice", text))

    def attention(self, v, early=False):
        self.calls.append(("doubt" if early else "attention", v.addressed))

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


def test_engine_hears_the_stop_that_follows_a_shout():
    """The shout only paused him, and he is still already when the word is known: it latches all the same."""
    c, fx = Clock(), Fx()
    e = CompanionEngine(fx, clock=c)
    fx.state["busy"] = True
    for level in [300] * 50 + [30000] * 12:
        c.t += 0.02
        e.on_mic(chunk(level))
    fx.state["busy"] = False
    e.on_partial("Stop")
    c.t += 0.6
    e.on_utterance("Stop!")
    assert [x for x in fx.calls if x[0] == "stop"] == [("stop", False), ("stop", True)]


def test_engine_does_not_wait_for_the_end_of_an_utterance_that_nobody_reports():
    """The second pair of ears heard "stop", the conversation made nothing of it. The next request still counts."""
    c, fx = Clock(), Fx()
    e = CompanionEngine(fx, clock=c)
    fx.state["busy"] = fx.awake = True
    e.on_partial("Stop")
    fx.state.update(busy=False, latched=True)
    c.t += 10
    e.on_utterance("Teddy, wave.")
    assert fx.kinds() == ["stop", "unlatch", "attention"]


def test_engine_doubts_words_for_somebody_else_while_they_are_said():
    c, fx = Clock(), Fx()
    e, fx.awake = CompanionEngine(fx, clock=c), True
    for so_far in ("Sarah,", "Sarah, did", "Sarah, did you", "Sarah, did you take"):
        e.on_partial(so_far)
    assert fx.kinds() == ["doubt"]  # once
    e.on_utterance("Sarah, did you take the keys?")
    e.on_partial("Teddy, did you take")
    assert fx.kinds() == ["doubt", "attention"]
    e.on_partial("Sarah, look at this")  # words that no conversation hears: nobody reports their end
    c.t += 10
    e.on_partial("Sarah, look at that")
    assert fx.kinds() == ["doubt", "attention", "doubt", "doubt"]


def test_his_own_motors_open_no_conversation_but_words_do():
    """They sound like somebody talking, and he began to listen with nearly every move (2026-12-24)."""
    def sounds(seconds, level=3000, motors=True):
        for _ in range(round(seconds / 0.02)):
            c.t += 0.02
            e.on_body(motors, False, whirrs=motors)
            e.on_mic(chunk(level))
    for ears in True, False:
        c, fx = Clock(), Fx()
        e = CompanionEngine(fx, clock=c)
        sounds(2, 60, motors=False)
        sounds(1)  # he begins to move, and only now somebody is needed who reads along
        fx.reading = ears
        sounds(0.2)
        assert "wake" not in fx.kinds() and e.sound_t < 0
        sounds(4)
        assert ("wake" in fx.kinds()) != ears  # nobody does: then it may be somebody
    c, fx = Clock(), Fx()
    e, fx.reading, fx.state["busy"] = CompanionEngine(fx, clock=c), True, True
    sounds(2)
    for words in "Yeah.", "Sarah, did you take the keys?", "Stop", "Teddy", "And what is", "That looks good":
        fx.calls, fx.awake = [], False
        e.on_partial(words)
        assert ("wake" in fx.kinds()) == (words not in ("Yeah.", "Sarah, did you take the keys?")), words
        assert ("stop" in fx.kinds()) == (words == "Stop")
    fx.calls, fx.awake = [], True
    sounds(0.1)
    fx.awake = False
    e.on_partial("Goodnight, Teddy.")  # that was the end of a conversation, and not the beginning of the next
    assert not fx.calls
    sounds(1, 60, motors=False)
    sounds(0.2, motors=False)  # he stands still: at once, as ever
    assert fx.kinds() == ["wake"] and e.sound_t == c.t


def test_a_television_does_not_talk_over_him():
    c = Clock()
    e = CompanionEngine(Fx(), clock=c)
    assert e.talked_over("No, not like") and e.talked_over("That is wrong")
    assert not e.talked_over("Sarah, did you take")
    c.t += 60
    e.on_utterance("and now the weather for the weekend with sunny spells in the north")
    e.on_utterance("Teddy, how are you?")
    e.on_answered()  # him, and not the television
    assert not e.talked_over("Heavy rain is") and not e.talked_over("No, not like")
    assert e.talked_over("Teddy, not like that") and e.talked_over("Turn around") and e.talked_over("Stop.")
    c.t += 700  # nothing more was heard of it
    assert e.talked_over("No, not like")


def test_people_who_talk_to_each_other_are_no_television():
    c = Clock()
    e = CompanionEngine(Fx(), clock=c)
    for text in "Sarah, did you take the keys?", "Sarah, the car is still open.":
        for level in *[20] * 300, *[3000] * 50, *[20] * 40:
            c.t += 0.02
            e.on_mic(chunk(level))
        assert e.on_utterance(text).addressed == "no"
    assert not e.talked_over("No, not like") and e.talked_over("Teddy, not like that")  # they are still at it
    c.t += 31
    assert e.talked_over("No, not like")
    assert e.hearing.ambient_db is None and e.social.ambient_since is None  # and nobody is as loud as the background


def test_what_he_answered_was_meant_for_him():
    """The conversation knows it better than the cues. Else one wrong guess makes the next one more likely."""
    c, fx = Clock(), Fx()
    e = CompanionEngine(fx, clock=c)
    fx.state["latched"] = True

    def hears(*levels):
        for level in levels:
            c.t += 0.02
            e.on_mic(chunk(level))

    def says(text, level=3000):
        hears(*[level] * 50, *[20] * 40)
        return e.on_utterance(text).addressed
    hears(*[20] * 300)
    assert says("It is a bit cold in here today.") == "no"
    assert not e.talked_over("No, not like") and e.hearing.ambient_db
    e.on_answered()
    assert e.talked_over("No, not like") and not e.hearing.ambient_db
    assert "unlatch" not in fx.kinds()  # an answer of his does not, the next words for him do
    assert says("It was warmer in the other room.") == "yes" and "unlatch" in fx.kinds()
    c.t += 100  # a while later the same voice still counts for something, and another one does not
    assert says("I will open the window for a while.") == "maybe"
    assert says("I will open the window for a while.", level=300) == "no"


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


def test_talk_does_not_stop_a_move_but_stop_and_a_shout_do():
    def hears(levels, words=(), after_s=0.5, **state):
        """What he does when somebody makes these sounds while he moves, and `words` were read along after a while."""
        c, fx = Clock(), Fx()
        e = CompanionEngine(fx, clock=c)
        fx.reading = state.pop("reading", True)
        fx.state |= {"busy": True, **state}
        said, stops = list(words), []
        for i, level in enumerate([20] * 300 + levels + [20] * 100):
            c.t += 0.02
            if said and (i - 300) * 0.02 >= after_s:
                e.on_partial(said.pop(0))
            e.on_mic(chunk(level))
            stops += [(round((i - 300) * 0.02, 1), latch) for kind, latch in fx.calls if kind == "stop"]
            fx.calls.clear()
        return stops
    talk, shout = [1500] * 60, [9000] * 60  # 37 and 53 dB over the quiet
    assert hears(talk, ["And", "And then", "And then bow."]) == []
    assert hears(talk, ["Stop."]) == [(0.5, True)] == hears(talk, ["Hold on."]) == hears(talk, ["Teddy, wait."])
    assert hears(shout, ["Oh no!"]) == [(0.1, False)]
    assert hears(talk) == []  # a laugh, a knock: no words come
    assert hears(talk, ["And then bow."], reading=False) == [(0.1, False)]  # nobody would know the words in time
    assert hears(shout, ["Oh no!"], gets_up=True) == []  # after a fall he does not stay half way up
    assert hears(shout, ["Stop."], gets_up=True) == [(0.5, True)]


def test_engine_reacts_to_people_with_rate_limited_notices():
    c, fx = Clock(), Fx()
    e = CompanionEngine(fx, clock=c, orient=True)
    assert not e.someone_near(900)
    e.on_percept(Percept(summary="An empty couch.", t=c.t))
    c.t += 400
    e.on_percept(Percept(people=[{"facing": True, "x": 0.9, "distance_m": 1.5, "gesture": "none"}],
                         summary="A man is standing by the couch.", t=c.t))
    assert ("wake", "someone arrived") in fx.calls and fx.kinds().count("notice") == 1
    assert ("look", -38) in fx.calls  # head turns toward him
    assert e.someone_near(900)
    c.t += 2
    e.on_percept(Percept(people=[{"facing": True, "x": 0.5, "distance_m": 1.0, "gesture": "waving"}], t=c.t))
    assert fx.kinds().count("notice") == 1  # too soon after the last notice
    c.t += 20
    e.on_percept(Percept(people=[{"facing": True, "x": 0.5, "distance_m": 1.0, "gesture": "waving"}], t=c.t))
    assert fx.kinds().count("notice") == 2 and "waving" in fx.calls[-1][1]
    assert judge("What's that?", e.social, c.t).addressed == "yes"  # someone facing and waving: plain words count


def test_he_does_not_greet_into_a_conversation_and_his_answer_does_not_make_it_his():
    c, fx = Clock(), Fx()
    e = CompanionEngine(fx, clock=c)
    fx.awake = True
    e.on_percept(Percept(summary="A desk."))
    c.t += 400
    assert e.on_utterance("Teddy is new here.").addressed != "yes" and not e.on_answered()
    e.on_percept(Percept(people=[{"facing": False, "x": 0.5}], summary="Somebody at a desk."))
    assert fx.kinds()[-1] == "notice by the way"
    assert e.on_utterance("Teddy, are you there?").addressed == "yes" and e.on_answered()


def test_with_his_face_in_the_rug_it_is_dark_and_no_news():
    c, fx = Clock(), Fx()
    e = CompanionEngine(fx, clock=c)
    dark = Motion(0.9, 0.5, 0.5, dark=True)
    for state in ({"busy": True}, {"lying": True}):
        fx.state |= state
        e.on_motion(dark)
        fx.state |= dict.fromkeys(state, False)
    assert fx.calls == []
    e.on_motion(dark)
    assert fx.kinds() == ["notice"]


def test_people_who_walk_by_are_no_news_and_the_cat_only_once(monkeypatch):
    c, fx = Clock(), Fx()
    e = CompanionEngine(fx, clock=c)
    seen = {"people": [{"facing": False, "x": 0.5, "distance_m": 2.0, "gesture": "none"}], "notable": "nothing",
            "summary": "Somebody walks past a chair."}
    monkeypatch.setattr(sight, "ask", lambda *a, **k: seen)
    for _ in range(10):
        c.t += 40
        assert not e.on_percept(sight.look(b""))
    assert fx.calls == []
    seen |= {"notable": sight.NOTABLE[0], "summary": "A cat sits on the rug."}
    told = []
    for _ in range(20):
        c.t += 40
        told.append(e.on_percept(sight.look(b"")))
    assert told[0] and sum(told) == 2 and fx.calls[-1] == ("notice", "I noticed: an animal is here. A cat sits on the rug.")


def test_somebody_who_was_there_all_along_does_not_arrive():
    c, fx = Clock(), Fx()
    e = CompanionEngine(fx, clock=c)
    legs = Percept(people=[{"facing": False, "x": 0.5}], summary="Legs under a desk.")
    e.on_percept(legs)  # they were here when he woke up
    assert e.on_motion(Motion(0.2, 0.5, 0.5))
    e.on_percept(legs)
    c.t += 119
    assert e.on_motion(Motion(0.0, 0.5, 0.5)) is None
    c.t += 2
    assert "still there" in e.on_motion(Motion(0.0, 0.5, 0.5))
    c.t += 600
    assert e.on_motion(Motion(0.0, 0.5, 0.5)) is None  # once is enough
    e.on_percept(legs)  # they moved a foot after ten minutes
    assert fx.calls == []
    e.on_percept(Percept(summary="A desk."))
    c.t += 200
    e.on_percept(legs)  # somebody who fetched a glass of water
    assert fx.calls == []
    e.on_percept(Percept(summary="A desk."))
    c.t += 301
    e.on_percept(legs)
    assert fx.kinds() == ["wake", "notice"]
    e.on_percept(Percept(summary="A desk."))
    c.t += 400
    e.on_utterance("Teddy, how are you?")
    fx.calls = []
    c.t += 5
    e.on_percept(Percept(people=[{"facing": True, "x": 0.5}], summary="A woman."))  # he looked up at who said that
    assert fx.calls == []


def test_engine_tells_what_tonyd_feels_and_lets_no_move_start_in_somebodys_hands():
    c, fx = Clock(), Fx()
    e = CompanionEngine(fx, clock=c)
    assert e.on_felt("lifted", "Someone picked me up or is shaking me.")
    assert fx.calls == [("wake", "touched: lifted"), ("notice", "Someone picked me up or is shaking me.")]
    fx.calls = []
    c.t += 1
    assert not e.on_felt("set_down", "Someone put me down.")  # too soon after the last notice
    assert e.handled()
    c.t += 100
    assert e.handled()  # they may be putting him into a pose, and think about the next joint
    c.t += 100
    assert not e.handled()

    e.on_body(busy=False, held=True)
    c.t += 0.1
    e.on_body(busy=True, held=False)  # tonyd forgets the hands the moment a move starts
    assert fx.calls == [("stop", False)]  # paused, no latch
    fx.calls = []
    c.t += 5
    e.on_body(busy=False, held=False)
    e.on_body(busy=True, held=False)
    assert fx.calls == []


def test_engine_orients_to_motion_only_when_allowed_and_asks_for_a_look():
    c, fx = Clock(), Fx()
    still = CompanionEngine(Fx(), clock=c)
    assert still.on_motion(Motion(0.2, 0.1, 0.5)) and not still.fx.calls  # the neck stays where it is by default
    e = CompanionEngine(fx, clock=c, orient=True)
    assert e.on_motion(Motion(0.01, 0.5, 0.5)) is None
    assert e.on_motion(Motion(0.2, 0.1, 0.5)) and ("look", 33) in fx.calls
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

def test_codex_gets_doubt_and_notices(monkeypatch):
    """GPT-Live has no head of its own: Codex behind it hears who words were for and what the senses noticed."""
    from types import SimpleNamespace

    from tonypi.mind import models
    from tonypi.voice import live

    monkeypatch.setenv("TONYPI_MODEL_VOICE", "codex:gpt-live-1.2")
    monkeypatch.setattr(models, "health", models._Health())
    brain = live.LiveBrain(SimpleNamespace(audio=SimpleNamespace(voice_until=0.0)))
    brain.tid, calls = "L", []

    async def rpc(method, params=None, timeout=None):
        calls.append((method, params))
        return {"turn": {"id": "t1"}}
    brain._rpc = rpc

    async def run():
        brain.brain_up.set()
        await brain.attention(judge("Tony, wave", Social(), 0.0))
        assert calls == []  # sure it was for Tony: nothing to add
        await brain.attention(judge("the quarterly numbers were", Social(), 0.0), early=True)
        assert calls == []  # Codex starts only when they are over
        await brain.attention(judge("the quarterly numbers were fine", Social(), 0.0))
        assert calls[-1][0] == "thread/inject_items" and "addressed=no" in json.dumps(calls[-1][1])
        brain.l_turn = "t9"
        await brain.attention(judge("what about lunch", Social(), 0.0))
        assert calls[-1][0] == "turn/steer"
        brain.l_turn = None
        await brain.notice("Someone is here: a man by the couch.")
        assert calls[-1][0] == "turn/start" and "<senses>" in json.dumps(calls[-1][1])
    asyncio.run(run())
