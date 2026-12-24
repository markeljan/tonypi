"""Whom was that said to (src/tonypi/voice/whom.py)? With a stand-in for the `claude` that is held open."""
import asyncio
import re
import time
from types import SimpleNamespace

import pytest
from test_voice_talk import house, said, soon  # noqa: F401

from tonypi.mind import models, soul
from tonypi.mind.memory import memory
from tonypi.mind.models import Route
from tonypi.voice import eleven, whom
from tonypi.voice.audio import NEVER

OPUS = Route("claude", "claude-opus-5-6", "low")


@pytest.fixture
def judge(monkeypatch):
    """`says`: how likely a line is for him that has these words in it; any other line is."""
    j = SimpleNamespace(says={}, takes_s=0.02, asked=[], made=[], fails="")

    class Open:
        def __init__(self, route, system) -> None:
            assert system == soul.role("whom")
            self.route, self.asked, self.closed = route, 0, False
            j.made.append(self)

        async def start(self) -> None:
            if j.fails == "to start":
                raise FileNotFoundError("claude")

        async def ask(self, text, timeout) -> str:
            assert not self.closed and timeout > 1
            self.asked += 1
            j.asked.append(text)
            await asyncio.sleep(j.takes_s)
            if j.fails:
                raise RuntimeError(j.fails)
            return str(next((n for words, n in j.says.items() if words in text.splitlines()[-1]), 90))

        def close(self) -> None:
            self.closed = True

    pick = models.pick
    monkeypatch.setattr(models, "Open", Open)
    monkeypatch.setattr(models, "health", models._Health())
    monkeypatch.setattr(models, "pick", lambda job: (
        None if models.health.resting(OPUS) else OPUS) if job == "whom" else pick(job))
    return j


class Listener:
    """As much of a conversation as the judge needs."""

    def __init__(self) -> None:
        self.log: list = []  # "doubt", "trust", and whether he was meant
        self.brain = SimpleNamespace(lately_said=lambda: ["Teddy: Good morning."])
        self.hub = SimpleNamespace(engine=SimpleNamespace(others_t=NEVER))
        self.tasks: list[asyncio.Task] = []

    def go(self, work) -> None:
        self.tasks.append(asyncio.create_task(work))

    def doubt(self, yes) -> bool:
        self.log.append("doubt" if yes else "trust")
        return True

    def whose(self, mine) -> None:
        self.log.append(mine)

    def after_all(self) -> None:
        self.log.append("after all")


def listening(judge, scene) -> Listener:
    """Plays `scene(whom, listener)` in a conversation that has just begun."""
    async def run():
        t = Listener()
        w = whom.Whom(t)
        await w.open()
        try:
            await asyncio.wait_for(scene(w, t), 10)
        finally:
            w.close()
            for task in t.tasks:
                task.cancel()
            for e in await asyncio.gather(*t.tasks, return_exceptions=True):
                assert e is None or isinstance(e, asyncio.CancelledError), e
        return t
    return asyncio.run(run())


def test_it_is_asked_while_the_sentence_is_still_being_said(judge):
    async def scene(w, t):
        words = "Did you bring the tickets for the museum with you?".split()
        for n in range(1, len(words) + 1):
            w.reads(" ".join(words[:n]).rstrip("?"), False)
            await asyncio.sleep(0.03)
        assert [q.splitlines()[-1] for q in judge.asked] == ["Heard: Did you bring the tickets ...",
                                                             "Heard: Did you bring the tickets for the museum with ..."]
        assert judge.asked[0].splitlines()[0] == "Teddy: Good morning."  # it knows what was said before, and is told once
        assert "Teddy" not in judge.asked[1]
        w.reads(" ".join(words), True)
        await soon(lambda: len(judge.asked) == 3)
        assert judge.asked[2] == "Heard: Did you bring the tickets for the museum with you?"
        w.reads("I went to the shop", True)  # a pause for breath
        w.reads("and it was closed.", True)
        await soon(lambda: judge.asked[-1] == "Heard: I went to the shop and it was closed.")
    assert listening(judge, scene).log == []


def test_no_sentence_is_asked_about_twice(judge):
    judge.says["him"], judge.takes_s = 4, 0.1

    async def scene(w, t):
        w.reads("Where did you buy him", False)
        await soon(lambda: judge.asked)
        w.reads("Where did you buy him?", True)  # the answer is still on its way
        w.heard("Where did you buy him?")
        await soon(lambda: w.mine is False)
        w.reads("Did you really build him", False)
        await soon(lambda: t.log[-1] == "doubt")  # it is there
        w.heard("Did you really build him?")  # he knows that it is over before the second pair of ears does
        assert w.mine is False and t.log == [True, False, "doubt", False]
        w.reads("What a day.", True)
        await soon(lambda: len(judge.asked) == 3)
        assert judge.asked == ["Teddy: Good morning.\nHeard: Where did you buy him ...",
                               "Heard: Where did you buy him?\nHeard: Did you really build him ...",
                               "Heard: Did you really build him?\nHeard: What a day."]
    listening(judge, scene)


def test_after_a_line_for_somebody_else_a_clear_beginning_is_enough(judge):
    judge.takes_s = 0.2

    async def scene(w, t):
        for likely, words in ((60, "And what would you like to do today?"), (40, "So how far is it to the moon?")):
            judge.says[words[:15]], n, w.others = likely, len(judge.asked), True
            w.reads(" ".join(words.split()[:5]), False)
            await soon(lambda: len(judge.asked) == n + 1)
            w.heard(words)
            assert w.mine is None
            await soon(lambda: w.turn[0].judged)
            assert w.mine is (True if likely == 60 else None) and w.turn[0].score is None
            await soon(lambda: w.mine and w.turn[0].score == likely)
        assert t.log == [True, "after all", True]
        w.others = True
        w.reads("Tell me what you did", False)
        await soon(lambda: w.lines[0].judged)
        w.heard("Tell me what you did this morning.")
        assert w.mine and w.turn[0].score is None  # that was known before he had the words
    listening(judge, scene)


@pytest.mark.parametrize("words, likely, others, again", [
    ("What is your favourite colour?", 70, True, True), ("What is your favourite colour?", 70, False, False),
    ("What would you cook?", 35, True, False), ("Be quiet, Teddy.", 90, True, False)])
def test_used_to_talk_of_others_he_is_told_once_more_what_was_for_him(judge, words, likely, others, again):
    judge.says[words[:-1]] = likely

    async def scene(w, t):
        w.others = others
        w.heard(words)
        await soon(lambda: w.turn[0].score is not None)
        assert w.mine and t.log.count("after all") == again
    listening(judge, scene)


def test_an_answer_that_is_out_of_date_does_not_count(judge):
    judge.says["Did you see the big"], judge.takes_s = 5, 0.1

    async def scene(w, t):
        for paused in (False, True):
            w.reads("Did you see the big", False)
            await soon(lambda: w.asking)
            w.reads("Did you see the big red ball, Teddy?", paused)
            await soon(lambda: not w.asking)
            assert not t.log and w.lines[-1].score == (100 if paused else None)
            w.lines = []
    listening(judge, scene)


@pytest.mark.parametrize("words", ["Teddy, come and look at this big thing.", "Now stop that, all of you, right away."])
def test_his_name_and_stop_need_no_opinion(judge, words):
    async def scene(w, t):
        w.others = True
        for n in range(1, 9):
            w.reads(" ".join(words.split()[:n]), n == 8)
        w.heard(words)
        assert t.log == [True] and not w.others
        w.note("Teddy: Yes.")
        w.reads("What a day.", True)
        await soon(lambda: judge.asked)
        assert judge.asked == [f"Teddy: Good morning.\nHeard: {words}\nTeddy: Yes.\nHeard: What a day."]  # but it is told
    listening(judge, scene)


def test_he_is_told_before_he_has_the_words_and_told_again_when_his_name_comes_last(judge):
    judge.says["parcel"] = 3

    async def scene(w, t):
        w.reads("Did you put the parcel", False)
        await soon(lambda: t.log == ["doubt"])
        w.reads("Did you put the parcel on the table for me", False)
        await soon(lambda: len(judge.asked) == 2)
        assert t.log == ["doubt"]  # once is enough
        w.reads("Did you put the parcel on the table for me, Teddy?", True)
        w.heard("Did you put the parcel on the table for me, Teddy?")
        assert t.log == ["doubt", "trust", True, "after all"]
    listening(judge, scene)


def test_the_doubt_of_the_cues_is_put_right(judge):
    async def scene(w, t):
        w.reads("And then I thought", False)
        w.doubted()
        w.reads("And then I thought about you", False)
        await soon(lambda: t.log == ["trust"])
        w.heard("And then I thought about you and me.")
        assert t.log == ["trust", True] and w.turn[0].score is None  # that much is certain
        await soon(lambda: t.log == ["trust", True, "after all"])
    listening(judge, scene)


def test_whoever_talks_with_him_does_not_wait_and_a_late_no_silences_him(judge):
    judge.says["Rex"], judge.takes_s = 5, 0.2

    async def scene(w, t):
        w.heard("Good boy, Rex.")
        assert t.log == [True]
        await soon(lambda: t.log == [True, False])
        assert w.mine is False and w.others
        w.heard("Sit down, Rex.")
        assert w.mine is None  # now he waits
        await soon(lambda: w.mine is False)
        w.leave()  # he feels something, or it was written to him
        assert w.mine and t.log == [True, False, False]
        w.heard("Good boy, Rex.")
        w.turn_t -= whom.LATE_S
        w._be(True)
        await soon(lambda: w.turn[0].score == 5)
        assert w.mine  # by now he has said it
    listening(judge, scene)


def test_one_sentence_for_him_makes_it_his_turn(judge):
    judge.says.update({"cake": 4, "wave": 95})

    async def scene(w, t):
        w.others = True
        w.reads("I would like some cake.", True)
        w.reads("Can you wave?", True)
        w.reads("Some more", False)  # the next sentence has begun
        w.heard("I would like some cake. Can you wave?")
        await soon(lambda: w.mine is not None)
        assert w.mine and [line.score for line in w.turn] == [4, 95]
    listening(judge, scene)


def test_he_waits_a_second_and_not_longer(judge, monkeypatch):
    monkeypatch.setattr(whom, "WAIT_S", 0.2)
    judge.takes_s, judge.says["parcel"] = 0.5, 3

    async def scene(w, t):
        w.others, t0 = True, time.monotonic()
        w.heard("That was nice.")
        assert w.mine is None
        await soon(lambda: w.mine)
        assert 0.15 < time.monotonic() - t0 < 0.45 and t.log == [True]
        w.reads("Did you put the parcel", False)
        await soon(lambda: t.log == [True, "after all", "doubt"])
        w.heard("Did you put the parcel on the table?")
        await soon(lambda: w.mine is False, 0.4)  # then its beginning has to do
        assert t.log[-1] is False
    listening(judge, scene)


def test_when_nobody_can_tell_he_goes_by_the_cues_alone(judge, monkeypatch):
    async def scene(w, t):
        w.others, judge.fails = True, "You've hit your limit"
        w.heard("That was nice.")
        await soon(lambda: w.mine)  # at once, not after a second
        assert judge.made[0].closed and models.health.resting(OPUS) == "You've hit your limit"
        w.reads("Is it going to rain today or not?", True)
        w.heard("Is it going to rain today or not?")
        assert w.mine and len(judge.asked) == 1 and len(judge.made) == 1
        monkeypatch.setattr(models, "health", models._Health())  # a minute later
        w.tried_t, judge.fails = NEVER, ""
        w.heard("What about tomorrow?")
        assert w.mine
        await soon(lambda: w.judge)
        w.reads("And after that?", True)
        await soon(lambda: len(judge.asked) == 2)
    listening(judge, scene)

    judge.fails = "to start"

    async def nobody(w, t):
        assert not w.judge and judge.made[-1].closed
        w.others = True
        w.heard("That was nice.")
        assert t.log == [True]
    listening(judge, nobody)


def test_after_many_questions_a_fresh_one_takes_over_and_knows_what_was_said(judge, monkeypatch):
    monkeypatch.setattr(whom, "MANY", 3)

    async def scene(w, t):
        for n, word in enumerate(("one", "two", "three", "four"), 1):
            w.reads(f"This is {word}.", True)
            await soon(lambda: len(judge.asked) == n and not w.asking)
        assert [j.asked for j in judge.made] == [3, 1] and judge.made[0].closed and not judge.made[1].closed
        assert judge.asked[3] == ("Teddy: Good morning.\nHeard: This is one.\nHeard: This is two.\nHeard: This is three.\n"
                                  "Heard: This is four.")
    listening(judge, scene)


# ---- the whole service ------------------------------------------------------------------------------------------------

def told(h, text: str) -> int:
    return sum(m.get("text") == text for m in h.eleven.got)


async def hello(h) -> None:
    await h.somebody_says("Teddy, hello.", lambda e: e.speaks("Hello."))
    await soon(lambda: said() == ["Hello."])
    await asyncio.sleep(0.6)  # his microphone opens again


def test_what_is_said_to_somebody_else_he_neither_answers_nor_does(house, judge, caplog):  # noqa: F811
    caplog.set_level("INFO")
    judge.says.update({"tickets": 4, "umbrella": 8})

    async def run():
        async with house() as h:
            await hello(h)
            assert not judge.asked

            async def joins_in(e):
                result.append((await e.calls("act", move="wave"))["result"])
                await e.speaks("I have none.")
            result: list[dict] = []
            talk = asyncio.create_task(h.somebody_says("Did you bring the tickets for the museum with you?", joins_in, 3.2))
            await soon(lambda: told(h, eleven.DOUBT), 5)
            assert not talk.done()  # he knows it before they have finished
            await soon(lambda: told(h, eleven.UNHEARD) == 1, 5)
            assert memory().events(("heard",))[-1]["data"] == {"to_me": False}
            assert time.monotonic() - h.hub.engine.others_t < 2

            await h.somebody_says("And the umbrella?", joins_in)  # too short to be told in time, so he waits
            await soon(lambda: told(h, eleven.UNHEARD) == 2)
            assert result == [eleven.NOT_FOR_HIM] * 2 and not h.tony.moves()
            assert said() == ["Hello."] and len(h.played) == 1

            async def does_it(e):
                assert (await e.calls("act", move="wave"))["result"]["ok"]
                await e.speaks("Like this.")
            judge.takes_s = 0.4
            await h.somebody_says("Can you wave?", does_it)
            await soon(lambda: said() == ["Hello.", "Like this."])
            assert h.tony.moves() and not memory().events(("heard",))[-1]["data"]
            waited, = [float(x[1]) for m in caplog.messages if (x := re.match(r"he waited ([\d.]+) s to know", m))]
            assert 0.2 < waited < 1
    asyncio.run(run())


def test_a_moment_too_late_he_falls_silent(house, judge):  # noqa: F811
    judge.says["Rex"], judge.takes_s = 5, 0.6

    async def run():
        async with house() as h:
            await hello(h)
            await h.somebody_says("Good boy, Rex.", lambda e: e.speaks("I am a bear, and I do my best every day.", 3.0))
            await soon(lambda: len(h.played) == 2 and h.hub.audio.talking)  # whoever talks with him does not wait
            await soon(lambda: not h.hub.audio.talking, 1.5)
            assert told(h, eleven.UNHEARD) == 1 and said() == ["Hello."]
            await h.eleven.send("audio", audio_base_64="AAAA", event_id=h.eleven.number)  # the rest of it
            await asyncio.sleep(0.1)
            assert len(h.played) == 2
    asyncio.run(run())


@pytest.mark.parametrize("likely, news", [(4, "contextual_update"), (90, "user_message")])
def test_what_he_began_for_somebody_elses_words_is_no_news(house, judge, likely, news):  # noqa: F811
    judge.says["hello"], judge.takes_s = likely, 0.5

    async def run():
        async with house() as h:
            await hello(h)
            await h.somebody_says("Come on, say hello to him.", lambda e: e.calls("see", eye="desk", question="Who is it?"))
            got = await soon(lambda: [m for m in h.eleven.got if "You could not look" in m.get("text", "")], 5)
            assert got[0]["type"] == news and h.hub.live.talk.whom.mine is (likely == 90)
    asyncio.run(run())


@pytest.mark.parametrize("likely", [6, 90])
def test_what_would_last_waits_for_the_verdict(house, judge, likely):  # noqa: F811
    judge.says["lemons"], judge.takes_s = likely, 0.4

    async def run():
        async with house() as h:
            await hello(h)

            async def keeps_it(e):
                got.append((await e.calls("remember", text="They need four lemons."))["result"])
            got: list[dict] = []
            await h.somebody_says("Four lemons, please.", keeps_it)
            await soon(lambda: got)
            assert got[0]["ok"] is (likely == 90) and bool(memory().recall("lemons", kinds=("fact",))) is (likely == 90)
    asyncio.run(run())


def test_stop_is_done_whoever_it_was_said_to(house, judge):  # noqa: F811
    judge.says["down"], judge.takes_s = 5, 0.8

    async def run():
        async with house() as h:
            await hello(h)
            h.hub.live.talk.whom.others = True

            async def stops(e):
                done.append((await e.calls("stop"))["result"])
                assert h.hub.live.talk.whom.mine is None  # it did not wait
            done: list[dict] = []
            await h.somebody_says("Put that down.", stops)
            await soon(lambda: done)
            assert done[0]["ok"]
    asyncio.run(run())


def test_words_for_him_that_he_was_told_to_ignore_reach_him_after_all(house, judge):  # noqa: F811
    judge.says["big"] = 5
    words = "Did you see the big red ball, Teddy?"

    async def run():
        async with house() as h:
            await hello(h)
            await h.somebody_says(words, None, 2.5)  # the voice stays silent, as it was told to
            assert told(h, eleven.DOUBT) == 1
            h.eleven.answers.append(lambda e: e.speaks("I did."))
            await soon(lambda: said() == ["Hello.", "I did."])
            assert told(h, eleven.ONCE_MORE) == 1 and h.eleven.got[-1] == {"type": "user_message", "text": words}
    asyncio.run(run())
