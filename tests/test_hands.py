"""He talks with his hands: when they move, when they do not, and that they come down when he is interrupted."""

import asyncio
import random
import time

import pytest

from tonypi.core.client import BodyError
from tonypi.voice import hands
from tonypi.voice.hands import Hands

GESTURES = ["talk_open_both", "talk_weigh", "talk_offer_left"]


class Body:
    def __init__(self, takes_s: float = 0.05) -> None:
        self.did: list[str] = []
        self.at: list[float] = []  # when he was asked to
        self.busy, self.takes_s, self.until = False, takes_s, 0.0

    def asides(self) -> list[str]:
        return GESTURES

    def aside(self, move: str) -> float:
        self.at.append(time.monotonic())
        if self.busy or time.monotonic() < self.until and move != "stand":
            raise BodyError("not now: my body is busy")
        self.did.append(move)
        self.until = time.monotonic() + self.takes_s
        return self.takes_s

    def act(self, move: str) -> None:
        self.did.append(move)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(hands, "ON", True)
    for name, value in (("CHANCE", (1.0,)), ("FIRST_S", 0.02), ("LATER_S", 0.2), ("ENOUGH_S", 0.03),
                        ("PAUSE_S", (0.01, 0.02)), ("AGAIN_S", 0.02), ("NOD_S", 0.05)):
        monkeypatch.setattr(hands, name, value)


def talk(seconds: float, body: Body | None = None, text: str = "", cut_after: float | None = None,
         show: tuple = (), posed: bool = False) -> list[str]:
    """What his hands do while he says something that takes so long. show: the gesture in his words, and how soon. posed:
    somebody has had their hands on him."""
    body = body or Body()

    async def run() -> None:
        end = time.monotonic() + seconds
        h = Hands(body, lambda: end - time.monotonic(), lambda: posed)
        if show:
            h.show(*show)
        h.begin(text)
        if cut_after is not None:
            await asyncio.sleep(cut_after)
            h.end()
        await asyncio.sleep(max(0.0, end - time.monotonic()) + 0.15)
        assert h._task is None or h._task.done()

    asyncio.run(run())
    return body.did


def test_a_long_reply_has_gestures_and_never_the_same_twice_in_a_row():
    did = talk(0.5)
    assert 3 <= len(did) <= 8 and all(a != b for a, b in zip(did, did[1:]))


def test_a_short_answer_has_none():
    assert talk(0.04) == []


def test_without_luck_only_a_long_reply_has_them_and_only_later(monkeypatch):
    monkeypatch.setattr(hands, "CHANCE", (0.0,))
    assert talk(0.15) == [] and talk(0.5)


def test_every_second_or_third_reply_begins_with_them(monkeypatch):
    chance = hands.CHANCE
    monkeypatch.undo()
    assert chance == (1.0,) and hands.CHANCE[-1] == 1.0  # his real habits, only quicker
    monkeypatch.setattr(hands, "ON", True)
    monkeypatch.setattr(hands, "FIRST_S", 0.0)
    body, with_gestures = Body(takes_s=0.001), []

    async def run() -> None:
        h = Hands(body, lambda: 9.0)
        for _ in range(90):
            before = len(body.did)
            h.begin("a reply")
            await asyncio.sleep(0.01)
            with_gestures.append(len(body.did) > before)
        h.end()

    random.seed(1)
    asyncio.run(run())
    assert 90 / 3 < sum(with_gestures) < 90 / 1.8 and "0000" not in "".join(str(int(w)) for w in with_gestures)


def test_they_fit_his_words(monkeypatch):
    monkeypatch.setattr(hands, "FITTING", 1.0)
    assert talk(0.06, text="Welcome, everyone!") == ["talk_open_both"]
    assert talk(0.06, text="Hmm. Maybe, or maybe not.") == ["talk_weigh"]
    assert talk(0.06, text="This is for you.") == ["talk_offer_left"]


def test_a_busy_body_is_left_alone_and_asked_again_later():
    body = Body()
    body.busy = True
    assert talk(0.1, body) == []
    body.busy = False
    assert talk(0.1, body)


def test_interrupted_his_arms_come_down():
    did = talk(0.5, Body(takes_s=0.3), cut_after=0.1)
    assert len(did) == 2 and did[1] == "stand"


def test_interrupted_between_two_gestures_he_does_nothing_more(monkeypatch):
    monkeypatch.setattr(hands, "PAUSE_S", (0.3, 0.3))
    assert len(talk(0.5, cut_after=0.2)) == 1


def test_the_gesture_in_his_words_comes_when_he_gets_there_and_the_small_ones_after_it():
    body, t0 = Body(takes_s=0.15), time.monotonic()
    did = talk(0.6, body, show=("👋", 0.2))
    assert did[0].startswith("wave_") and set(did[1:]) <= set(GESTURES) and len(did) > 1
    assert 0.2 < body.at[0] - t0 < 0.3 and body.at[1] - body.at[0] > 0.15  # not even asked for before
    assert talk(0.05, Body(takes_s=0.2), show=("🤷",)) == ["shrug"]  # also with one word
    did = talk(0.2, show=("👍",))
    assert did[0] == "nod" and did[1] in GESTURES


def test_interrupted_the_arm_he_waves_with_comes_down():
    assert talk(0.4, Body(takes_s=0.3), cut_after=0.1, show=("🤷",)) == ["shrug", "stand"]
    assert talk(0.4, cut_after=0.1, show=("👋", 0.2)) == []  # he did not get that far


def test_a_gesture_in_his_words_is_no_reason_to_break_off_a_move():
    body = Body()
    body.busy = True
    assert talk(0.2, body, show=("🤷",)) == []


def test_a_pose_that_somebody_gave_him_is_left_alone():
    assert talk(0.3, show=("👋",), posed=True) == []


def test_turned_off_he_keeps_still(monkeypatch):
    monkeypatch.setattr(hands, "ON", False)
    assert talk(0.2, show=("👋",)) == []
