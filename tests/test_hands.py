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
        self.busy, self.takes_s, self.until = False, takes_s, 0.0

    def asides(self) -> list[str]:
        return GESTURES

    def aside(self, move: str) -> float:
        if self.busy:
            raise BodyError("not now: my body is busy")
        self.did.append(move)
        self.until = time.monotonic() + self.takes_s
        return self.takes_s


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(hands, "ON", True)
    for name, value in (("CHANCE", (1.0,)), ("FIRST_S", 0.02), ("LATER_S", 0.2), ("ENOUGH_S", 0.03),
                        ("PAUSE_S", (0.01, 0.02)), ("AGAIN_S", 0.02)):
        monkeypatch.setattr(hands, name, value)


def talk(seconds: float, body: Body | None = None, text: str = "", cut_after: float | None = None) -> list[str]:
    """What his hands do while he says something that takes so long."""
    body = body or Body()

    async def run() -> None:
        end = time.monotonic() + seconds
        h = Hands(body, lambda: end - time.monotonic())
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


def test_turned_off_he_keeps_still(monkeypatch):
    monkeypatch.setattr(hands, "ON", False)
    assert talk(0.2) == []
