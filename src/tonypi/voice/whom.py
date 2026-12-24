"""Who was that said to? A second opinion, formed while people are still talking.

He hears the whole room: his human on the phone, guests, a television. With the cues of the companion engine
(companion/attention.py) and the model that talks he answered 40 of 100 sentences that were said to somebody else. A stronger
model, asked nothing but this, told 86 of 92 such sentences apart, none of which it had ever seen, and took none of the 46
that were for him away from him (2026-12-24, docs/MIND.md).

It takes 0.6 s, and he answers sooner. So it is asked from the fifth word on, and once more when the sentence is over. Whoever
talks with him never waits for it: when it says no a moment too late, he falls silent. Only after something that was said to
somebody else does his answer wait, for 1.2 s at most.

"Stop" is never its business, and whoever calls him by his name needs nobody's opinion. Without it (nobody is signed in, the
plan is used up, it is slow) he goes by the engine's cues alone.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass

from tonypi.companion.attention import FINISHED, STOP_ANY, called
from tonypi.companion.engine import TALK_S
from tonypi.mind import models, soul
from tonypi.voice.audio import NEVER
from tonypi.voice.talk import part_of

log = logging.getLogger("tonypi.voice.whom")

OTHERS = 20  # of 100: what is less likely than this to be for him was said to somebody else
SURE = 50  # when he waits and the beginning of the sentence is as likely as this, he need not wait for the rest
FIRST_WORDS, MORE_WORDS = 5, 4  # a sentence is judged from so many words on, and again when so many have come on top
WAIT_S = 1.2  # so long his answer waits at most
LATE_S = 2.5  # so long after he had the words a verdict still silences him
SLOW_S, START_S = 5, 15  # without an answer for so long, or so long after its start, there is no second opinion any more
AGAIN_S = 60  # ... until it is tried again
READ_S = 1  # so long after he had the words the second pair of ears may still be reading them
MANY = 150  # questions: each costs a little more than the last, so then a fresh one takes over
RECENT = 12  # ... and is told so many lines of what was said before
WAITING = 3  # sentences: when people talk faster than anybody can judge, the oldest is left out


@dataclass(eq=False)
class Line:
    """What somebody says until they pause at the end of a sentence."""
    text: str = ""
    before: str = ""  # ... and before a pause in the middle of it
    whole: bool = False
    asked: int = 0  # with how many of its words ...
    judged: int = 0  # ... and with how many there is an answer
    told: bool | None = None  # before he had it he was told that it is not for him (False), or then that it is
    so_far: int = 100  # how likely its beginning is for him, 0 to 100 ...
    score: int | None = None  # ... and the whole
    turns: bool = False  # to him, right after one for somebody else, and that is certain

    @property
    def words(self) -> int:
        return len(self.text.split())


def sure(text: str) -> bool:
    """His name and the stop words need no opinion."""
    return bool(called(text) or STOP_ANY.search(text))


def meant(turn: Sequence[Line]) -> bool | None:
    """Was one of these lines for him? None: nobody knows, or not yet."""
    scores = [line.score for line in turn if line.whole]
    if any(n is not None and n >= OTHERS for n in scores):
        return True
    return None if None in scores or not scores else False


class Whom:
    """For one conversation. `mine`: may he answer what he has heard last? None: not before that is known."""

    def __init__(self, talk) -> None:
        self.talk = talk
        self.judge: models.Open | None = None
        self.tried_t = NEVER
        self.record: collections.deque[str] = collections.deque(maxlen=RECENT)
        self.new: list[str] = []  # what the judge has not been told yet
        self.lines: list[Line] = []  # since he last had something to answer
        self.waiting: list[Line] = []  # to be asked about as soon as the judge has time
        self.asking = False
        self.others = False  # was the last sentence for somebody else?
        self.mine: bool | None = True
        self.turn: list[Line] = []  # what he answers now
        self.turn_text, self.turn_t = "", NEVER

    async def open(self) -> None:
        """Nobody waits for this, and without a judge everything goes on as if there were no such thing."""
        r, self.tried_t = models.pick("whom"), time.monotonic()
        if r is None or r.via != "claude":
            return
        judge = models.Open(r, soul.role("whom"))
        try:
            if not self.record:
                self.record.extend(self.talk.brain.lately_said())
                self.others = time.monotonic() - self.talk.hub.engine.others_t < TALK_S
            await judge.start()
            self.judge, self.new = judge, list(self.record)
        except Exception as e:
            models.health.failed(r, str(e))
            log.warning("nobody tells whom people talk to: %s", e)
        finally:
            if self.judge is not judge:
                judge.close()

    def close(self) -> None:
        judge, self.judge = self.judge, None
        if judge:
            judge.close()

    def note(self, line: str) -> None:
        """For the record: "Teddy: ..." is what he says or does, "Heard: ..." what needs no opinion."""
        self.record.append(line)
        if self.judge:
            self.new.append(line)

    # ---- what is said ----------------------------------------------------------------------------------------------

    def reads(self, text: str, paused: bool) -> None:
        """What somebody has said so far. `paused`: more comes as a new text."""
        if not self.judge or not re.search(r"\w", text) or (
                time.monotonic() - self.turn_t < READ_S and part_of(text, self.turn_text)):  # he has had these words
            return
        if not self.lines or self.lines[-1].whole:
            self.lines = [*self.lines[-9:], Line()]
        line = self.lines[-1]
        line.text = f"{line.before} {text}".strip()
        if paused:
            line.before, line.whole = line.text, bool(FINISHED.search(text))
        self._look_at(line)

    def doubted(self) -> None:
        """The cues of the engine have just made him doubt what is being said."""
        if self.lines and not self.lines[-1].whole:
            self.lines[-1].told = False

    def heard(self, text: str) -> None:
        """He has these words now and will answer them."""
        lines, self.lines = [line for line in self.lines if part_of(line.text, text)], []
        self.mine, self.turn, self.turn_text, self.turn_t = None, lines, text, time.monotonic()
        words, read = text.split(), sum(line.words for line in lines if line.whole)
        if self.judge and read < 0.7 * len(words):  # he knows sooner than the second pair of ears that it is over
            if not lines or lines[-1].whole:
                lines.append(Line())
            lines[-1].text, lines[-1].whole = " ".join(words[read:]), True
            self._look_at(lines[-1])
        if not self.judge and self.turn_t - self.tried_t > AGAIN_S:
            self.talk.go(self.open())
        if self.mine is None:
            self._decide()
        if self.mine is None:
            self.talk.go(self._wait(lines))

    def leave(self) -> None:
        """What he says from now on answers something that nobody said to anybody: what he feels, or what was written to him."""
        if self.mine is None:
            self._be(True)
        self.mine, self.turn = True, []

    # ---- whom it is for --------------------------------------------------------------------------------------------

    def _look_at(self, line: Line) -> None:
        if for_him := sure(line.text):
            self.waiting = [x for x in self.waiting if x is not line]
            self._tell(line, True)
        if for_him and line.whole:
            self.note(f"Heard: {line.text}")
            self._known(line, 100)
        elif line.whole and line.asked == line.words:  # no word has come on top, so what it was asked was about all of it
            if line.judged == line.words:
                log.info("for him: %d of 100, known after 0.00 s", line.so_far)
                self.note(f"Heard: {line.text}")
                self._known(line, line.so_far)
        elif not for_him and (line.whole or line.words >= max(FIRST_WORDS, line.asked + MORE_WORDS)):
            if line not in self.waiting:
                self.waiting.append(line)
            if len(self.waiting) > WAITING:
                left_out = self.waiting.pop(0)
                self.note(f"Heard: {left_out.text}")
                left_out.whole = False
            if not self.asking:
                self.asking = True
                self.talk.go(self._ask())

    async def _ask(self) -> None:
        try:
            while self.judge and self.waiting:
                line = self.waiting.pop(0)
                text, whole, line.asked = line.text, line.whole, line.words
                question, self.new = "\n".join([*self.new, f"Heard: {text}" + ("" if whole else " ...")]), []
                if whole:
                    self.record.append(f"Heard: {text}")
                t0 = time.monotonic()
                answer = re.search(r"\d+", await self.judge.ask(question, SLOW_S if self.judge.asked else START_S))
                took, n = time.monotonic() - t0, int(answer[0]) if answer else 100
                models.health.ok(self.judge.route, took)
                line.so_far, line.judged = n, line.asked
                over = whole or line.whole and line.asked == line.words
                log.info("for him: %d of 100%s, known after %.2f s", n, "" if over else " so far", took)
                if line.score is not None or not over and sure(line.text):
                    continue  # he was called by his name meanwhile
                if over:
                    if not whole:
                        self.note(f"Heard: {line.text}")
                    self._known(line, n)
                elif line not in self.turn:
                    self._tell(line, n >= OTHERS)
                elif self.mine is None and n >= SURE:
                    self._be(True)
                if self.judge and self.judge.asked >= MANY and not self.waiting:
                    self.close()
                    await self.open()
        except Exception as e:
            why = str(e) or type(e).__name__
            log.warning("nobody tells whom people talk to any more: %s", why)
            if self.judge:
                models.health.failed(self.judge.route, why)
            self.close()
            self.waiting.clear()
            if self.mine is None:
                self._be(True)
        finally:
            self.asking = False

    def _known(self, line: Line, n: int) -> None:
        line.turns = self.others and line.judged > 0 and n >= SURE
        line.score, self.others = n, n < OTHERS
        if line in self.turn:
            self._decide()
        else:
            self._tell(line, n >= OTHERS)

    def _tell(self, line: Line, mine: bool) -> None:
        """He is told before he has the words, if they are not for him, or are after all: a sentence can end with his name."""
        if line in self.lines and line.told is not mine and not (mine and line.told is None) and self.talk.doubt(not mine):
            line.told = mine

    def _decide(self) -> None:
        """One sentence that is for him makes it his turn, whatever else was said. Told a doubt, or used to it that people talk
        to each other, he may keep silent all the same (3 of 57 times, 2026-12-24)."""
        mine, in_doubt = meant(self.turn), any(line.told is not None for line in self.turn)
        if mine:
            self._be(True)
            if in_doubt or any(line.turns for line in self.turn):
                self.talk.after_all()
        elif mine is False:
            self._be(False)
        elif not (self.judge and (self.others or in_doubt)) or any(
                line.judged and line.so_far >= SURE for line in self.turn):
            self._be(True)  # as far as anybody can tell

    def _be(self, mine: bool) -> None:
        if self.mine is None or self.mine and not mine and time.monotonic() - self.turn_t < LATE_S:
            self.mine = mine
            self.talk.whose(mine)

    async def _wait(self, turn: list[Line]) -> None:
        await asyncio.sleep(WAIT_S)
        if self.turn is turn and self.mine is None:
            log.info("nobody has told in time whom that was for")
            self._be(all(line.so_far >= OTHERS for line in turn))
