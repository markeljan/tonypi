"""He talks with his hands: small gestures while he speaks, picked here without asking a model, and the ones with a
meaning that he puts into his own words as a sign (`show`): "👋 Goodnight." waves, "🤷 Nobody knows." shrugs.

`begin` when a reply begins, `end` when somebody interrupts him; he stops by himself when he has said everything. Every
second or third longer reply gets small gestures from its first words on, a long one in any case after a while, "Yes."
never. tonyd plays them all by the way (`BodyClient.aside`): only when his body has nothing else to do and he stands free,
never in the way of a move that he is asked for. TONYPI_HANDS=0 turns this off.
"""

from __future__ import annotations

import asyncio
import os
import random
import re
import time
from collections.abc import Callable

from tonypi.core.client import BodyClient, BodyError

ON = os.environ.get("TONYPI_HANDS", "1") == "1"
CHANCE = (0.2, 0.5, 1.0)  # that a reply gets gestures at once: right after one that did, the next one, the one after that
FIRST_S, LATER_S = 0.4, 5.0  # the first gesture comes this long after his first word; in a reply without luck
ENOUGH_S = 1.3  # with less than this still to say he does not begin another one
PAUSE_S = 0.4, 2.2  # between two gestures
AGAIN_S = 0.4  # not now, or hardly anything left to say as far as anybody knows: look again
NOD_S = 1.0  # his head nods beside whatever else he does
FITTING = 0.7  # how often it is one that fits his words, where there is one
FITS = {part: set(words.split()) for part, words in {
    "open_both": "we us our all every everything everyone big whole world together welcome",
    "weigh": "or but maybe perhaps either though think wonder",
    "offer": "you your yours here please",
    "lean_in": "listen secret careful sorry sad afraid quiet close",
    "beat": "must always never very really first then because",
}.items()}  # parts of the gestures' names
SIGNS = {  # what he writes in front of a sentence, when to, and the moves it stands for
    "👋": ("hello, goodbye, goodnight", "wave_right", "wave_left"),
    "💛": ("you are sorry, touched or fond of somebody", "hand_on_heart_left", "hand_on_heart_right"),
    "👏": ("good news, well done", "clap"),
    "🤷": ("nobody knows", "shrug"),
    "🤔": ("you think it over", "think_left", "think_right"),
    "✋": ("no, wait, careful", "stop_hand_left", "stop_hand_right"),
    "😤": ("hands on your hips: you are not impressed", "hands_on_hips"),
    "👍": ("yes, you nod", "nod"),
    "🫡": ("an order, taken seriously", "salute_right", "salute_left"),
    "🤗": ("a hug", "hug"),
    "🤦": ("something silly was done", "facepalm"),
    "🤝": ("you meet somebody new", "shake_hands"),
    "👈": ("you show where a thing is, on your left", "point_left"),
    "👉": ("you show where a thing is, on your right", "point_right"),
}


def about_signs() -> str:
    """For the prompt of a voice that leaves signs out of what it says."""
    signs = "; ".join(f"{sign} {when}" for sign, (when, *_) in SIGNS.items())
    return f"""# Your arms

They talk too. Put a sign in front of a sentence and they do it while you say it: {signs}. Like this: "👋 Goodnight."
"💛 I'm sorry." "🤷 Nobody knows." "✋ No. Not tonight."

The sign is for your arms only. Nobody hears or sees it, and you do not talk about it. It goes in front of the first
sentence that you say anyway: never add a sentence to have a sign. Use one whenever it fits, but one in an answer at most,
not the same one twice in a row, and none for a plain fact. A move that you are asked for is `act`.""" if ON else ""


class Hands:
    def __init__(self, body: BodyClient, left: Callable[[], float], still: Callable[[], bool] = lambda: False) -> None:
        """left: how many seconds of speech are still to come, as far as anybody knows. still: his arms have to be, and his
        head. Somebody has just had their hands on him, and a gesture would undo what they did; or he looks for his way, and a
        nod is something else to look at, a hand in the picture something in his way."""
        self.body, self.left, self.has_to_be_still = body, left, still
        self.still = False  # he films: whatever his arms do shakes the picture
        self._quiet = 0  # replies since the last gesture
        self._last = ""
        self._words: set[str] = set()
        self._until = 0.0  # when the gesture that runs is over
        self._task: asyncio.Task | None = None
        self._chosen: asyncio.Task | None = None

    def begin(self, text: str = "") -> None:
        """He begins to say something. text: his words, as many as are known by now."""
        if not ON:
            return
        if self._task:
            self._task.cancel()
        self._words = set(re.findall(r"[a-z]+", text.lower()))
        lucky = random.random() < CHANCE[min(self._quiet, len(CHANCE) - 1)]
        self._quiet += 1
        self._task = asyncio.create_task(self._talk(FIRST_S if lucky else LATER_S))

    def show(self, sign: str, in_s: float = 0.0) -> None:
        """What a sign in his words stands for, when he gets there. The small gestures wait until it is over."""
        if ON and (not self._chosen or self._chosen.done()):
            self._chosen = asyncio.create_task(self._show(random.choice(SIGNS[sign][1:]), in_s))

    @property
    def moving(self) -> bool:
        """They are to be heard: his arms move, or did a moment ago."""
        return time.monotonic() < self._until + 0.3

    def end(self) -> None:
        """He was interrupted: the arms come down."""
        for task in (self._task, self._chosen):
            if task:
                task.cancel()
        if time.monotonic() < self._until:
            self._task = asyncio.create_task(self._gesture("stand"))

    async def _talk(self, after_s: float) -> None:
        await asyncio.sleep(after_s)
        while (left := self.left()) > 0:
            free = not self._chosen or self._chosen.done()
            took = await self._gesture() if free and left > ENOUGH_S else 0.0
            if took:
                self._quiet = 0
            await asyncio.sleep(took + random.uniform(*PAUSE_S) if took else AGAIN_S)

    async def _show(self, move: str, in_s: float) -> None:
        await asyncio.sleep(in_s)
        for _ in range(4):  # a small one may still be going on
            if took := await self._gesture(move):
                self._last, self._quiet = move, 0
                await asyncio.sleep(took + PAUSE_S[0])
                return
            await asyncio.sleep(AGAIN_S)

    def _pick(self) -> str:
        """Never the same one twice in a row."""
        names = [n for n in self.body.asides() if n != self._last]
        fitting = [n for n in names if any(part in n and self._words & words for part, words in FITS.items())]
        self._last = random.choice(fitting if fitting and random.random() < FITTING else names)
        return self._last

    async def _gesture(self, name: str = "") -> float:
        """Seconds that it takes; 0 = not now."""
        if self.still or self.has_to_be_still():
            return 0.0
        before, self._until = self._until, time.monotonic() + 3  # until tonyd says: he may be interrupted right now
        try:
            took = await asyncio.to_thread(lambda: self._play(name or self._pick()))
        except (BodyError, OSError, IndexError):  # his body is busy or out of reach, or he knows no gestures
            self._until = before
            return 0.0
        self._until = 0.0 if name == "stand" else time.monotonic() + took
        return took

    def _play(self, name: str) -> float:
        if name == "nod":
            self.body.act(name)
            return NOD_S
        return self.body.aside(name)
