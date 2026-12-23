"""He talks with his hands: small gestures while he speaks, picked here without asking a model.

`begin` when a reply begins, `end` when somebody interrupts him; he stops by himself when he has said everything. Every
second or third longer reply gets gestures from its first words on, a long one in any case after a while, "Yes." never.
tonyd plays them by the way (`BodyClient.aside`): only when his body has nothing else to do and he stands free, never in
the way of a move that he is asked for. TONYPI_HANDS=0 turns this off.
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
FITTING = 0.7  # how often it is one that fits his words, where there is one
FITS = {part: set(words.split()) for part, words in {
    "open_both": "we us our all every everything everyone big whole world together welcome",
    "weigh": "or but maybe perhaps either though think wonder",
    "offer": "you your yours here please",
    "lean_in": "listen secret careful sorry sad afraid quiet close",
    "beat": "must always never very really first then because",
}.items()}  # parts of the gestures' names


class Hands:
    def __init__(self, body: BodyClient, left: Callable[[], float]) -> None:
        """left: how many seconds of speech are still to come, as far as anybody knows."""
        self.body, self.left = body, left
        self._quiet = 0  # replies since the last gesture
        self._last = ""
        self._words: set[str] = set()
        self._until = 0.0  # when the gesture that runs is over
        self._task: asyncio.Task | None = None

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

    def end(self) -> None:
        """He was interrupted: the arms come down."""
        if self._task:
            self._task.cancel()
        if time.monotonic() < self._until:
            self._task = asyncio.create_task(self._gesture("stand"))

    async def _talk(self, after_s: float) -> None:
        await asyncio.sleep(after_s)
        while (left := self.left()) > 0:
            took = await self._gesture() if left > ENOUGH_S else 0.0
            if took:
                self._quiet = 0
            await asyncio.sleep(took + random.uniform(*PAUSE_S) if took else AGAIN_S)

    def _pick(self) -> str:
        """Never the same one twice in a row."""
        names = [n for n in self.body.asides() if n != self._last]
        fitting = [n for n in names if any(part in n and self._words & words for part, words in FITS.items())]
        self._last = random.choice(fitting if fitting and random.random() < FITTING else names)
        return self._last

    async def _gesture(self, name: str = "") -> float:
        """Seconds that it takes; 0 = not now."""
        self._until = time.monotonic() + 3  # until tonyd says: the arms come down even if he is interrupted right now
        try:
            took = await asyncio.to_thread(lambda: self.body.aside(name or self._pick()))
        except (BodyError, OSError, IndexError):  # his body is busy or out of reach, or he knows no gestures
            took = 0.0
        self._until = 0.0 if name else time.monotonic() + took
        return took
