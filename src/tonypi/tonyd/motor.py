"""What the servos are told: keyframes on an exact clock, controllers 50 times a second, and a stop that is a stop.

An LX servo carries out a timed move on its own, so not sending the next frame does not stop the current one (a stop
used to take as long as the frame lasted, 0.56 s on average). `halt` tells the servos themselves, from whatever thread
asks, and under one lock with every move, so nothing can follow it.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from tonypi.motion.library import Motion, move_ms

IDS = tuple(range(1, 17))
FAR_COUNTS = 40  # a joint this far (10 degrees) from what it was told is told again: a frame was lost, or it is blocked


class Motor:
    def __init__(self, board, senses=None) -> None:
        self.board, self.senses = board, senses
        self.playing: str | None = None
        self.goals: dict[int, int] = {}  # where each joint was last told to go, motion space; empty = limp
        self._holding: dict[int, int] = {}  # what each servo itself still goes to or holds on to, raw counts
        self.transform: Callable[[dict[int, int]], dict[int, int]] = lambda targets: targets  # trim + soft limits
        self.tick: Callable[[], None] = lambda: None  # called at least 10 times a second while something plays
        self._halted = threading.Event()
        self._lock = threading.Lock()  # a move and a halt never cross

    def ready(self) -> None:
        """Forget the last halt: the next job may move."""
        self._halted.clear()

    @property
    def halted(self) -> bool:
        return self._halted.is_set()

    def halt(self, freeze: bool = True) -> None:
        """No more moves until ready(). freeze: the servos stop where they are, within about 10 ms; without it they
        finish the frame they are in (a newer move is about to take over)."""
        self._halted.set()
        with self._lock:
            if freeze and self.goals:
                self.board.stop(IDS)
                self._holding = {}

    def limp(self) -> None:
        """All torque off. Safe in any pose: nothing is carried, and the next move turns it back on."""
        with self._lock:
            self.board.torque(IDS, on=False)
            self.goals, self._holding = {}, {}

    def torque(self, ids, on: bool) -> None:
        """For some joints only: limp, or holding where they are now. Whatever they were told before is forgotten."""
        with self._lock:
            self.board.torque(ids, on=on)
            self.goals = {i: p for i, p in self.goals.items() if i not in ids}
            self._holding = {i: p for i, p in self._holding.items() if i not in ids}

    def _news(self, raw: dict[int, int]) -> dict[int, int]:
        """The targets that a servo does not hold on to already."""
        at = self.senses.raw if self.senses is not None else {}
        return {i: p for i, p in raw.items()
                if self._holding.get(i) != p or at.get(i) is None or abs(at[i] - p) > FAR_COUNTS}

    def send(self, ms: int, targets: dict[int, int]) -> bool:
        with self._lock:
            if self._halted.is_set():
                return False
            raw = self.transform(targets)
            if news := self._news(raw):
                self.board.move(move_ms(ms), news)
            self._holding |= raw
            self.goals = {**self.goals, **targets}
        return True

    def _wait(self, until: float) -> bool:
        while (left := until - time.monotonic()) > 0:
            if self._halted.wait(min(left, 0.1)):
                return False
            self.tick()
        return not self._halted.is_set()

    def _begin(self, name: str | None) -> None:
        self.playing = name
        if self.senses is not None:
            self.senses.moving = name is not None

    def play(self, motion: Motion, speed: float = 1.0) -> bool:
        """Blocking. False if it was halted."""
        self._begin(motion.name)
        due = time.monotonic()
        try:
            for frame in motion.frames:
                ms = max(20, int(frame.ms / speed))
                if not self.send(ms, {i: p for i, p in frame.pos.items() if i in IDS}):
                    return False
                due += ms / 1000
                if not self._wait(due):
                    return False
            return True
        finally:
            self._begin(None)

    def control(self, name: str, step: Callable[[float], dict[int, int] | None], hz: float = 20.0) -> bool:
        """Closed loop: step(dt) gives the next targets (servo id -> counts), or None when it is done. One frame for all
        16 servos takes 14 ms on their bus, so 50 Hz is about as fast as it goes."""
        self._begin(name)
        now = due = time.monotonic()
        dt = 1 / hz
        try:
            while (targets := step(dt)) is not None:
                if not self.send(round(1000 / hz), targets):
                    return False
                due = max(due + 1 / hz, now)
                if not self._wait(due):
                    return False
                dt, now = time.monotonic() - now, time.monotonic()
            return True
        finally:
            self._begin(None)
