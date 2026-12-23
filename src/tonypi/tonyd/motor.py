"""What the servos are told: keyframes on an exact clock, controllers 50 times a second, and a stop that is a stop.

An LX servo carries out a timed move on its own, so not sending the next frame does not stop the current one (a stop
used to take as long as the frame lasted, 0.56 s on average). `halt` tells the servos themselves, from whatever thread
asks, and under one lock with every move, so nothing can follow it.

A joint that stays far from its target and comes no closer is caught on something, or its servo has stopped pushing. It
is let go for a moment and told again: the right arm of the one get-up that failed on the real Tony hung half way until
the end.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from tonypi.motion.library import Motion

IDS = tuple(range(1, 17))
FAR_COUNTS, LATE_S = 40, 0.1  # so far (10 degrees) from its target when it should be there: a frame was lost, so it is
CATCH_UP_MS = 1.2  # told again, to go there with about 200 degrees a second (this long for each count)
CAUGHT_COUNTS, CAUGHT_S = 62, 0.2  # this far off (15 degrees), this long after it should have arrived ...
CLOSER_COUNTS, CAUGHT_READINGS = 3, 3  # ... and no closer than at the reading before, so many times in a row: caught
LET_GO_S, LET_GO_TIMES, AGAIN_MS = 0.2, 2, 300  # it goes limp this long, at most so often in a job, then tries again


class Motor:
    def __init__(self, board, senses=None) -> None:
        self.board, self.senses = board, senses
        self.playing: str | None = None
        self.goals: dict[int, int] = {}  # where each joint was last told to go, motion space; empty = limp
        self._holding: dict[int, int] = {}  # what each servo itself still goes to or holds on to, raw counts
        self.transform: Callable[[dict[int, int]], dict[int, int]] = lambda targets: targets  # trim + soft limits
        self.tick: Callable[[], None] = lambda: None  # called at least 10 times a second while something plays
        self.caught: dict[int, int] = {}  # in this job: joint -> how often it was let go
        self.may_let_go: Callable[[int], bool] = lambda sid: True
        self.on_caught: Callable[[int, int, int], None] = lambda sid, at, goal: None
        self._due: dict[int, float] = {}  # when each joint should have arrived
        self._late: dict[int, tuple[float, int, int]] = {}  # last reading: when, how far off, stuck so often in a row
        self._loose: dict[int, float] = {}  # let go until then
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
            self._loose = {}

    def limp(self) -> None:
        """All torque off. Safe in any pose: nothing is carried, and the next move turns it back on."""
        with self._lock:
            self.board.torque(IDS, on=False)
            self.goals, self._holding, self._loose = {}, {}, {}

    def torque(self, ids, on: bool) -> None:
        """For some joints only: limp, or holding where they are now. Whatever they were told before is forgotten."""
        with self._lock:
            self.board.torque(ids, on=on)
            self.goals = {i: p for i, p in self.goals.items() if i not in ids}
            self._holding = {i: p for i, p in self._holding.items() if i not in ids}
            self._loose = {i: t for i, t in self._loose.items() if i not in ids}

    def _tell(self, ms: int, raw: dict[int, int], now: float) -> None:
        """Only what a servo does not hold on to already. It starts every timed move from where the joint is. Told the
        same again, a joint that hangs a little below its target under load would only hold on less firmly, and one that
        is still on its way would slow down: a pause after a fast swing once left an arm creeping. One that is let go
        hears its own a moment later."""
        at = self.senses.raw if self.senses is not None else {}
        known = {i: p for i, p in raw.items() if self._holding.get(i) == p and at.get(i) is not None}
        if news := {i: p for i, p in raw.items() if i not in known and i not in self._loose}:
            self.board.move(ms, news)
        for i, p in known.items():
            if (off := abs(at[i] - p)) > FAR_COUNTS and now > self._due.get(i, 0.0) + LATE_S and i not in self._loose:
                self.board.move(round(CATCH_UP_MS * off), {i: p})

    def send(self, ms: int, targets: dict[int, int]) -> bool:
        with self._lock:
            if self._halted.is_set():
                return False
            raw, now = self.transform(targets), time.monotonic()
            self._tell(ms, raw, now)
            due = now + ms / 1000
            self._due |= {i: due for i, p in raw.items() if self._holding.get(i) != p}
            self._holding |= raw
            self.goals = {**self.goals, **targets}
        return True

    def _free(self, now: float) -> None:
        """Let go of a joint that is caught, and tell it again a moment later."""
        with self._lock:
            if self._halted.is_set() or self.senses is None:
                return
            for i in [i for i, t in self._loose.items() if now >= t]:
                self._again(i, now)
            for i, goal in self._holding.items():
                at, t = self.senses.raw[i], self.senses.raw_t[i]
                before, was_off, n = self._late.get(i, (0.0, 0, 0))
                if i in self._loose or at is None or t == before:
                    continue
                off = abs(at - goal)
                stuck = off > max(CAUGHT_COUNTS, was_off - CLOSER_COUNTS) and t > self._due.get(i, now) + CAUGHT_S
                self._late[i] = t, off, n + 1 if stuck else 0
                if stuck and n + 1 >= CAUGHT_READINGS and self.caught.get(i, 0) < LET_GO_TIMES and self.may_let_go(i):
                    self.board.torque([i], on=False)
                    self._loose[i] = now + LET_GO_S
                    self.caught[i] = self.caught.get(i, 0) + 1
                    self.on_caught(i, at, goal)

    def _again(self, i: int, now: float) -> None:
        del self._loose[i]
        self.board.move(AGAIN_MS, {i: self._holding[i]})
        self._due[i] = now + AGAIN_MS / 1000

    def _wait(self, until: float) -> bool:
        while (left := until - time.monotonic()) > 0:
            if self._halted.wait(min(left, 0.1)):
                return False
            self.tick()
            self._free(time.monotonic())
        return not self._halted.is_set()

    def _begin(self, name: str | None) -> None:
        self.playing = name
        with self._lock:  # no joint stays limp behind the back of the next move
            for i in list(self._loose):
                self._again(i, time.monotonic())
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
