"""The head's own thread. Asking returns at once; `motion/neck.py` then walks there in small steps, each one checked
with the camera, because the neck reports nothing back and its pan servo breaks when it is driven far one way.

The pan servo failed on 2026-12-09 and runs to its end stop on any pulse. Until it is replaced pan stays off and
channel 2 never gets a pulse: TONYPI_PAN=1 turns it on again.

`epoch` counts everything that overrules a movement in progress: a newer request or a stop. Whatever the head is doing
belongs to one epoch, and no pulse leaves after that epoch has passed or while the stop latch is on. Whoever asked to
hear how a look ended (`done`) always does, also when it was overruled before it began.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

from tonypi.hal.proto import PwmCmd
from tonypi.motion.neck import CENTRE_US, CHANNEL, US_PER_DEG, Look, Neck

log = logging.getLogger(__name__)
AXIS = {ch: axis for axis, ch in CHANNEL.items()}
GESTURES = {"look_left": (30, None), "look_right": (-30, None), "look_up": (None, 22), "look_down": (None, -32),
            "look_center": (0, 0), "nod": "tilt", "shake_head": "pan"}  # (pan, tilt) to look at, or the axis to swing
SAYS = {"look_left": "turn head left", "look_right": "turn head right", "look_up": "tilt head up",
        "look_down": "tilt head down", "look_center": "head straight", "nod": "nod yes", "shake_head": "shake head no"}


AT_END_DEG = 3.0  # asked to look further when it is this close to the end of its range, the head does not move any more


class HeadBusy(ValueError):
    """Overruled by a stop or a newer head command."""


class Head:
    def __init__(self, board, eye: Callable = lambda: None, attitude: Callable = lambda t: None,
                 state_file: Path | None = None, pan: bool | None = None) -> None:
        self.board = board
        self.pan_ok = os.environ.get("TONYPI_PAN") == "1" if pan is None else pan
        self.epoch = self._running = 0
        self.revision = 0  # counts the pulses sent; a picture carries the one it was taken under
        self.settled_at = 0.0
        self.blocked = False  # the stop latch
        self.stuck: str | None = None
        self.running = True
        self.on_stuck: Callable[[str], None] = lambda why: None
        self._cond = threading.Condition()  # sending and overruling only; never held while anything moves
        self._todo: tuple | None = None  # (epoch, fn(cancelled) -> Look, done)
        self._never: list[Callable[[Look], None]] = []  # the `done` of what was overruled before it began
        self._sent = {axis: self._asked_before(axis) for axis in CHANNEL}
        self.goal = dict(self._sent)
        self.neck = Neck(self._send, eye, pan=self.pan_ok, body=attitude, at=(self._sent["pan"], self._sent["tilt"]),
                         state_file=state_file)
        self._thread = threading.Thread(target=self._loop, name="neck", daemon=True)
        self._thread.start()

    def _asked_before(self, axis: str) -> float:
        """Where the board last sent this servo (it remembers across our restarts)."""
        try:
            pulse = self.board.pwm_read(CHANNEL[axis], PwmCmd.READ_POSITION)
        except Exception:
            pulse = None
        return 0.0 if not pulse else (pulse - CENTRE_US[axis]) / US_PER_DEG

    # ---- the wire ---------------------------------------------------------------------------------------------------

    def _send(self, ms: int, pulses: dict[int, int]) -> None:
        with self._cond:
            if self.blocked or self.epoch != self._running:
                for ch in pulses:
                    self.neck.command[AXIS[ch]] = self._sent[AXIS[ch]]  # it was not carried out
                raise HeadBusy("cancelled by stop or a newer head command")
            self.board.head(ms, pulses)
            self._sent |= {AXIS[ch]: (p - CENTRE_US[AXIS[ch]]) / US_PER_DEG for ch, p in pulses.items()}
            self.revision += 1
            self.settled_at = time.monotonic() + ms / 1000 + 0.1

    def close(self) -> None:
        self.running = False
        self.overrule(blocked=True)
        self._thread.join(1)

    def _loop(self) -> None:
        while self.running:
            with self._cond:
                self._cond.wait_for(lambda: self._todo or self._never or not self.running, 1.0)
                todo, self._todo = self._todo, None
                never, self._never = self._never, []
                if todo is None and not self.blocked and (pan := self.neck.easier()) is not None:
                    todo = (self.epoch, self.neck.rest, None)  # nothing asked: a head that stayed far to one side comes back
                    self.goal = self.goal | {"pan": pan}  # else the next look up would turn it aside again
                if todo is not None:
                    self._running = todo[0]
            for done in never:
                self._tell(done, "overruled by a stop or a newer head command")
            if todo is None:
                continue
            epoch, fn, done = todo
            try:
                look = fn(lambda: self.epoch != epoch)
            except HeadBusy as e:
                look = str(e)
            except Exception as e:
                log.exception("neck")
                look = f"{type(e).__name__}: {e}"
            self._tell(done, look)
            why = "; ".join(f"{k}: {v}" for k, v in self.neck.locked.items())
            if why and why != self.stuck:
                self.on_stuck(why)
            self.stuck = why or None

    def _tell(self, done: Callable[[Look], None] | None, look: Look | str) -> None:
        if done is None:
            return
        try:
            done(Look(pan=self.neck.angle["pan"], tilt=self.neck.angle["tilt"], why=look) if isinstance(look, str) else look)
        except Exception:
            log.exception("telling how a look ended")

    # ---- asking -----------------------------------------------------------------------------------------------------

    def _start(self, fn: Callable[[Callable[[], bool]], object], asked_at: int | None = None,
               done: Callable[[Look], None] | None = None) -> int:
        """Hand `fn(cancelled)` to the neck thread; it overrules whatever runs. asked_at: the epoch when this was
        asked for; refused when something else came in between."""
        with self._cond:
            if self.blocked:
                raise HeadBusy("stop latch: head motion refused")
            if asked_at is not None and asked_at != self.epoch:
                raise HeadBusy("cancelled before start by stop or a newer command")
            self._drop()
            self._todo = (self.epoch, fn, done)
            return self.epoch

    def _drop(self) -> None:
        """Under `_cond`: a new epoch. What was asked but has not begun never will."""
        self.epoch += 1
        if self._todo is not None and self._todo[2] is not None:
            self._never.append(self._todo[2])
        self._todo = None
        self._cond.notify_all()

    def aim(self, pan: float | None = None, tilt: float | None = None, ms: int = 400,
            done: Callable[[Look], None] | None = None, stays: bool = False) -> dict:
        """Look there; None leaves an axis alone. Returns the angles it is going to (within the neck's range). `done`
        gets the outcome: where the camera says it ended, and how far the body has to turn for the rest. stays: somebody
        asked him to look to that side, so he does for a minute. A glance is over after 8 s."""
        if not all(math.isfinite(float(v)) for v in (pan or 0, tilt or 0, ms)):
            raise ValueError("head angles/duration must be finite")
        if pan and not self.pan_ok:
            raise ValueError("my neck cannot turn: the pan servo is off (TONYPI_PAN). Turn the body instead")
        asked = {"pan": self.goal["pan"] if pan is None else float(pan), "tilt": self.goal["tilt"] if tilt is None else float(tilt)}
        ms = max(100, min(3000, int(ms)))
        stays = stays and pan is not None
        self._start(lambda cancelled: self.neck.aim(asked["pan"], asked["tilt"], ms, cancelled, stays), done=done)
        self.goal = {k: min(self.neck.range[k][1], max(self.neck.range[k][0], v)) for k, v in asked.items()}
        return dict(self.goal)

    def explore(self, side: str, done: Callable[[Look], None] | None = None) -> None:
        """Find out how far the neck goes to that side, "left" or "right" (`Neck.reach`): about 15 s, then he looks ahead
        again and `state()["range_deg"]` says it. Only when somebody asks for it. A stop or a newer look ends it, and
        then he knows no more than before."""
        if side not in ("left", "right"):
            raise ValueError("explore: left or right")
        if not self.pan_ok:
            raise ValueError("my neck cannot turn: the pan servo is off (TONYPI_PAN)")
        self._start(lambda cancelled: self.neck.reach(1 if side == "left" else -1, cancelled), done=done)
        self.goal = self.goal | {"pan": 0.0}

    def free(self, done: Callable[[Look], None] | None = None) -> None:
        """His human has looked at the neck and says that it may move again (`Neck.free`)."""
        self._start(self.neck.free, done=done)
        self.goal = {"pan": 0.0, "tilt": 0.0}

    def gesture(self, name: str, asked_at: int | None = None, done: Callable[[Look], None] | None = None) -> str | None:
        """look_left, nod, ... Returns at once: None, or what whoever asked should know."""
        what, note = GESTURES[name], None
        if what == "pan" or (what != "tilt" and what[0]):
            if not self.pan_ok:
                raise ValueError("my neck cannot turn: the pan servo is off (TONYPI_PAN)")
        if isinstance(what, str):
            self._start(lambda cancelled: self.neck.swing(what, cancelled=cancelled), asked_at, done)
        else:
            pan, was = what[0], self.neck.angle["pan"]
            goal = self.aim(*what, done=done, stays=True)["pan"]
            if pan and abs(goal - was) < AT_END_DEG:
                note = "my neck goes no further that way; to see more there I have to turn" if abs(goal) < abs(pan) else (
                    f"my head is there already, {abs(goal):.0f} degrees aside")
        return note

    def through(self, positions: list[tuple[float, float]], at_each: Callable[[int], None], asked_at: int | None = None) -> None:
        """Visit positions one by one (blocking), call at_each(k) at each, then go back. HeadBusy when overruled."""
        back, over, failed = dict(self.neck.angle), threading.Event(), []

        def walk(cancelled) -> None:
            try:
                for k, (pan, tilt) in enumerate(positions):
                    look = self.neck.aim(pan, tilt, 350, cancelled)
                    if cancelled():
                        raise HeadBusy("cancelled by stop or a newer head command")
                    if not look.ok:
                        raise ValueError(f"the head did not get to pan {pan:.0f}, tilt {tilt:.0f}: {look.why}")
                    at_each(k)
                self.neck.aim(back["pan"], back["tilt"], 350, cancelled)
            except Exception as e:
                failed.append(e)
            finally:
                over.set()

        epoch = self._start(walk, asked_at)
        while not over.wait(0.05):
            if self.epoch != epoch and self._running != epoch:  # overruled before it started
                raise HeadBusy("cancelled by stop or a newer head command")
        if failed:
            raise failed[0]

    def overrule(self, blocked: bool | None = None) -> None:
        """A stop: whatever the head was doing ends here. blocked: set or lift the stop latch."""
        with self._cond:
            if blocked is not None:
                self.blocked = blocked
            self._drop()

    def state(self) -> dict:
        s = self.neck.state()
        return {**s, "goal_deg": {k: round(v, 1) for k, v in self.goal.items()}, "head_pose_known": self.revision > 0,
                "head_revision": self.revision, "head_moving": s["moving"] or time.monotonic() < self.settled_at,
                "head_settled_at": self.settled_at, "pan_ok": self.pan_ok}
