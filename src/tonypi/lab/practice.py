"""Practising: Tony does on his body what he has only dreamed so far.

A dream holds up in the simulator. Whether his servos and his carpet agree, only his body can say. When he is asked to
practise, every kind of thing he dreamed about gets its turn, first what keeps both his feet on the floor, last what has
tipped him over before: beyond what his body has done already the move in the middle and, if that worked, the farthest.
Each goes the way of every self-made move: tried in the simulator from where he stands, the gate, the preflight. The twin
beside it learns from it what his body is like, and the library counts how it went. He gives a move up when it has tipped
him over twice, or when it does not hold up any more in the worlds he has come to know; the next dreams start from what
he has learned.

A round ends when the time is up, at a stop, when somebody picks him up or asks him for something else, when his battery
is low and after three falls. When he gets warm he rests in between. Events:

    practising  {"state": "begins", "moves": n}, {"state": "rests", "why"}, {"state": "over", "worked", "tried", "why"}
    practised   {"name", "says", "worked", "why" not, "gone": he gives it up, "n", "of"}       after every move
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import closing

from tonypi.core import bus

from .dream import EFFECTS, what_for
from .gate import UPRIGHT_DEG, Moved
from .library import Library

log = logging.getLogger(__name__)
MINUTES, MOST_MINUTES = 5.0, 30.0
LOW_MV = 11_100  # below this he keeps what is left for what he is asked to do
WARM_C, COOL_C = 62, 55  # in between he rests, with his motors off
TIPS_OVER = 2  # so many times before he gives a move up
FALLS, BREAKS = 3, 2  # so many end the round. A break: a move was ended by something else than a fall
LEARNS_S = 6.0  # the twin may need so long after a move to learn from it


def plan(library: Library) -> list[tuple[str, str]]:
    """(move, kind) in the order to try them: the middle ones of all kinds, then the farthest. Dreams that take him
    somewhere stay out: his steered walks do that better, and nobody reckons where a dream carries him."""
    kinds: dict[str, list] = {}
    for row in [library.get(r["name"]) for r in library.own()]:
        move = row["move"]
        if (what := what_for(move)) and not move["limits"]["locomotion"]:
            kinds.setdefault(what[0], []).append((what[1], row["trials"], move))
    order = []
    for kind, moves in kinds.items():
        moves.sort(key=lambda m: m[0])
        done = max((i for i, (_, trials, _) in enumerate(moves) if trials["ok"]), default=-1)
        left = moves[done + 1:]
        tips = any(trials["failed"] for _, trials, _ in left)
        for farthest, (_, _, move) in enumerate([left[(len(left) - 1) // 2], left[-1]][:len(left)] if left else []):
            lifts = EFFECTS[kind].lifts or bool(move.get("balance"))
            order.append((tips, farthest, lifts, move["limits"]["max_tilt_deg"], kind, move["name"]))
    return [(name, kind) for *_, kind, name in sorted(order)]


class Practice(threading.Thread):
    """One round, beside whatever else the lab does."""

    def __init__(self, lab, minutes: float = MINUTES) -> None:
        super().__init__(name="practice", daemon=True)
        self.lab, self.minutes, self.todo = lab, min(MOST_MINUTES, max(0.5, float(minutes))), plan(lab.library)
        self.until = time.monotonic() + 60 * self.minutes
        self.worked = self.tried = self.falls = self.breaks = 0
        self.wanted = threading.Event()  # somebody else wants the body

    def give_way(self) -> None:
        """End after the move that is running, and wait for that."""
        self.wanted.set()
        self.join(20)

    def run(self) -> None:
        bus.publish("practising", {"state": "begins", "moves": len(self.todo)})
        why, went = "I have tried them all", {}
        try:
            for n, (name, kind) in enumerate(self.todo, 1):
                if not went.get(kind, True):
                    continue  # the one in the middle did not work, so the farthest will not
                if against := self.against() or self._rest():
                    why = against
                    break
                went[kind] = self._try(name, n)
        except (RuntimeError, OSError, ValueError) as e:  # tonyd, the lab or the preflight says no
            why = str(e)
        bus.publish("practising", {"state": "over", "worked": self.worked, "tried": self.tried, "why": why})
        log.info("practised: %d of %d worked (%s)", self.worked, self.tried, why)

    def against(self) -> str | None:
        """What speaks against going on. Being warm does not: he rests."""
        s = self._state()
        return ("I was told to stop" if s["stop_latched"] else
                "Somebody is holding me" if s["held"] else
                "I am asked for something else" if s["busy"] or self.wanted.is_set() else
                "Something keeps interrupting me" if self.breaks >= BREAKS else
                "I have fallen often enough" if self.falls >= FALLS else
                "My battery is low" if (s["battery_mv"] or 0) < LOW_MV else
                "The time is up" if time.monotonic() > self.until else None)

    def _state(self) -> dict:
        """How he is, once a get-up that he began by himself is over."""
        while True:
            s = self.lab.robot.state(fresh=True)
            if not s["busy"] or (s["job"] or {}).get("label") != "reflex":
                return s
            time.sleep(0.2)

    def _stand(self) -> None:
        self.lab.robot.act("ready", label="practice")  # from the floor too

    def _rest(self) -> str | None:
        """Until he is cool enough, and on his feet. Returns what ended the round meanwhile."""
        warmest = lambda: (self._state()["hottest"] or [0, "", 0])[2] or 0  # noqa: E731
        if (warm := warmest()) >= WARM_C:
            bus.publish("practising", {"state": "rests", "why": f"my warmest joint has {warm} degrees"})
            while warmest() > COOL_C:
                if against := self.against():
                    return against
                self.wanted.wait(5)
        on_his_feet = lambda s: not s["lying"] and (s["tilt_deg"] or 0) <= UPRIGHT_DEG  # noqa: E731
        if not on_his_feet(self._state()):  # or he is just falling
            self._stand()
            if not on_his_feet(self._state()):
                return "I cannot get up"
        return None

    def _try(self, name: str, n: int) -> bool | None:
        """One move, and whether he can do it. None: something else ended it, which says nothing about the move."""
        with closing(bus.subscribe("compared")) as twin:
            try:
                got = self.lab.run_move(name)
                if not got["executed"]:  # perhaps only because of the way he stands
                    self._stand()
                    got = self.lab.run_move(name)
            except Moved:  # somebody keeps moving him
                self.breaks += 1
                return None
            if got["executed"]:
                if got["body"]["broken_off"]:
                    self.breaks += 1
                    return None
                if got["body"]["ok"]:
                    self.lab.robot.stay()  # the next one begins with bent knees too
                job, end = got["body"]["job"]["id"], time.monotonic() + LEARNS_S
                while (left := end - time.monotonic()) > 0 and (ev := twin.get(left)) and ev.data.get("job") != job:
                    pass
        worked, row = got["executed"] and got["body"]["ok"], self.lab.library.get(name)
        gone = not worked and (not got["executed"] or row["trials"]["failed"] >= TIPS_OVER)
        if gone:
            self.lab.library.delete(name)
        self.tried, self.worked, self.falls = self.tried + 1, self.worked + worked, self.falls + (got["executed"] and not worked)
        bus.publish("practised", {
            "name": name, "says": row["move"]["description"], "worked": worked, "gone": gone, "n": n, "of": len(self.todo),
            "why": None if worked else "it tipped me over" if got["executed"] else "it does not work in my head any more"})
        return worked
