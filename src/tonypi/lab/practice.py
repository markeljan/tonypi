"""Practising: Tony does on his body what he has only dreamed so far.

A dream holds up in the simulator. Whether his servos and his carpet agree, only his body can say. When he is asked to
practise, every kind of thing he dreamed about gets its turn, first what keeps both his feet on the floor, later what lifts
one and the dances, last what has tipped him over before: beyond what his body has done already the move in the middle and,
if that worked, the farthest. Each goes the way of every self-made move: tried in the simulator from where he stands, the
gate, the preflight. The twin beside it learns from it what his body is like, and the library counts how it went. He gives a
move up when it has tipped him over twice, or when it does not hold up any more in the worlds he has come to know; the next
dreams start from what he has learned.

A round ends when the time is up, at a stop, when somebody picks him up or asks him for something else, when his battery
is low and after three falls. When he gets warm he rests in between.

"Keep trying new things until I stop you" is keep_on: ten minutes after a round comes the next one with what he has dreamed
meanwhile, once nobody has needed him for a minute. That ends at a stop, when he is sent to sleep, after six falls or when
those have carried him away from his place, and when the time is up: after eight hours at most, and at ten in the evening.
He never begins it by himself, and a restart ends it too. Events:

    practising  {"state": "begins", "moves": n}, {"state": "rests", "why"}, {"state": "over", "worked", "tried", "why"};
                after a round that is not the last {"state": "waits", "worked", "tried", "why"}, with the numbers of that round
    practised   {"name", "says", "worked", "why" not, "gone": he gives it up, "n", "of"}       after every move
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import closing

from tonypi.brain import live_dir, store
from tonypi.core import bus
from tonypi.core.files import kept

from .dream import EFFECTS, voice_busy, what_for
from .gate import UPRIGHT_DEG, Moved
from .library import Library

log = logging.getLogger(__name__)
MINUTES, MOST_MINUTES = 5.0, 30.0
LONGEST, LATE = 480.0, 22  # when he keeps on: minutes at most, and the hour at which he leaves everybody in peace
EVERY_S, QUIET_S, LOOKS_S = 600.0, 60.0, 5.0  # ... from one round to the next; nobody has needed him; how often he looks
LOW_MV = 11_100  # below this he keeps what is left for what he is asked to do
WARM_C, COOL_C = 62, 55  # in between he rests, with his motors off
TIPS_OVER = 2  # so many times before he gives a move up
FALLS, BREAKS = 3, 2  # so many end the round. A break: a move was ended by something else than a fall
MOST_FALLS, FAR_CM = 6, 30  # and so many falls all of it, or when getting up has taken him so far from where he began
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
        left = [m for m in moves if not m[1]["ok"]] if EFFECTS[kind].composed else moves[done + 1:]  # no dance is part of another
        tips = any(trials["failed"] for _, trials, _ in left)
        for farthest, (_, _, move) in enumerate([left[(len(left) - 1) // 2], left[-1]][:len(left)] if left else []):
            later = EFFECTS[kind].lifts or EFFECTS[kind].composed or bool(move.get("balance"))
            order.append((tips, farthest, later, move["limits"]["max_tilt_deg"], kind, move["name"]))
    return [(name, kind) for *_, kind, name in sorted(order)]


def _till_late() -> float:
    """Minutes until ten in the evening. Who asks later than nine is still up: then it is an hour."""
    now = time.localtime()
    return max(60.0, 60.0 * (LATE - now.tm_hour) - now.tm_min)


def _low(s: dict) -> bool:
    return (s["battery_mv"] or 0) < LOW_MV


class Practice(threading.Thread):
    """One round, beside whatever else the lab does. keep_on: and then one after the other."""

    def __init__(self, lab, minutes: float | None = None, keep_on: bool = False) -> None:
        super().__init__(name="practice", daemon=True)
        most = min(LONGEST, _till_late()) if keep_on else MOST_MINUTES
        self.lab, self.keep_on = lab, keep_on
        self.minutes = min(most, max(0.5, float(minutes or (most if keep_on else MINUTES))))
        self.todo, self.began, self.until = plan(lab.library), time.time(), time.monotonic() + 60 * self.minutes
        self.worked = self.tried = self.falls = 0
        self.fell = self.breaks = 0  # in this round
        self.before = 0, 0  # how many had worked and how many he had tried when it began
        self.told_to_stop, self.away = False, self._state()["tether"]["away_cm"]
        self.wanted, self.waits = threading.Event(), threading.Event()  # somebody else wants the body; he leaves it alone
        self.asked = threading.Event()  # for the next round, now

    def give_way(self) -> None:
        """Leave the body alone after the move that is running, and wait for that."""
        self.wanted.set()
        self.waits.wait(20)
        if not self.keep_on:
            self.join(1)

    def again(self, asked: Practice) -> None:
        """Somebody asks for it while he waits for dreams: the next round begins now."""
        if asked.keep_on:
            self.minutes, self.until = asked.minutes, asked.until
        self.asked.set()

    def run(self) -> None:
        over = None
        with closing(bus.subscribe("stopped", on_event=self._stopped)):
            why = self._round() if self.todo else "I have tried them all"
            while self.keep_on and (over := self._waits_for_dreams(why)) is None:
                why = self._round()
        why = over or why
        bus.publish("practising", {"state": "over", "worked": self.worked, "tried": self.tried, "why": why})
        log.info("practised: %d of %d worked (%s)", self.worked, self.tried, why)
        self.waits.set()

    def _stopped(self, ev) -> None:
        """Between two rounds nothing is there to stop, and the latch is off again as soon as somebody talks to him."""
        self.told_to_stop |= bool(ev.data.get("latched"))

    def _round(self) -> str:
        """Everything on the list, one after the other. Returns why it is over."""
        self.fell, self.breaks, went = 0, 0, {}
        self.before = self.worked, self.tried
        bus.publish("practising", {"state": "begins", "moves": len(self.todo)})
        try:
            for n, (name, kind) in enumerate(self.todo, 1):
                if not went.get(kind, True):
                    continue  # the one in the middle did not work, so the farthest will not
                if against := self.against() or self._rest():
                    return against
                went[kind] = self._try(name, n)
        except (RuntimeError, OSError, ValueError) as e:  # tonyd, the lab or the preflight says no
            return str(e)
        return "I have tried them all"

    def _waits_for_dreams(self, why: str) -> str | None:
        """Until it is time for what he has dreamed meanwhile. Returns what ends it for good instead. why: the last round
        is over."""
        begins = time.monotonic() + EVERY_S
        while True:
            try:
                s = self._state()
            except (OSError, RuntimeError):  # his body program begins anew
                s = None
            if over := self.ends(s):
                return over
            if not self.waits.is_set():
                self.waits.set()
                bus.publish("practising", {"state": "waits", "worked": self.worked - self.before[0],
                                           "tried": self.tried - self.before[1], "why": why})
            now, mind = time.monotonic(), store.autonomy_state()
            if (s is None or self.wanted.is_set() or s["busy"] or s["held"] or _low(s)
                    or max(mind["paused_until"], mind["body_paused_until"]) > time.time()):
                self.wanted.clear()
                begins = max(begins, now + QUIET_S)
            elif self.asked.is_set() or now > begins and not voice_busy():
                self.asked.clear()
                begins = now + QUIET_S  # then he looks again, if there is nothing new
                if todo := plan(self.lab.library):
                    self.todo = todo
                    self.waits.clear()
                    if not self.wanted.is_set():
                        return None
                    self.waits.set()  # somebody was faster
            time.sleep(0.2)
            self.asked.wait(LOOKS_S)

    def ends(self, s: dict | None) -> str | None:
        """What ends it for good, also when he keeps on. s: how he is, if his body answers."""
        if time.monotonic() > self.until:
            return "The time is up"
        if s is None:
            return None
        mind = store.autonomy_state()
        return ("I was told to stop" if s["stop_latched"] or self.told_to_stop or (
                    mind["stop_at"] > self.began and mind["dream_mode"] == "off") else
                "I was sent to sleep" if kept(live_dir() / "asleep.json", {}).get("since", 0) > self.began else
                "I have fallen too often" if self.falls >= MOST_FALLS else
                "My falls have carried me away from my place" if s["tether"]["away_cm"] > self.away + FAR_CM else None)

    def against(self) -> str | None:
        """What speaks against going on. Being warm does not: he rests."""
        s = self._state()
        return self.ends(s) or (
            "Somebody is holding me" if s["held"] else
            "I am asked for something else" if s["busy"] or self.wanted.is_set() else
            "Something keeps interrupting me" if self.breaks >= BREAKS else
            "I have fallen often enough" if self.fell >= FALLS else
            "My battery is low" if _low(s) else None)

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
                if got["body"]["ok"] and n < len(self.todo):
                    self.lab.robot.stay()  # the next one begins with bent knees too
                job, end = got["body"]["job"]["id"], time.monotonic() + LEARNS_S
                while (left := end - time.monotonic()) > 0 and (ev := twin.get(left)) and ev.data.get("job") != job:
                    pass
        worked, row = got["executed"] and got["body"]["ok"], self.lab.library.get(name)
        gone = not worked and (not got["executed"] or row["trials"]["failed"] >= TIPS_OVER)
        if gone:
            self.lab.library.delete(name)
        fell = got["executed"] and not worked
        self.tried, self.worked, self.falls, self.fell = self.tried + 1, self.worked + worked, self.falls + fell, self.fell + fell
        bus.publish("practised", {
            "name": name, "says": row["move"]["description"], "worked": worked, "gone": gone, "n": n, "of": len(self.todo),
            "why": None if worked else "it tipped me over" if got["executed"] else "it does not work in my head any more"})
        return worked
