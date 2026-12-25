"""The part of the mind that is always on: it notices, keeps promises, learns from the day and sleeps on it.

Runs as one thread in the voice service. It writes what the body, the eyes and the house report on the event bus into the
memory, speaks a reminder when its time comes, and calls the observer when nobody is waiting for an answer.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from tonypi.brain import store
from tonypi.core import bus
from tonypi.mind import observer, when
from tonypi.mind.legacy import import_old
from tonypi.mind.memory import Memory, memory
from tonypi.mind.models import NoModel, ask

log = logging.getLogger(__name__)

# What is remembered from the event bus: topic -> (kind, weight). Weight 2 is worth a look by the observer on its own.
KEEP = {"felt": ("felt", 1), "moved": ("moved", 1), "fell": ("fell", 3), "recovered": ("felt", 2), "warn": ("felt", 2),
        "seen": ("seen", 1), "home": ("home", 1), "eval": ("learn", 2), "dreamed": ("learn", 3), "dreaming": ("learn", 1),
        "practised": ("learn", 2), "practising": ("learn", 2), "learned": ("learn", 3)}
TICK_S = 2
QUIET_S = 45  # after the last word: the conversation is over, read it
FULL = 6000  # unread characters: read them even in the middle of a conversation
READ_EVERY_S = 1800  # what happened without words
SLEEP_AFTER_S, OVERDUE_S = 18 * 3600, 30 * 3600  # since he last slept: at night, or whenever it is quiet
NIGHT = range(1, 6)
SLEEPY_S = 1800  # nobody has talked for this long
RETRY_S = 300  # after no model could be reached


def describe(topic: str, d: dict) -> str:
    """An event as a sentence."""
    if d.get("text"):
        return str(d["text"])
    move = str(d.get("move") or "").replace("_", " ")
    if topic == "moved" and move:
        if d.get("result") != "done":
            return f"{move}: {d.get('result') or 'failed'}. {d.get('error') or ''}".strip()
        facts = [f"{d['t_end'] - d['t_start']:.1f} s"] if d.get("t_end") and d.get("t_start") else []
        facts += [f"leaned up to {d['max_tilt_deg']:.0f} degrees"] if d.get("max_tilt_deg") else []
        facts += [f"turned {d['turn_deg']:.0f} degrees"] if abs(d.get("turn_deg") or 0) >= 5 else []
        facts += ["got up from the floor first"] if d.get("got_up_first") else []
        facts += ["fell on the way and got up"] if d.get("recoveries") else []
        return f"{move}: done" + (f" ({', '.join(facts)})" if facts else "")
    if topic == "fell":
        return f"Fell over during {move}" if move else "Fell over"
    if topic == "recovered":
        return f"Got up again after {d['tries']} tries" if d.get("tries", 1) > 1 else "Got up again"
    if topic == "dreamed" and d.get("name"):
        return f"Worked out a new move in a daydream: {d['name']} ({d.get('says') or 'no description'})"
    if topic == "dreaming" and d.get("state") == "over":  # somebody asked for it
        about, found = str(d.get("about") or "new moves").replace("_", " "), ", ".join(d.get("found") or [])
        return f"Through with a daydream about: {about}. " + (
            f"What I can do now, or do better than before: {found}" if found else
            "Nothing came of it that is new, or better than what I can do already")
    if topic == "practised" and d.get("name"):
        went = "it worked" if d.get("worked") else f"{d.get('why')}{', so I gave it up' if d.get('gone') else ''}"
        return f"Practised a dreamed move with my body: {d['name'].replace('_', ' ')}: {went}"
    if topic == "practising" and (d.get("state") == "over" or d.get("state") == "waits" and d["tried"]):
        return f"Practised with my body: {d['worked']} of {d['tried']} dreamed moves worked. " + (
            f"It is over because: {d['why']}" if d["state"] == "over" else
            f"{d['why']}. In about ten minutes I go on with what I dream up until then")
    return ""


class Mind(threading.Thread):
    """say(text, often) speaks and returns whether that is done. often: it comes again within the day."""

    def __init__(self, say: Callable[[str, bool], bool], mem: Memory | None = None, asker=ask) -> None:
        super().__init__(name="mind", daemon=True)
        self.say, self.mem, self.asker = say, mem or memory(), asker
        self.done = threading.Event()
        self.work: threading.Thread | None = None
        self.read_t = self.saved_t = time.time()
        self.not_before = 0.0  # no model call until then

    def run(self) -> None:
        try:
            import_old(self.mem)
        except Exception:  # an old file that cannot be read must not keep him from remembering; next start tries again
            log.exception("the old logs")
        with bus.subscribe(*KEEP, on_event=self.notice):
            while not self.done.wait(TICK_S):
                try:
                    self.step()
                except Exception:
                    log.exception("mind")

    def close(self) -> None:
        self.done.set()

    def notice(self, ev: bus.Event) -> None:
        kind, weight = KEEP[ev.topic.split(".")[0]]
        if text := describe(ev.topic, ev.data):
            if ev.topic == "moved" and ev.data.get("result") == "failed":
                weight = 2
            self.mem.event(kind, text, {k: v for k, v in ev.data.items() if k in ("job", "device", "score")}, weight,
                           ev.t or None, ev.topic if "." in ev.topic else ev.src)

    def step(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        self.remind(now)
        if now - self.saved_t > 60:
            self.saved_t = now
            self.mem.checkpoint()
        if now >= self.not_before and not (self.work and self.work.is_alive()):
            job = observer.sleep if self.sleepy(now) else observer.observe if self.curious(now) else None
            if job:
                self.work = threading.Thread(target=self.think, args=(job,), name=job.__name__, daemon=True)
                self.work.start()

    def remind(self, now: float) -> None:
        for p in self.mem.due(now):
            often = 0 < when.step(p["every"]) < 86400
            if not self.say(p["say"] or p["text"], often):
                if now - p["due"] < 3600:
                    continue  # nobody there: again in a moment
                if not often:
                    store.inbox_add(f"Reminder from {time.strftime('%H:%M', time.localtime(p['due']))}: {p['text']}")
            self.mem.kept(p, now)

    def curious(self, now: float) -> bool:
        n, chars, talk = self.mem.backlog()
        return bool(n) and (chars >= FULL or bool(talk) and now - talk >= QUIET_S or now - self.read_t >= READ_EVERY_S)

    def sleepy(self, now: float) -> bool:
        awake = now - float(self.mem.get("slept", "0"))
        if awake < SLEEP_AFTER_S or awake < OVERDUE_S and time.localtime(now).tm_hour not in NIGHT:
            return False
        n, _, _ = self.mem.backlog()
        talk = self.mem.events(("heard", "said"), n=1)
        return not n and bool(self.mem.events(n=1)) and (not talk or now - talk[-1]["t_last"] >= SLEEPY_S)

    def think(self, job: Callable) -> None:
        try:
            job(self.mem, self.asker)
            self.read_t = time.time()
        except NoModel as e:
            self.not_before = time.time() + RETRY_S
            log.warning("%s has to wait: %s", job.__name__, e)
        except Exception:
            self.not_before = time.time() + RETRY_S
            log.exception(job.__name__)
