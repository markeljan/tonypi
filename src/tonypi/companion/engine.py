"""The companion engine: Tony's senses run all the time and this decides what deserves attention.

Inputs (all passive, 24/7): every 20 ms mic chunk, the voice session's transcripts, tonyd state samples (IMU,
joints) and camera motion / cloud looks. Outputs go through `Effects` (the voice service implements it):

- wake the cloud voice session when someone starts talking and it stands out from the background (no wake word),
- judge every utterance (attention.judge) and tell the brain how sure it is that the words were for Tony,
- stop the body when a stop is meant for Tony or anything moves (deterministic, never a model), lift the stop latch
  when the owner asks for a movement again, pause when Tony is startled or held while a job starts,
- turn the head toward motion and people (orienting reflex), and tell the brain what it noticed (someone arrived,
  waved, picked Tony up), rate-limited so the brain is not flooded.
"""

from __future__ import annotations

import collections
import logging
import os
import time
from typing import Protocol

from tonypi.companion.attention import STOP_ANY, STOP_WORDS, Social, Verdict, is_question, judge
from tonypi.companion.hearing import Hearing
from tonypi.companion.sight import Motion, MotionDetector, Percept, bearing
from tonypi.companion.touch import HandlingDetector, TouchEvent

log = logging.getLogger("tonypi.companion")

ORIENT = os.environ.get("TONYPI_ORIENT", "1") == "1"  # turn the head toward motion / people
STARTLE = os.environ.get("TONYPI_STARTLE", "1") == "1"  # a sudden shout pauses a moving body
GESTURES = ("wav", "point", "beckon", "call")


class Effects(Protocol):
    def stop_body(self, why: str, latch: bool) -> None: ...
    def unlatch(self, why: str) -> None: ...
    def wake_voice(self, why: str) -> None: ...
    def voice_awake(self) -> bool: ...
    def notice(self, text: str) -> None: ...
    def attention(self, verdict: Verdict) -> None: ...
    def look_at(self, pan_deg: float) -> None: ...
    def body(self) -> dict: ...  # {"busy", "body_work", "latched", "head_pan"} (cached; must not block)


class CompanionEngine:
    def __init__(self, fx: Effects, clock=time.monotonic, orient: bool = ORIENT, startle: bool = STARTLE,
                 notice_gap_s: float = 12.0, same_notice_gap_s: float = 45.0, look_gap_s: float = 8.0) -> None:
        self.fx, self.clock = fx, clock
        self.orient, self.startle = orient, startle
        self.notice_gap_s, self.same_notice_gap_s, self.look_gap_s = notice_gap_s, same_notice_gap_s, look_gap_s
        self.hearing = Hearing(clock=clock)
        self.social = Social()
        self.touch = HandlingDetector(clock=clock)
        self.motion = MotionDetector()
        self.stop_in_utterance = False  # this utterance already stopped the body
        self.stop_t = -1e9
        self.last_notice_t = -1e9
        self.notices: dict[str, float] = {}
        self.last_look_t = -1e9
        self.last_orient_t = -1e9
        self.last_percept: Percept | None = None
        self.events: collections.deque[dict] = collections.deque(maxlen=100)  # for status / debugging

    # ---- helpers ---------------------------------------------------------------------------------------------

    def _event(self, what: str, **kw) -> None:
        self.events.append({"t": round(time.time(), 1), "event": what, **kw})
        log.info("companion: %s %s", what, kw or "")

    def _body(self) -> dict:
        try:
            return self.fx.body() or {}
        except Exception:
            return {}

    def body_active(self) -> bool:
        b = self._body()
        return bool(b.get("busy") or b.get("body_work"))

    def _stop(self, why: str, latch: bool = True) -> None:
        now = self.clock()
        if now - self.stop_t < 2.0:
            return
        self.stop_t = now
        self._event("stop", why=why, latch=latch)
        self.fx.stop_body(why, latch)

    def _notice(self, key: str, text: str, urgent: bool = False) -> bool:
        now = self.clock()
        if not urgent and (now - self.last_notice_t < self.notice_gap_s
                           or now - self.notices.get(key, -1e9) < self.same_notice_gap_s):
            return False
        self.last_notice_t, self.notices[key] = now, now
        self._event("notice", key=key, text=text)
        self.fx.notice(text)
        return True

    def _wake(self, why: str) -> None:
        if not self.fx.voice_awake():
            self._event("wake", why=why)
            self.fx.wake_voice(why)

    def _orient(self, pan: float) -> None:
        now = self.clock()
        b = self._body()
        if not self.orient or now - self.last_orient_t < 3.0 or b.get("busy") or b.get("latched"):
            return
        if abs(pan - float(b.get("head_pan") or 0.0)) < 8.0:
            return
        self.last_orient_t = now
        self.motion.reset()  # the next frame is from a new view
        self._event("orient", pan=round(pan))
        self.fx.look_at(pan)

    # ---- hearing ---------------------------------------------------------------------------------------------

    def recently_engaged(self, now: float | None = None) -> bool:
        """Someone is with Tony (conversation, facing him, touching him): any voice is worth listening to."""
        now = self.clock() if now is None else now
        s = self.social
        return max(s.addressed_t, s.tony_spoke_t, s.facing_t, s.gesture_t, s.handled_t, s.typed_t) > now - 30.0

    def on_mic(self, chunk: bytes, deaf: bool = False) -> list[str]:
        events = self.hearing.feed(chunk, deaf=deaf)
        for ev in events:
            if ev == "onset":
                # speech that stands out from habituated background, or anyone while someone is engaged with Tony
                if self.hearing.salient() or self.recently_engaged():
                    self._wake("someone started talking")
                else:
                    self._event("onset ignored", why="like the background talk")
            elif ev == "startle" and self.startle and self._body().get("busy"):
                self._stop("startled by a sudden loud sound", latch=False)
        return events

    def on_partial(self, text_so_far: str) -> None:
        """The utterance so far: a stop at its start stops a moving body at once (before the utterance ends)."""
        if not self.stop_in_utterance and STOP_WORDS.match(text_so_far or "") and self.body_active():
            self.stop_in_utterance = True
            self._stop(f"heard {text_so_far.strip()!r} while moving")

    def on_utterance(self, text: str, source: str = "mic", replayed_stop: bool = False) -> Verdict:
        """One finished utterance. source: mic (the voice session), local_asr, phone_mic, typed.
        replayed_stop: these words are the held mic replayed around a stop already handled (don't unlatch)."""
        now = self.clock()
        seg = self.hearing.last if source in ("mic", "local_asr") else None
        v = judge(text, self.social, now, source=source, loud_db=None if seg is None else seg.peak_db,
                  ambient_db=self.hearing.ambient_db)
        if v.stop:
            # moving: any stop stops (safety first). Idle: only one meant for Tony; a doubtful one goes to the brain
            # with the verdict, like any other words
            if not self.stop_in_utterance and (self.body_active() or v.addressed == "yes"):
                self._stop(f"heard {v.text!r} ({v.addressed})")
        elif (v.addressed == "yes" and source in ("mic", "local_asr", "typed") and not replayed_stop
              and not self.stop_in_utterance and not STOP_ANY.search(v.text) and self._body().get("latched")):
            self._event("unlatch", text=v.text)
            self.fx.unlatch(f"owner spoke to Tony: {v.text!r}")
        self.stop_in_utterance = False
        if v.addressed == "yes":
            self.social.addressed_t, self.social.ambient_since = now, None
            self.hearing.dishabituate()
        elif v.addressed == "no":
            if seg is not None:
                self.hearing.habituate(seg)
            if self.social.ambient_since is None:
                self.social.ambient_since = now
        if source == "typed":
            self.social.typed_t = now
        self._event("heard", text=v.text[:80], addressed=v.addressed, p=v.p, source=source)
        self.fx.attention(v)
        return v

    def on_tony_spoke(self, text: str) -> None:
        now = self.clock()
        self.social.tony_spoke_t = now
        if is_question(text):
            self.social.tony_asked_t = now

    # ---- touch -----------------------------------------------------------------------------------------------

    def on_body_state(self, st: dict, joints: dict | None = None) -> list[TouchEvent]:
        held = self.touch.handled and self.clock() - self.touch.handled_t < 3.0
        if st.get("busy") and held:
            self._stop("a move started while someone is holding me", latch=False)
        events = self.touch.feed(st, joints)
        for e in events:
            self.social.handled_t = e.t or self.clock()
            self._event("touch", kind=e.kind, parts=e.parts, detail=e.detail)
            if e.kind != "set_down":
                self._wake(f"touched: {e.kind}")
            self._notice(f"touch:{e.kind}", e.say(), urgent=e.kind == "lifted")
        return events

    # ---- sight -----------------------------------------------------------------------------------------------

    def on_frame(self, gray, head_moving: bool = False) -> str | None:
        """A small grayscale camera frame; returns why a cloud look is worth it now (None: not needed)."""
        m = self.motion.feed(gray, head_moving)
        if m is None:
            return None
        return self.on_motion(m)

    def on_motion(self, m: Motion) -> str | None:
        now = self.clock()
        if m.dark:
            self._notice("dark", "Everything went dark: someone may have covered my eyes, or the lights went off.")
            return None
        if m.fraction < 0.03:
            return None
        if m.fraction >= 0.06:
            self._orient(bearing(float(self._body().get("head_pan") or 0.0), m.cx))
        if now - self.last_look_t >= self.look_gap_s:
            self.last_look_t = now
            return f"something moved ({m.fraction:.0%} of the view)"
        return None

    def on_percept(self, p: Percept) -> None:
        now = self.clock()
        s = self.social
        prev_person_t = s.person_t
        self.last_percept = p
        if p.people:
            s.person_t = now
            if p.facing:
                s.facing_t = now
            g = p.gesture
            if any(k in g for k in GESTURES):
                s.gesture_t = now
            target = next((q for q in p.people if q.get("facing")), p.people[0])
            if "x" in target:
                self._orient(bearing(float(self._body().get("head_pan") or p.head_pan or 0.0), float(target["x"])))
        self._event("look", people=len(p.people), facing=p.facing, gesture=p.gesture, summary=p.summary[:80])
        if p.people and now - prev_person_t > 90.0:
            self._wake("someone arrived")
            self._notice("arrival", f"Someone is here: {p.summary}")
        elif s.gesture_t == now:
            self._wake("someone gestured")
            self._notice("gesture", f"Someone is {p.gesture} at me. {p.summary}")
        elif p.notable:
            self._notice(f"notable:{p.notable[:30]}", f"I noticed: {p.notable}")

    def status(self) -> dict:
        now = self.clock()
        s = self.social
        ago = (lambda t: None if t < -1e8 else round(now - t, 1))
        return {"engaged": self.recently_engaged(now), "speaking": self.hearing.speaking,
                "floor_rms": round(self.hearing.floor), "ambient_db": self.hearing.ambient_db,
                "ago_s": {"addressed": ago(s.addressed_t), "tony_spoke": ago(s.tony_spoke_t),
                          "person": ago(s.person_t), "facing": ago(s.facing_t), "handled": ago(s.handled_t)},
                "handled": self.touch.handled, "last_look": None if self.last_percept is None
                else self.last_percept.summary, "events": list(self.events)[-10:]}
