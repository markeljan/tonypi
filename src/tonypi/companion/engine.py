"""The companion engine: Tony's senses run all the time and this decides what deserves attention.

Inputs (all passive, 24/7): every 20 ms mic chunk, the voice session's transcripts, what tonyd feels (touch) and
camera motion / cloud looks. Outputs go through `Effects` (the voice service implements it):

- wake the cloud voice session when someone starts talking and it stands out from the background (no wake word),
- judge every utterance (attention.judge), already while it is being said, and tell the voice when it doubts that the
  words were for Tony,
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

from tonypi.companion.attention import (FOR_OTHERS, IN_THE_ROOM, STOP_ANY, STOP_WORDS, WAIT_WORDS, Social, Verdict, called,
                                        commands, is_question, judge)
from tonypi.companion.hearing import Hearing
from tonypi.companion.sight import Motion, MotionDetector, Percept, bearing

log = logging.getLogger("tonypi.companion")

# Turn the head toward motion / people. Off: the neck gets stuck when it is turned one way too often (owner, 2026-12-22).
ORIENT = os.environ.get("TONYPI_ORIENT", "0") == "1"
STARTLE = os.environ.get("TONYPI_STARTLE", "1") == "1"  # a shout pauses a moving body
HELD_S = 0.5  # tonyd forgets that he is held the moment a move of his own starts
HANDLED_S = 120.0  # somebody who puts him into a pose has not finished before nobody has touched him for so long
WHIRRS_S = 0.5  # his motors can be heard until so long after they were last on
CONNECT_S = 1.2  # until then somebody reads along who was not needed before, or nobody will
LATE_S = 2.0  # words that are read so soon after a conversation were part of it
DOUBT_WORDS = 3  # an utterance is judged from this many words on, while it is still being said
EARLY_S = 6.0  # what the first words led to belongs to the utterance that ends within this time
SOUND_S = 5.0  # the words come at most so long after the sound
STILL_S = 120.0  # nothing has moved for so long since he saw somebody: one more look whether they are still there
GONE_S = 300.0  # somebody who was away for so long arrives, when a look in between showed nobody
LONG_GONE_S = 1800.0  # ... and when no look did: legs under a desk that have not moved for a while are no arrival
OTHERS_S = 600.0  # a television that was heard is taken to be on for so long
TALK_S = 30.0  # ... and people who talk to each other to go on for so long
SAME_S = 600.0  # the cat that lies there is no news for so long
NEVER = -1e9


class Effects(Protocol):
    def stop_body(self, why: str, latch: bool) -> None: ...
    def unlatch(self, why: str) -> None: ...
    def wake_voice(self, why: str) -> None: ...
    def voice_awake(self) -> bool: ...
    def notice(self, text: str, aside: bool = False) -> None: ...  # aside: only to know it, nothing to speak up about
    def attention(self, verdict: Verdict, early: bool = False) -> None: ...
    def look_at(self, pan_deg: float) -> None: ...
    def body(self) -> dict: ...  # {"busy", "body_work", "latched", "lying", "head_pan", "gets_up"} (cached; must not block)
    def reads_along(self) -> bool: ...  # are words known while they are being said?


class CompanionEngine:
    def __init__(self, fx: Effects, clock=time.monotonic, orient: bool = ORIENT, startle: bool = STARTLE,
                 notice_gap_s: float = 12.0, same_notice_gap_s: float = 45.0, look_gap_s: float = 8.0) -> None:
        self.fx, self.clock = fx, clock
        self.orient, self.startle = orient, startle
        self.notice_gap_s, self.same_notice_gap_s, self.look_gap_s = notice_gap_s, same_notice_gap_s, look_gap_s
        self.hearing = Hearing(clock=clock)
        self.social = Social()
        self.held_t = NEVER  # somebody had him in their hands
        self.whirrs_t = NEVER  # his motors were on
        self.unsure_t = NEVER  # something began to sound then: they, or somebody who talks
        self.sound_t = NEVER  # something sounded, and it was not they
        self.awake_t = NEVER  # the voice was on
        self.others_t = self.background_t = NEVER  # people talked, and not to him; the same, and it was a television
        self.others_before = NEVER, NEVER  # both, before the last utterance
        self.motion = MotionDetector()
        self.early_stop_t = NEVER  # the first words of an utterance stopped the body
        self.early_doubt_t = NEVER  # ... were probably not for him
        self.stop_t, self.stop_latched = NEVER, False
        self.utterance_t, self.utterance = NEVER, None  # the last one: when it was over, and how it sounded (a Segment)
        self.verdict: Verdict | None = None  # ... and whom it was for
        self.last_notice_t = NEVER
        self.notices: dict[str, float] = {}
        self.last_look_t = NEVER
        self.born_t = clock()  # whoever is here then has not arrived
        self.nobody_t = NEVER  # when a look last showed nobody
        self.asked_still = False  # he has looked whether they are still there
        self.last_orient_t = NEVER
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

    def _moving(self) -> bool:
        """He moves, or a pause without a latch (a shout, hands on him) ended it only just now: the word "stop" may come a
        moment after the shout."""
        return self.body_active() or (not self.stop_latched and self.clock() - self.stop_t < 3.0)

    def _stop(self, why: str, latch: bool = True) -> None:
        now = self.clock()
        if now - self.stop_t < 2.0 and (self.stop_latched or not latch):
            return
        self.stop_t, self.stop_latched = now, latch
        self._event("stop", why=why, latch=latch)
        self.fx.stop_body(why, latch)

    def _notice(self, key: str, text: str, urgent: bool = False, again_s: float = 0.0) -> bool:
        now = self.clock()
        if not urgent and (now - self.last_notice_t < self.notice_gap_s
                           or now - self.notices.get(key, NEVER) < (again_s or self.same_notice_gap_s)):
            return False
        self.last_notice_t, self.notices[key] = now, now
        aside = key != "gesture" and now - self.others_t < TALK_S  # people talk to each other: he does not greet into that
        self._event("notice", key=key, text=text, aside=aside)
        self.fx.notice(text, aside)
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

    def someone_near(self, within_s: float) -> bool:
        """Was anybody seen, heard talking to him or felt this recently?"""
        s = self.social
        return max(s.addressed_t, s.person_t, s.facing_t, s.gesture_t, s.handled_t, s.typed_t) > self.clock() - within_s

    def stirred(self, within_s: float) -> bool:
        """Did anybody do something this recently? Somebody asleep in front of his camera is only seen."""
        s = self.social
        return max(s.addressed_t, s.gesture_t, s.handled_t, s.typed_t) > self.clock() - within_s

    def handled(self) -> bool:
        """Has somebody just had their hands on him? Then he moves only when he is asked to: they may be putting him into a
        pose, and a gesture beside his answer undoes it."""
        return self.social.handled_t > self.clock() - HANDLED_S

    def on_mic(self, chunk: bytes, deaf: bool = False) -> list[str]:
        events, now = self.hearing.feed(chunk, deaf=deaf), self.clock()
        whirrs = now - self.whirrs_t < WHIRRS_S
        if self.fx.voice_awake():
            self.awake_t = now
        if self.hearing.speaking and not whirrs:
            self.sound_t = now
        for ev in events:
            if ev == "onset" and whirrs:
                self.unsure_t = now
            elif ev == "onset":
                self._somebody_talks()
            elif ev in ("startle", "shout") and self.startle:
                self._startled(shout=ev == "shout")
        if self.unsure_t > NEVER and self.fx.reads_along():
            self.unsure_t = NEVER  # if it is somebody, their words will tell (on_partial)
        elif self.unsure_t > NEVER and now - self.unsure_t > CONNECT_S:
            self.unsure_t = NEVER
            self._somebody_talks()
        return events

    def _somebody_talks(self) -> None:
        """Speech that stands out from habituated background, or anyone while someone is engaged with Tony, opens the voice."""
        if self.hearing.salient() or self.recently_engaged():
            self._wake("someone started talking")
        else:
            self.others_t = self.background_t = self.clock()
            self._event("onset ignored", why="like the background talk")

    def _startled(self, shout: bool) -> None:
        """A shout pauses a moving body at once. Any other sudden sound does so only while nobody reads along: it may be a
        "stop" that he would not hear. Getting up after a fall he goes on: half way up he would only fall again."""
        b = self._body()
        if (shout or not self.fx.reads_along()) and b.get("busy") and not b.get("gets_up"):
            self._stop(f"startled by a sudden loud sound ({self.hearing.held_db:.0f} dB)", latch=False)

    def on_partial(self, text_so_far: str) -> None:
        """The utterance so far: a stop at its start stops a moving body at once (before the utterance ends), and words
        that are probably not for Tony are doubted before the voice answers them."""
        if STOP_WORDS.match(text_so_far or "") or WAIT_WORDS.match(text_so_far or ""):
            if self._moving():
                self.early_stop_t = self.clock()
                self._stop(f"heard {text_so_far.strip()!r} while moving")
        elif self.clock() - self.early_doubt_t > EARLY_S and len((text_so_far or "").split()) >= DOUBT_WORDS:
            v = judge(text_so_far, self.social, self.clock(), ambient_db=self.hearing.ambient_db, so_far=True)
            if v.addressed != "yes" and v.against:
                self.early_doubt_t = self.clock()
                self.fx.attention(v, early=True)
        if self.clock() - self.awake_t > LATE_S and self._seems_for_him(text_so_far or ""):
            self._event("words", text=text_so_far[:80])  # his motors run, or did a moment ago
            self._wake("someone started talking")

    def talked_over(self, text: str) -> bool:
        """Somebody talks while Tony does: to him, as far as the first words tell? A single word does not interrupt him, so it
        may well be for somebody else."""
        self.social.tony_spoke_t = self.clock()  # he is at it
        return self._seems_for_him(text, "a single word")

    def _seems_for_him(self, text: str, *never_mind: str) -> bool:
        """As far as the first words tell. With a television on, that takes his name, a stop or a command."""
        now = self.clock()
        if now - self.background_t < OTHERS_S or now - self.others_t < TALK_S:
            return called(text) or commands(text)
        v = judge(text, self.social, now, ambient_db=self.hearing.ambient_db, so_far=True)
        return v.addressed == "yes" or set(v.against) <= {*never_mind}

    def on_utterance(self, text: str, source: str = "mic", replayed_stop: bool = False) -> Verdict:
        """One finished utterance. source: mic (the voice session), local_asr, phone_mic, typed.
        replayed_stop: these words are the held mic replayed around a stop already handled (don't unlatch)."""
        now = self.utterance_t = self.clock()
        self.others_before = self.others_t, self.background_t
        seg = self.hearing.last if source in ("mic", "local_asr") else None
        if seg is not None and now - seg.end > SOUND_S:  # said while he talked, when nobody measures how loud it is
            seg = None
        self.utterance = seg
        v = judge(text, self.social, now, source=source, loud_db=None if seg is None else seg.peak_db,
                  ambient_db=self.hearing.ambient_db)
        self.verdict = v
        stopped = now - self.early_stop_t < EARLY_S  # already, on its first words
        if v.stop:
            # moving: any stop stops (safety first). Idle: only one meant for Tony; a doubtful one goes to the brain
            # with the verdict, like any other words
            if not stopped and (self._moving() or v.addressed == "yes"):
                self._stop(f"heard {v.text!r} ({v.addressed})")
        elif (v.addressed == "yes" and source in ("mic", "local_asr", "typed") and not replayed_stop
              and not stopped and not STOP_ANY.search(v.text) and self._body().get("latched")):
            self._event("unlatch", text=v.text)
            self.fx.unlatch(f"owner spoke to Tony: {v.text!r}")
        self.early_stop_t = self.early_doubt_t = NEVER
        if v.addressed == "yes":
            self._was_for_him()
        elif v.addressed == "no":
            self.others_t = now
            if not any(why.startswith(IN_THE_ROOM) for why in v.against):  # those are as loud as his human, or his human
                self.background_t = now
                if seg is not None:
                    self.hearing.habituate(seg)
                if self.social.ambient_since is None:
                    self.social.ambient_since = now
        if source == "typed":
            self.social.typed_t = now
        self._event("heard", text=v.text[:80], addressed=v.addressed, p=v.p, source=source,
                    db=seg and round(seg.held_db))
        self.fx.attention(v)
        return v

    def on_answered(self) -> bool:
        """The voice answered the last utterance, or did what it asked for. It has heard the whole conversation and knows
        better than the cues of loudness and time, which else take a whole talk for background noise: whoever was once taken
        for it is so more easily the next time. But it also likes to answer what is said about him, so when the words
        themselves were for somebody else, its answer proves nothing. A stop latch stays where it is. True: it was for him."""
        if self.social.addressed_t < self.utterance_t:
            if self.verdict and any(why.startswith(FOR_OTHERS) for why in self.verdict.against):
                return False
            self.others_t, self.background_t = self.others_before
            self._was_for_him()
        return True

    def was_for_others(self) -> None:
        """A second opinion (voice/whom.py): the last utterance was said to somebody else, whatever the cues told. It changes
        nothing about a stop, only what interrupts him and whether he speaks up."""
        self.others_t = self.clock()
        self._event("for others")

    def _was_for_him(self) -> None:
        self.social.addressed_t, self.social.ambient_since = self.clock(), None
        if self.utterance is not None:
            self.social.voice_db = self.utterance.peak_db
        self.hearing.dishabituate()

    def on_tony_spoke(self, text: str) -> None:
        now = self.clock()
        self.social.tony_spoke_t = now
        if is_question(text):
            self.social.tony_asked_t = now

    # ---- touch -----------------------------------------------------------------------------------------------

    def on_felt(self, kind: str, text: str) -> bool:
        """tonyd felt somebody handle him (lifted, tilted, turned, limb_moved, set_down). True: the brain was told."""
        self.social.handled_t = self.clock()
        if kind != "set_down":
            self._wake(f"touched: {kind}")
        return self._notice(f"touch:{kind}", text, urgent=kind == "lifted")

    def on_body(self, busy: bool, held: bool, whirrs: bool = False) -> None:
        """What tonyd says, many times a second. No move starts while he is in somebody's hands. whirrs: his motors are on."""
        if whirrs:
            self.whirrs_t = self.clock()
        if held and not busy:
            self.held_t = self.clock()
        elif busy and self.clock() - self.held_t < HELD_S:
            self._stop("a move started while someone is holding me", latch=False)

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
            if not (b := self._body()).get("busy") and not b.get("lying"):  # else his face may be in the rug
                self._notice("dark", "Everything went dark: someone may have covered my eyes, or the lights went off.")
            return None
        if m.fraction < 0.03:
            if self.asked_still or not (self.last_percept and self.last_percept.people) or now - self.last_look_t < STILL_S:
                return None
            self.last_look_t, self.asked_still = now, True
            return "nothing has moved for a while: is somebody still there?"
        if m.fraction >= 0.06:
            self._orient(bearing(float(self._body().get("head_pan") or 0.0), m.cx))
        if now - self.last_look_t >= self.look_gap_s:
            self.last_look_t, self.asked_still = now, False
            return f"something moved ({m.fraction:.0%} of the view)"
        return None

    def on_percept(self, p: Percept) -> bool:
        """What a look saw. True: worth telling the brain, which has been done."""
        now = self.clock()
        s = self.social
        away_s = now - max(s.person_t, s.addressed_t, self.born_t)  # whoever talks to him is here already
        arrived = bool(p.people) and away_s > (GONE_S if self.nobody_t >= s.person_t else LONG_GONE_S)
        self.last_percept = p
        if not p.people:
            self.nobody_t = now
        else:
            s.person_t = now
            if p.facing:
                s.facing_t = now
            if p.gesture:
                s.gesture_t = now
            target = next((q for q in p.people if q.get("facing")), p.people[0])
            if "x" in target:
                self._orient(bearing(float(self._body().get("head_pan") or p.head_pan or 0.0), float(target["x"])))
        self._event("look", people=len(p.people), facing=p.facing, gesture=p.gesture, summary=p.summary[:80])
        if arrived:
            self._wake("someone arrived")
            return self._notice("arrival", f"Someone is here: {p.summary}")
        if s.gesture_t == now:
            self._wake("someone gestured")
            return self._notice("gesture", f"Someone is {p.gesture} at me. {p.summary}")
        return bool(p.notable) and self._notice(p.notable, f"I noticed: {p.notable}. {p.summary}", again_s=SAME_S)

    def status(self) -> dict:
        now = self.clock()
        s = self.social
        ago = (lambda t: None if t < -1e8 else round(now - t, 1))
        return {"engaged": self.recently_engaged(now), "speaking": self.hearing.speaking,
                "floor_rms": round(self.hearing.floor), "ambient_db": self.hearing.ambient_db,
                "ago_s": {"addressed": ago(s.addressed_t), "tony_spoke": ago(s.tony_spoke_t),
                          "person": ago(s.person_t), "facing": ago(s.facing_t), "handled": ago(s.handled_t)},
                "last_look": None if self.last_percept is None
                else self.last_percept.summary, "events": list(self.events)[-10:]}
