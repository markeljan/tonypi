"""tonypi-voice: his ears, his mouth, and the life of his mind.

One process owns the USB microphone and loudspeaker (audio.py). There is no wake word: the companion engine
(tonypi.companion, docs/COMPANION.md) follows every 20 ms of sound, the camera and the body all the time and wakes a live
voice when somebody talks. live.py picks that voice and holds the deep brain. The mind (tonypi.mind.loop) remembers,
reminds and sleeps on the day in a thread of its own. While no cloud voice can be had, and only when local models are
allowed (tonypi.local_models: "fallback"), on-device speech recognition and Piper stand in.

Socket /run/tonypi/voice.sock, JSON lines ({"op", "rid"?, ...} -> {"ok", "rid", ...}):
  {"op":"say","text":"..."}                          speak unprompted. "spoken": false = not yet; an error = he can't
  {"op":"text","text":"...","source":"typed"}        a typed request (phone bridge: phone_mic)
  {"op":"volume","to":"softer"}                      or louder, whisper, normal; or "percent":30 (50 is normal); or neither
  {"op":"status"} / {"op":"models"} / {"op":"tasks"} / {"op":"ping"}
  {"op":"inject","wav":"/path.wav"}                  tests: play a WAV into the mic as if somebody said it
  {"op":"record","seconds":5,"path":"/path.wav"}     debugging: record the mic (as the voice hears it) to a WAV
"Stop" never depends on a model: the engine stops tonyd itself, with a latch, when a stop is meant for him or anything
moves.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import math
import os
import queue
import re
import threading
import time
import wave
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

import numpy as np

from tonypi import local_models, switch
from tonypi.brain import live_dir, store
from tonypi.companion import CompanionEngine
from tonypi.companion.attention import (
    FINISHED,
    SENTENCE,
    STOP_ANY,
    STOP_WORDS,
    WAIT_WORDS,
    Verdict,
    called,
)
from tonypi.companion.engine import EARLY_S
from tonypi.companion.sight import look
from tonypi.core import bus
from tonypi.core.client import LabClient
from tonypi.core.feed import BodyFeed, BodyState, Eye
from tonypi.core.files import keep, kept
from tonypi.core.paths import user_dir
from tonypi.mind import models, when
from tonypi.mind.loop import Mind
from tonypi.motion.tunes import TUNES, Tunes
from tonypi.tonyd.client import TonydClient, TonydError
from tonypi.tonyd.pulse import cut_off
from tonypi.voice import eleven, sock, songs
from tonypi.voice.audio import (
    CHUNK_S,
    ECHO_TAIL_S,
    LOUDEST,
    MIC_RATE,
    NEVER,
    NORMAL,
    OUT_RATE,
    SOFTEST,
    SPEAKER_S,
    Audio,
    resample,
)
from tonypi.voice.live import SHUT_OUT, LiveBrain
from tonypi.voice.talk import has_rung, part_of

log = logging.getLogger("tonypi.voice")

# The live voice is only connected while there is something to hear. It goes after this long with nothing going on: no
# speech, no work, nothing said. A conversation with a voice of his own costs next to nothing while it is quiet.
VOICE_IDLE_S = float(os.environ.get("TONYPI_VOICE_IDLE_S", "60"))  # GPT-Live; 0 = never disconnect
TALK_IDLE_S = float(os.environ.get("TONYPI_TALK_IDLE_S", "180"))
# Speech that never leads anywhere (a TV, people talking among themselves) keeps it at most this long after the last
# real exchange.
HEARD_AWAKE_S = float(os.environ.get("TONYPI_HEARD_AWAKE_S", "120"))
VOICE_START_TIMEOUT_S = 28.0  # below the 30 s the microphone is held: what was said is not lost
READY_EVERY_S = 60
RETRY_S = 120  # the deep brain, or the cloud voice while the local ears stand in
SOFTER, WHISPER = 0.6, 10  # one step of his loudness, and how many percent are a whisper
WAKE_FAILS_LOCAL = 2  # failed starts in a row before the local ears take over
CANNOT_EVERY_S = 300  # somebody who goes on talking to him hears only this often that he can't answer
UNHEARD_S = 15  # the line to his voice broke: what was said this long ago he hears once more
BODY_POLL_S = 0.05
EARS_STAY_S = 10  # the second pair of ears goes this long after it was last needed
EARS_COME_S = 2.0  # ... and is there within this time, when a conversation begins
READ_LATE_S = 0.6  # ... and has read every word this long after it was said
WORD_ALONE_S = 0.6  # after "Wait." and nothing new from the second pair of ears for so long, nobody says more
SAID_ALL_S = 0.4  # ... and so long after the pause behind a whole sentence, 0.9 s after its last word
PAUSED_S = 0.15  # ... and so long after a pause whoever talks over him has finished, if the engine does not hear them go on
HALFWAY_S = 1.0  # ... or in the middle of a sentence
SILENT_S = 1.5  # ... or after their last word, when nobody notices a pause
LITTLE_S = 0.35  # of a sentence he may have heard as sound before he is told all of it in words instead
GOODNIGHT_S = 4  # told to sleep, he goes after so much silence: somebody may have one more thing to say
NAME_S = 1.5  # asleep, he listens for his name until nobody has talked for this long
WISHES = re.compile(r"\b(good ?(?:night|bye)|night,? night|sleep (?:well|tight)|sweet dreams|bye)\b", re.I)
DREAMS_S, DREAMS_EVERY_S = 3 * 3600, 600  # so far back he knows what he dreamed; how often he asks the lab
TUNES_EVERY_S = 600  # a livelier dance takes the place of an old one without any news
LOOK_UP_DEG = 20  # whoever talks to him is far above him
UPRIGHT_DEG = 20  # he stands when he leans less than that
SIGHT_EVERY_S = float(os.environ.get("TONYPI_SIGHT_S", "1.0"))  # camera motion check (0 = off)
LOOK_GAP_S = {"gemini": 8, "anthropic": 8}  # between two looks by a model; a subscription's route gets a minute
HEARD_S = 60  # whoever is noticed this shortly before or after a reminder has heard it
SET_S = 10  # what is said this soon after an alarm was set belongs to that: "One more minute. Thanks.", and they sleep on
UP_S, DAY = 900, range(7, 22)  # at any other hour whoever was noticed this long ago is still up
CALLED_S = 1800  # so long after an alarm or a reminder "ten more minutes" may mean that one
LATE_S = 60  # whom he wakes later than this he tells the time anew
WAKE_S, LOUDER = 20, 15  # to wake somebody: the second call comes after this long, and each is this many percent louder
HERE_S = 150  # whoever he saw, heard or felt this long ago is still here: after 120 s without any motion he looks again
SWITCH_LABEL = {"local": "the local agent", "live": "live mode"}


def wakes(text: str) -> bool:
    """Do these words end his sleep? His name does, but not in "goodnight, Teddy"."""
    return any(called(s) and not WISHES.search(s) for s in SENTENCE.split(text))


def parse_switch(text: str) -> str | None:
    """Target of "switch to local" / "switch to live", else None (tonypi.switch matches loosely: ASR mangles both)."""
    target = switch.parse_switch(text)
    target = {"off": "local"}.get(target, target)
    return target if target in SWITCH_LABEL else None


class Piper:
    """The on-device voice."""

    def __init__(self) -> None:
        from piper import PiperVoice

        from tonypi.agent.speech import VOICE

        self.voice = PiperVoice.load(str(VOICE))
        self.rate = self.voice.config.sample_rate

    def synth(self, text: str) -> bytes:
        return b"".join(c.audio_int16_bytes for c in self.voice.synthesize(text))


class Hub:
    def __init__(self) -> None:
        self.audio = Audio()
        self.feed = BodyFeed()
        self.engine = CompanionEngine(self)
        self.live = LiveBrain(self)
        self.mode = "live"  # or "local": the local ears stand in
        self.voice = "off"  # the live voice: off (asleep) | starting | on
        self.senses = False  # the engine hears the microphone: a voice may go to sleep, somebody talking wakes it
        self.wakes = 0  # times the engine woke the voice (status, tests)
        self.last_heard_t = self.last_wake_t = self.last_stop_t = self.last_switch_t = self.last_cannot_t = NEVER
        self.answering = ""  # the last words he got to answer
        self.unanswered = False  # ... and he has not said anything since then
        self.word_over, self.word_over_t = [], NEVER  # somebody said a word while he talked
        self.read_t = 0.0  # when the second pair of ears had the first word of what is being said, 0: nothing is
        self.words_t = NEVER  # ... and its newest one
        self.read: list[tuple[float, str]] = []  # ... and all that it has read since he was last told what somebody said
        self.opened_t = NEVER  # when his own were opened later than usual
        self.over: list[str] = []  # somebody talks over him: what they have said so far, pause by pause
        self._next: asyncio.TimerHandle | None = None  # what comes unless somebody says more
        self.looks_up = False  # at whoever talks to him
        self.reading = False  # the second pair of ears hears
        self.fell = False  # ... and has not stood upright since
        self.untold: dict[str, str] = {}  # what is wrong with his body, until somebody is there to hear it
        self.asleep = 0.0  # since when (epoch): nothing wakes him but his name. Lasts over a restart
        self._listens: asyncio.Task | None = None  # ... for it
        self.tunes = Tunes(user_dir() / "lab/moves")  # to his dances
        self.played, self.for_itself = 0, False  # so many without the dance, and the last one was such a one
        self.new_dance = asyncio.Event()  # he has made one up
        self.dreamed = ""  # what he tried out in his head lately
        self.news: list[str] = []  # what he found out and what came to an end while nobody talked to him: for the next talk
        self.last_stop_latched = False
        self.unlatching: threading.Thread | None = None
        self.wake_failures = self.brain_failures = 0  # in a row
        self.next_retry_t = NEVER
        self.reconnect = False  # the session dropped while he was needed: bring it back (not after a sleep)
        self.unheard_t = math.inf  # ... and what was said since then got no answer
        self.local_fallback = False  # the local ears stand in (announced once)
        self.ears = None  # the local ones, loaded on first use
        self.piper: Piper | None = None
        self.calls: dict[str, tuple[int, float]] = {}  # reminders nobody seems to have heard: how often said, and when last
        self.rang: tuple[float, str] = (NEVER, "")  # when he last woke or reminded somebody, and what he has to know of it
        self.no_voice_until = NEVER  # no reminder before then
        self._parts: list[str] = []  # of an utterance, from GPT-Live
        self._pause_timer: asyncio.TimerHandle | None = None
        self._voice_lock = asyncio.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None

    # ---- his body --------------------------------------------------------------------------------------------------

    @staticmethod
    def _tonyd(what: str, ask: Callable[[TonydClient], object]) -> threading.Thread:
        """One request to the body, on a connection of its own: nothing waits for it and nothing is in its way."""
        def run() -> None:
            c = TonydClient()
            try:
                ask(c)
            except (TonydError, OSError) as e:
                log.error("%s: %s", what, e)
            finally:
                c.close()
        t = threading.Thread(target=run, name=what, daemon=True)
        t.start()
        return t

    def body_now(self) -> BodyState | None:
        return self.feed.latest(max_age=1.0)

    # what the companion engine can do (tonypi.companion.engine.Effects)

    def body(self) -> dict:
        s = self.body_now()
        pan = s.head[0] if s else 0.0
        return {"busy": bool(s and s.busy), "latched": bool(s and s.latched), "body_work": self.live.body_work_active(),
                "lying": bool(s and s.lying), "head_pan": 0.0 if math.isnan(pan) else pan,
                "gets_up": bool(s and (s.move == "get_up" or self.fell and s.tilt > UPRIGHT_DEG))}

    def reads_along(self) -> bool:
        return self.reading

    def look_at(self, pan_deg: float) -> None:
        self._tonyd("turning the head", lambda c: c.call("head", pan_deg=pan_deg, tilt_deg=None))

    def look_up(self, up: bool = True) -> None:
        """He looks up at whoever talks to him, and ahead again when the conversation is over: each of it once, and a head
        that was turned for something else meanwhile stays where it is."""
        s = self.body_now()
        if up == self.looks_up or s is None or s.busy or s.latched or s.lying or s.asleep or self.engine.handled():
            return
        if self.live.talk and self.live.talk.turning:
            return  # he looks at the floor where he walks, or for somebody
        self.looks_up = up
        if abs(s.head[1]) < 8 if up else s.head[1] > 4:
            self._tonyd("looking up" if up else "looking ahead",
                        lambda c: c.call("head", pan_deg=None, tilt_deg=LOOK_UP_DEG if up else 0))

    def stop_body(self, why: str, latch: bool = True) -> None:
        if time.monotonic() - self.last_stop_t < 3 and (self.last_stop_latched or not latch):
            return
        self.last_stop_t, self.last_stop_latched = time.monotonic(), latch
        log.warning("stop (%s): stopping tonyd directly%s", why, " with a latch" if latch else "")
        self._tonyd("stop", lambda c: c.stop(latch=latch))
        self.audio.speaker.end_tune()
        asyncio.create_task(self.live.interrupt_all(body_only=True, knows=latch and bool(self.over)))  # no brain moves on

    def unlatch(self, why: str) -> None:
        """The owner asked him for something again after a stop: moving is allowed again (the engine decides)."""
        if STOP_ANY.search(why):
            log.info("no unlatch: %r has a stop word", why)
            return
        self.unlatching = self._tonyd("unlatch", lambda c: c.unlatch())

    def wait_unlatched(self) -> None:
        """Before a move: the words that ask for it may have lifted the latch only this moment."""
        if self.unlatching:
            self.unlatching.join(1.5)

    # ---- what he hears ---------------------------------------------------------------------------------------------

    def _hear(self, chunk: bytes) -> None:
        """Every 20 ms: the engine's ears. While he talks or plays, only a shout counts of what his filters leave of it."""
        audio, now = self.audio, time.monotonic()
        self.engine.on_mic(chunk, deaf=audio.sounds or not any(chunk[:64]))
        if self.unanswered and audio.voice_t > self.last_heard_t:
            self.unanswered = False
            if now - self.last_heard_t < 5:  # else it is no answer
                log.info("he answers %.2f s after the last word", now - self.engine.hearing.speech_t)
        if not audio.sounds or self.over or not self.live.talk:
            return
        audio.whirrs = self._whirrs()
        if now < audio.sounds_until or audio.let_in_t > audio.began_t:
            return
        # He has said his last word. Has somebody begun to talk before the microphone is open again, a quick answer, or said
        # "yes" while he talked?
        stopped, ago = now - self.engine.stop_t < 30, now - self.word_over_t
        if self.reading and not (stopped and audio.began_t < self.engine.stop_t):
            # He is told it in words. In the sound there can be a rest of his own last sentence, and he answers himself. In
            # words he recognises it.
            if ago < 1 or audio.others_s():
                self.over, audio.shut = list(self.word_over) if ago < 1 else [""], True
                # as long as no pause was read, the word can be the first of a sentence, or is still being read
                self._then(PAUSED_S if len(self.over) > 1 else SILENT_S, self._pass_on, now)
            elif audio.whirrs:
                # Nobody can hear whether somebody else is talking. If they are, the end of a word would reach him, and he waits
                # 7 s for the rest of it, whatever he is told (3 of 8 short answers got nothing back, 2026-12-23). So he
                # hears nothing before that word would have been read.
                self.over, audio.shut = [""], True
                self._then(audio.sounds_until + ECHO_TAIL_S + READ_LATE_S - now, self._pass_on, now)
            return
        since = 0 if stopped else audio.others_s()  # what was said before a stop must not come after it
        if ago < 1:
            since = max(since, ago + 1)
        if since:
            self.let_in(since)

    def reads(self, text: str, paused: bool = False) -> None:
        """What the second pair of ears makes out so far, until somebody pauses. It hears on while he talks; his own words
        do not count."""
        now, audio = time.monotonic(), self.audio
        first_t, self.read_t = self.read_t or now, 0.0 if paused else self.read_t or now
        if self.live.own_words(text, paused):
            return
        self.read = [*(r for r in self.read[-9:] if r[0] != first_t), (first_t, text)]
        self.words_t = NEVER if paused else now
        whole = FINISHED.search(text)
        short = whole and len(text.split()) < 3
        if self.over:
            self.over[-1] = text
        elif self.live.talk and audio.let_in_t < audio.began_t:
            open_t, whirrs = max(audio.sounds_until + ECHO_TAIL_S, self.opened_t), self._whirrs()
            talks = None if whirrs else self.engine.hearing.segment or self.engine.hearing.last
            missed_s = SILENT_S if short and not whirrs else LITTLE_S
            if audio.sounds:
                self._over_him(text, paused)
            elif first_t - open_t < missed_s and not (talks and talks.start > open_t + 0.1):
                self.over, audio.shut = [text], True  # it was begun before the microphone was open again
        self.engine.on_partial(text)
        if self.live.talk:
            self.live.talk.reads(text, paused)
        self._then(0, None)
        if self.over:
            if self.live.talk:
                self.live.talk.hush()
            if paused:
                self.over.append("")
            self._then(SILENT_S if not paused else PAUSED_S if whole else HALFWAY_S, self._pass_on, now)
        elif self.live.talk and (short or whole and paused):
            self._then(WORD_ALONE_S if short else SAID_ALL_S, self._no_more, now, text)

    def _then(self, seconds: float, what: Callable | None, *args) -> None:
        """What comes next unless somebody says more. Only one thing at a time: with two of these, he was told the first half
        of a quick answer while the other half was still being said, and answered both."""
        if self._next:
            self._next.cancel()
        self._next = asyncio.get_running_loop().call_later(seconds, what, *args) if what else None

    def _no_more(self, since: float, words: str) -> None:
        if not self.live.talk:
            return
        # the word is still on its way to him, or waits until he has finished; or somebody goes on
        if self.audio.sounds or self.audio.replaying or self.engine.hearing.speaking and not self._whirrs():
            self._then(0.1, self._no_more, since, words)
        else:
            self.live.talk.no_more(since, words)

    def _pass_on(self, since: float) -> None:
        """Whoever talked over him has finished. He is told in words what they said: he would have to hear it cut out of his
        own voice, and made "Talk." or "Door." of every tenth "Stop."."""
        if self.engine.hearing.speaking and not self._whirrs() and time.monotonic() - since < SILENT_S:
            self._then(0.1, self._pass_on, since)
            return
        text, now = " ".join(filter(None, self.over)), time.monotonic()
        self.audio.shut, self.opened_t = False, now  # from now on he hears for himself again
        if (text or not self._whirrs()) and now > self.audio.speaker.tune_until:  # else he goes on hearing his own tune
            self.audio.let_in_t = now
        if not text:
            if (talks := self.engine.hearing.segment) and not self._whirrs():  # somebody has begun just now
                self.let_in(now - talks.start + 0.2)
        elif talk := self.live.talk:
            log.info("somebody talked over him: %r", text)
            talk.hush()
            talk.heard(text)
            self.unanswered = False  # nobody can tell when it was said
            asks = "?" in text and " " in text  # "Wait, why?" wants an answer
            stop = not asks and len(text.split()) < 5 and (STOP_WORDS.match(text) or WAIT_WORDS.match(text))
            talk.go(talk.stopped(text) if stop else talk.tell(text))
        self.over = []

    def _whirrs(self) -> bool:
        """His servos are at work, which sounds like somebody talking."""
        return bool(self.live.talk and self.live.talk.hands.moving or (s := self.body_now()) and s.busy)

    def _over_him(self, text: str, paused: bool) -> None:
        """Somebody talks while he does. At a stop, a "wait", or more than a word, he is quiet and listens. Any other
        single word ("yes") waits until he has finished (`_hear`)."""
        stop, wait, words, now = STOP_WORDS.match(text), WAIT_WORDS.match(text), len(text.split()), time.monotonic()
        if now - self.audio.began_t < READ_LATE_S or now - self.last_heard_t < 2 and part_of(text, self.answering):
            return  # it was said before he began
        if not stop and not self.engine.talked_over(text):
            return
        if not (stop or wait) and words == 1 and now < self.audio.voice_until:
            self.word_over, self.word_over_t = [text, ""] if paused else [text], now
            return
        self.live.talk.interrupted()
        self.over, self.audio.shut = [text], True

    def let_in(self, seconds: float) -> None:
        self.audio.let_in(min(seconds, 2.0), self.live.replay()["speed"])

    def hearing(self, so_far: str) -> None:
        """The words of somebody who is still talking: "stop" counts at once."""
        self.last_heard_t = time.monotonic()
        self.engine.on_partial(so_far)

    def heard(self, text: str) -> Verdict | None:
        """A whole utterance. Returns whether it was for him (None: it was for this service)."""
        self.last_heard_t = time.monotonic()
        self.answering = text = " ".join(text.split())
        if (target := parse_switch(text)) is not None:
            self.switch_brain(target)
            return None
        if not text:
            return None
        self.unanswered = True
        for part in self._as_read(text):
            verdict = self.engine.on_utterance(part, "mic", replayed_stop=self._replayed_stop())
        if not verdict.stop:
            self.live.utterance_done(text, verdict)
            if verdict.addressed != "no":
                self.look_up()
        return verdict

    def _as_read(self, text: str) -> list[str]:
        """After a "Hold on." or a "Stop." that stopped his body, ElevenLabs can wait for more, 2 of 5 times. Then it takes the
        next words, 4 s later, for the rest of that sentence: "Hold on. Go on." As his body had been stopped by just that
        sentence it stayed locked, and he had to be asked once more (2026-12-25). What the second pair of ears has read so
        long after the stop is a sentence of its own, as it is when ElevenLabs is quicker."""
        read, self.read, words = self.read, [], text.split()
        if len(read) > 1 and read[0][0] <= self.engine.stop_t < read[1][0] - SILENT_S:
            n = len(read[0][1].split())
            if len(words) > n and part_of(read[0][1], " ".join(words[:n])):
                known = time.monotonic() - self.engine.stop_t < EARLY_S - 0.1  # else it would stop him a second time for that
                return [" ".join(words[:n])] * known + [" ".join(words[n:])]
        return [text]

    def on_transcript(self, piece: str) -> None:
        """GPT-Live tells what it hears piece by piece and never says when an utterance is over: a second of silence."""
        self._parts.append(piece)
        self.hearing("".join(self._parts))
        if self._pause_timer:
            self._pause_timer.cancel()
        self._pause_timer = asyncio.get_running_loop().call_later(1.0, self._utterance_done)
        log.info("transcript %r", piece)

    def _utterance_done(self) -> None:
        text, self._parts = "".join(self._parts), []
        self.heard(text)

    def on_live_delegation(self, text: str) -> None:
        """GPT-Live: Codex handles the request; we only run the switch reflex on it."""
        if (target := parse_switch(text)) is not None:
            self.switch_brain(target)

    def _replayed_stop(self) -> bool:
        """Are these words the held mic replayed around a stop the engine already acted on?"""
        now = time.monotonic()
        return now - self.engine.stop_t < 30 and (self.audio.replaying or now - self.audio.replay_done_t < 3)

    def switch_brain(self, target: str) -> None:
        if time.monotonic() - self.last_switch_t < 15:  # transcript and delegation of the same words
            return
        self.last_switch_t = time.monotonic()
        if target == "live":  # this service is live mode
            self.say("I am already here.")
            return
        log.info("switching brain to %s", target)
        self.say(f"Switching to {SWITCH_LABEL[target]}.")
        asyncio.get_running_loop().call_later(3.0, switch.request_switch, target)  # let it say so first

    def notice(self, text: str = "", aside: bool = False) -> None:
        """What he notices, for the voice. What is wrong with him goes along once somebody is there who can help."""
        if self.asleep and self.voice == "off":
            return
        if self.engine.someone_near(HERE_S):
            text, self.untold = "\n".join(filter(None, [text, *self.untold.values()])), {}
        if text:
            asyncio.create_task(self.live.notice(text, aside))

    def attention(self, verdict: Verdict, early: bool = False) -> None:
        asyncio.create_task(self.live.attention(verdict, early))

    # ---- what he says ----------------------------------------------------------------------------------------------

    def say(self, text: str) -> None:
        """Exactly this, in the best voice there is."""
        self.live.speak(text)

    def talks(self) -> bool:
        """Is anybody in the middle of a sentence, he or somebody else? While his servos are at work only words tell that."""
        speaks = time.monotonic() - self.words_t < SILENT_S if self._whirrs() else self.engine.hearing.speaking
        return self.audio.talking or self.audio.replaying or speaks

    async def pause(self, longest: float = 8.0, unless: Callable[[], bool] = lambda: False) -> bool:
        """Wait until nobody is in the middle of a sentence. He himself comes to an end, however long his story is: news that
        waited for 8 s cut off 10 of 28 (2026-12-24). False: somebody else talks on and on."""
        end = time.monotonic() + longest
        while self.talks() and time.monotonic() < end and not unless():
            await asyncio.sleep(0.05)
            if self.audio.talking:
                end = time.monotonic() + longest
        return not self.talks()

    async def say_when_up(self, text: str) -> bool:
        """For a voice that can only speak in a conversation: start one, and say it there."""
        if await self.wake("he has something to say", hold=False):
            await self.pause(15)  # held words first: GPT-Live would take them for somebody talking over it
            try:
                if await self.live.say_in_talk(text):
                    return True
            except Exception as e:
                log.warning("could not say %r: %s", text, e)
        return await self.say_local(text)

    async def say_local(self, text: str) -> bool:
        """Without the cloud: what he has recorded, or Piper."""
        if pcm := eleven.recorded(text):
            self.audio.speaker.say(pcm, eleven.OUT_RATE)
            return True
        if not local_models.allowed():  # Piper never loads
            log.warning("can't say %r: no cloud voice, and local models are off", text)
            return False
        if self.piper is None:
            self.piper = await asyncio.to_thread(Piper)
        self.audio.speaker.say(await asyncio.to_thread(self.piper.synth, text), self.piper.rate)
        return True

    def remind(self, promise: dict) -> bool:
        """For the mind (its own thread): say what he has promised to say. True when that is done: somebody has heard it.
        Nobody to be noticed: they are asleep or next door, and he calls again after 1, 3, 7, 15 and 31 minutes, as long as
        the mind asks him to. What comes again within the day he says once, and at night only to somebody who is up. Whom he
        is to wake he calls three times as often, and louder, until they do something: seeing them is no sign of that."""
        text, wake, which = promise["say"] or promise["text"], promise["wake"], promise["id"]
        if 0 < when.step(promise["every"]) < 86400:
            return time.localtime().tm_hour not in DAY and not self.engine.someone_near(UP_S) or self._call(text)
        now, (calls, said_t) = time.monotonic(), self.calls.get(which, (0, NEVER))
        if now - said_t > 3600:  # that was yesterday's
            calls = 0
        awake_s = min(max(HEARD_S, now - said_t if calls else 0), time.time() - promise["t"] - SET_S)
        here = self.engine.stirred(awake_s) if wake else self.engine.someone_near(HEARD_S)
        if here and calls and (wake or now - said_t < HEARD_S):
            del self.calls[which]
            return True
        if wake and self.asleep:  # whoever answers need not call him by his name
            self._loop.call_soon_threadsafe(self.wake_up, "he is to wake somebody")
        late = when.with_time(text, time.time()) if wake and time.time() - promise["due"] > LATE_S else ""
        if (calls and not here and now - said_t < (WAKE_S if wake else HEARD_S) * 2 ** (calls - 1)
                or not self._call(late or text, min(LOUDEST, NORMAL + LOUDER * calls) if wake else 0, late and text)):
            return False
        if here:
            self.calls.pop(which, None)
        else:
            self.calls[which] = calls + 1, time.monotonic()
        self.rang = time.monotonic(), has_rung(text, wake)
        if self.live.talk:
            self._loop.call_soon_threadsafe(self.notice, self.rang[1], True)
        return here

    def _call(self, text: str, percent: float = 0, or_else: str = "") -> bool:
        """Say it, from another thread, and at least this loud, or else what he has recorded. Without a voice not every two
        seconds anew."""
        if time.monotonic() < self.no_voice_until:
            return False
        speaker, was = self.audio.speaker, self.audio.speaker.percent
        speaker.percent = loud = max(was, percent)
        said = any(asyncio.run_coroutine_threadsafe(self.live.say(line), self._loop).result()
                   for line in (text, or_else) if line)
        if not said:
            self.no_voice_until = time.monotonic() + 60
        if speaker.percent == loud:
            speaker.percent = was
        return said

    # ---- the live voice: somebody talks and it is there, nobody does and it goes -------------------------------------

    def voice_awake(self) -> bool:
        return self.voice != "off" and self.mode == "live"

    def wake_voice(self, why: str) -> None:
        """The engine noticed somebody."""
        if self.mode != "live":
            return
        if self.asleep:
            if self._listens is None or self._listens.done():
                self._listens = asyncio.create_task(self._listen_for_name())
            return
        self.wakes += 1
        self.last_wake_t = time.monotonic()
        self.live._user_activity()  # someone is here: an autonomy session ends
        if self.voice == "starting":
            self.audio.start_hold()  # the start in progress replays it
        elif self.voice == "off":
            asyncio.create_task(self.wake(why))

    async def wake(self, why: str, hold: float = 2) -> bool:
        """Start a live voice (no-op if one is up). hold: replay the mic into it from so many seconds ago on, which is just
        before the speech onset, so "Teddy, wave" arrives whole. True once it hears the mic."""
        live = self.live
        if self.mode != "live":
            return False
        if self.voice == "on" and live.voice_on:
            return True
        if hold:
            self.audio.start_hold(hold)
        async with self._voice_lock:
            if self.voice == "on" and live.voice_on:
                self.audio.release_hold(**live.replay())
                return True
            if self.mode != "live":  # the local ears took over while we waited
                self.audio.drop_hold()
                return False
            self.voice, live.wake_reason, t0 = "starting", why, time.monotonic()
            log.info("waking the voice (%s)", why)
            try:
                await asyncio.wait_for(live.start_voice(), VOICE_START_TIMEOUT_S)
            except Exception as e:
                log.warning("no live voice (%s): %s", why, e or type(e).__name__)
                self.voice = "off"
                await live.stop_voice()  # drops the hold too
                self.wake_failures += 1
                self.next_retry_t = time.monotonic() + min(60.0, 5.0 * 2 ** (self.wake_failures - 1))
                if self.wake_failures >= WAKE_FAILS_LOCAL and local_models.mode() == "fallback":
                    await self._go_local()
                elif (hold or self.last_wake_t >= t0 - 1.0) and time.monotonic() - self.last_cannot_t > CANNOT_EVERY_S:
                    self.last_cannot_t = time.monotonic()  # someone is talking to him: say why nothing comes
                    mend = await asyncio.to_thread(cut_off)  # it may be his own cable, and then they can help him
                    if not (mend and await self.say_local(mend)):
                        await self.say_local(eleven.CANNOT)
                return False
            self.voice, self.wake_failures = "on", 0
            self.news.clear()  # he knows it now
            if self.local_fallback:
                self.local_fallback = False
                log.info("the cloud voice is back: the local ears stand down")
            self.audio.release_hold(**live.replay())
            return True

    def volume(self, to: str = "", percent: float | None = None) -> dict:
        """How loud he talks and plays from now on, in percent. It lasts until somebody changes it, over a restart too."""
        was = self.audio.speaker.percent
        if percent is None:
            percent = {"softer": was * SOFTER, "louder": was / SOFTER, "whisper": WHISPER, "normal": NORMAL}.get(to, was)
        now = round(min(LOUDEST, max(SOFTEST, float(percent))))
        if now != was:
            log.info("he talks at %d percent now, before at %d", now, was)
            self.audio.speaker.percent = now
            keep(live_dir() / "volume.json", {"percent": now})
        return {"percent": now, "was": was}

    def fall_asleep(self) -> bool:
        """Until somebody calls him by his name, or writes to him, he does not listen, look, wander or speak up, unless he was
        asked to remind somebody. It costs nothing but some seconds of the second pair of ears whenever somebody talks.
        False: he has none, and would not hear his name."""
        if models.missing("eleven"):
            return False
        self.asleep = time.time()
        keep(live_dir() / "asleep.json", {"since": self.asleep})
        store.set_autonomy(run_now=False, wander_until=0, stop_at=self.asleep)
        log.info("he sleeps until he is called")
        return True

    def wake_up(self, why: str) -> None:
        log.info("awake: %s", why)
        self.asleep = 0.0
        keep(live_dir() / "asleep.json", {})

    async def _listen_for_name(self) -> None:
        """He sleeps, and somebody talks. "Tony is asleep" does not wake him, so a name alone counts only before a pause."""
        t0, hearing, since = time.monotonic(), self.engine.hearing, time.strftime("%H:%M", time.localtime(self.asleep))

        def words(text: str, paused: bool) -> None:
            if self.asleep and wakes(text) and (paused or len(text.split()) > 3):
                self.wake_up(repr(text))
                self.wake_voice(f"somebody called you by your name. You slept since {since}")
        try:
            await eleven.read_along(self.audio, words, lambda: self.asleep and (
                hearing.speaking or time.monotonic() - max(t0, hearing.speech_t) < NAME_S))
        except Exception as e:
            log.warning("asleep, and nobody reads along (%s: %s)", type(e).__name__, e)

    def lately(self) -> str:
        """What he did and found out while nobody talked to him, for the beginning of a conversation."""
        away = self.live.shut_out and (f"{SHUT_OUT}. Claude does your deep thinking meanwhile. Wandering about and long tasks "
                                       "in the background have to wait.")
        rang = time.monotonic() - self.rang[0] < CALLED_S and self.rang[1]
        return " ".join(filter(None, [self.dreamed, *self.news[-5:], away, rang]))

    async def sleep_voice(self, why: str) -> None:
        async with self._voice_lock:
            if self.voice != "on":
                return
            self.voice = "off"
            log.info("voice disconnected (%s); the senses keep listening", why)
            await self.live.stop_voice()

    def voice_idle_s(self) -> float:
        """Seconds without a real exchange; speech that leads nowhere counts for at most HEARD_AWAKE_S."""
        core = self.live.last_activity()
        heard = max(self.live.heard_t(), self.engine.sound_t)
        return time.monotonic() - max(core, min(heard, core + HEARD_AWAKE_S))

    def _unheard_since(self) -> float:
        """The line to his voice has just broken. Has somebody talked since his last word, and he has not answered them, or done
        what they asked for? Then they need not say it twice."""
        ears, quiet_t, talk = self.engine.hearing, self.audio.voice_until, self.live.talk
        said = ears.segment or ears.last
        if not said or said.start < quiet_t or self.last_heard_t > said.start and not (talk and talk.to_somebody):
            return math.inf
        return max(quiet_t, time.monotonic() - UNHEARD_S)

    async def keep_voice(self) -> None:
        """Once a second: end a conversation nobody has, bring back one that dropped in the middle, prepare the next one,
        and try the cloud again while the local ears stand in."""
        ready_t = NEVER
        while True:
            await asyncio.sleep(1.0)
            live, now = self.live, time.monotonic()
            try:
                if self.voice == "starting":
                    continue
                if self.mode == "local":
                    if now >= self.next_retry_t:
                        self.next_retry_t, self.mode = now + RETRY_S, "live"
                        if not await self.wake("retry after the local fallback", hold=False):
                            self.mode = "local"
                    continue
                if self.voice == "on" and not live.voice_on:
                    self.voice, self.next_retry_t, self.reconnect = "off", NEVER, not self.asleep
                    self.unheard_t = self._unheard_since()
                    log.warning("the voice dropped%s", ", and somebody waits for an answer" * (self.unheard_t < now))
                    await live.stop_voice()
                if self.voice == "on" or not (live.busy() or self.voice_idle_s() < 20):
                    self.reconnect = False  # back, or not needed any more
                limit = TALK_IDLE_S if live.talk else VOICE_IDLE_S
                if self.voice == "off" and not self.reconnect:
                    self.look_up(False)
                if (self.asleep and self.voice == "on" and min(time.time() - self.asleep, self.voice_idle_s()) > GOODNIGHT_S
                        and not self.talks() and not live.answering()):
                    await self.sleep_voice("he sleeps until he is called")
                if self.voice == "off":
                    if self.reconnect and now >= self.next_retry_t:
                        ago = now - self.unheard_t
                        await self.wake("it dropped in the middle", hold=ago if 0 < ago < UNHEARD_S else 0)
                    elif now - ready_t > READY_EVERY_S:
                        ready_t = now
                        await live.get_ready()
                elif (limit > 0 and self.senses and not live.busy() and not self.audio.talking
                      and not self.audio.replaying and self.voice_idle_s() > limit):
                    await self.sleep_voice(f"idle {limit:.0f} s")
            except Exception as e:
                log.warning("keeping the voice: %s: %s", type(e).__name__, e)

    async def keep_brain(self) -> None:
        """Codex, the deep brain: started again whenever it goes away. A voice of his own does not wait for it."""
        live = self.live
        while True:
            helpers: list[asyncio.Task] = []
            try:
                await live.start_brain()
                self.brain_failures = 0
                helpers = [asyncio.create_task(live.watchdog()), asyncio.create_task(live.watch_login()),
                           *([a] if (a := live.start_autonomy()) else [])]
                await live.closed.wait()
                log.warning("Codex went away: starting it again in %d s", RETRY_S)
            except Exception as e:
                self.brain_failures += 1
                log.warning("no deep brain (%s, %d in a row): next try in %d s", e, self.brain_failures, RETRY_S)
                if self.brain_failures >= 2 and local_models.mode() == "fallback" and not models.pick("voice"):
                    await self.say_local("I can't reach any of my minds, so I'm switching to the one I carry with me.")
                    switch.request_switch("local")
            for t in helpers:
                t.cancel()
            await live.shutdown()
            await live.close()
            await asyncio.sleep(RETRY_S)

    # ---- the senses --------------------------------------------------------------------------------------------------

    def start_senses(self) -> None:
        """Ears, touch and sight, all the time."""
        self.audio.open_listeners.append(self._hear)
        self.senses = True
        loop = self._loop = asyncio.get_running_loop()
        bus.subscribe("felt", "moving", "moved", "stopped", "fell", "recovered", "dreamed", "dreaming", "practised",
                      "practising", "learned", "warn", "home", "seen",
                      on_event=lambda ev: loop.call_soon_threadsafe(self.on_event, ev))

    def on_event(self, ev: bus.Event) -> None:
        """What the body, the eyes and the house report."""
        text = str(ev.data.get("text") or "")
        if ev.src == "eyes":
            return  # our own look; the engine has seen to it
        if ev.topic in ("moving", "moved", "stopped", "fell"):
            self.play_along(ev)
            if self.live.talk:
                self.live.talk.body_says(ev)
        if ev.topic in ("moving", "stopped"):
            return
        if ev.topic == "dreamed" and ev.data.get("effect") == "dance":
            self.new_dance.set()
        if ev.topic == "felt.limb_moved" and self.live.talk:
            self.live.talk.touched()
        self.fell |= ev.topic == "fell"
        if ev.topic.startswith("felt.") and self.engine.on_felt(ev.topic.partition(".")[2], text):
            return
        if ev.topic == "learned" and not self.live.talk:
            self.news.append(f'At {time.strftime("%H:%M")} you found out about yourself: "{text}"')
        if ev.topic == "warn":  # tonyd does not repeat itself often; watch_body tells it
            noticed = f'Noticed at {time.strftime("%H:%M")}, tell your human: "{text}"'
            self.untold[str(ev.data.get("kind") or text[:12])] = noticed
        else:
            self.live.happened(ev)

    def play_along(self, ev: bus.Event) -> None:
        """Some dances have a tune, and he plays it from where he is in the move until that is over. The microphone is as
        good as closed meanwhile, so he does it only while the second pair of ears hears a "stop"."""
        notes = self.tunes.get(str(ev.data.get("move"))) if ev.topic == "moving" and self.reading else None
        if notes is not None:
            self.for_itself = False
            self.audio.speaker.play(notes[round((time.monotonic() + SPEAKER_S - ev.mono) * OUT_RATE):])
        elif not self.for_itself or ev.topic in ("stopped", "fell"):
            self.audio.speaker.end_tune()

    def play_music(self, name: str = "") -> tuple[float, str]:
        """This song, or of all that he has the next one. How many seconds it takes and what it is: none if nobody would hear a
        "stop" beside it."""
        end = time.monotonic() + EARS_COME_S
        while not self.reading and time.monotonic() < end:  # that may be the first thing he is asked for
            time.sleep(0.05)
        if not self.reading:
            return 0.0, ""
        if not name:
            dances = [d for d in (*TUNES, *sorted(p.stem for p in self.tunes.folder.glob("dance_*.json")))
                      if self.tunes.get(d) is not None]
            names = [name for pair in itertools.zip_longest(songs.lately(), dances) for name in pair if name]
            name = names[self.played % len(names)]
            self.played += 1
        notes, what = (songs.song(name), f'"{songs.SONGS[name].says}"') if name in songs.SONGS else (
            self.tunes.get(name), "the tune of a dance of yours")
        self.for_itself = True
        self.audio.speaker.play(notes)
        return len(notes) / OUT_RATE, what

    async def write_tunes(self) -> None:
        """One takes a second, and by then its dance would have begun: so all of them now, and whatever is missing when he has
        made up another."""
        while True:
            self.new_dance.clear()
            t0 = time.monotonic()
            try:
                await asyncio.to_thread(self.tunes.write)
            except Exception:  # he dances that one in silence
                log.exception("a tune")
            if (took := time.monotonic() - t0) > 0.2:  # else there was nothing new
                log.info("tunes written in %.1f s", took)
            with suppress(TimeoutError):
                await asyncio.wait_for(self.new_dance.wait(), TUNES_EVERY_S)

    async def watch_body(self) -> None:
        head = ""
        while True:
            await asyncio.sleep(BODY_POLL_S)
            if s := self.body_now():
                self.fell &= s.tilt > UPRIGHT_DEG
                # asleep he listens for his name whenever there is a sound, and that opens nothing
                self.engine.on_body(s.busy, s.held, whirrs=not self.asleep and (not s.limp or str(s.head) != head))
                head = str(s.head)
            if self.untold and self.voice != "starting" and self.voice_idle_s() > 2:  # not into somebody's sentence
                self.notice()

    async def read_along(self) -> None:
        """A second pair of ears for the engine, while his body moves or an ElevenLabs conversation goes on. It has the
        words while they are still being said: "stop" counts at once, and words for somebody else are doubted before he
        answers them. The agent itself tells them only when the turn is over (GPT-Live and Google's voice do not wait),
        and a body that moves by itself may have no conversation at all."""
        needed_t, broke = NEVER, 0

        def needed() -> bool:
            nonlocal needed_t
            talk = self.live.talk
            if self.engine.body_active() or self.engine.unsure_t > NEVER or (talk and talk.route.via == "eleven"):
                needed_t = time.monotonic()
            return time.monotonic() - needed_t < EARS_STAY_S

        def ready(yes: bool) -> None:
            # as long as it does, the engine lets words decide whether he goes on moving
            self.reading, self.read_t = yes, 0.0
            if not yes:
                self.audio.speaker.end_tune()

        while not models.missing("eleven"):
            await asyncio.sleep(BODY_POLL_S)
            if not needed():
                continue
            t0 = time.monotonic()
            try:
                await eleven.read_along(self.audio, self.reads, needed, ready)
            except Exception as e:
                broke = 1 if time.monotonic() - t0 > 10 else min(broke + 1, 7)
                log.warning("nobody reads along (%s: %s)", type(e).__name__, e)
                await asyncio.sleep(0.25 * 2 ** broke)  # 0.5 s, 1 s ... 32 s

    async def watch_dreams(self) -> None:
        """He dreams whenever nobody needs him, and does not notice it: asked what he had been doing, he said nothing."""
        lab = LabClient()
        while True:
            try:
                got = (await asyncio.to_thread(lab.dreams, time.time() - DREAMS_S))["lately"]
                last = "; ".join(f"{m['name']} ({m['says']})" for m in got["new"][-3:])
                new = f"{len(got['new'])} became moves of yours, the last: {last}." if last else "Nothing new came of it."
                self.dreamed = got["tried"] and (
                    f"In the last {DREAMS_S // 3600} hours you tried out {got['tried']:,} movements in your head, in the "
                    f"simulator. {new}")
            except Exception as e:
                log.debug("no word about his dreams: %s", e)
            await asyncio.sleep(DREAMS_EVERY_S)

    async def watch_eyes(self) -> None:
        """What changes in front of him costs nothing to notice; then a model looks what it is."""
        eye = Eye("head")
        while SIGHT_EVERY_S > 0:
            await asyncio.sleep(SIGHT_EVERY_S)
            if self.asleep:
                continue
            try:
                if not (frame := eye.latest()):
                    continue
                gray = frame.bgr[4::8, 4::8].mean(axis=2)
                why = self.engine.on_frame(gray, bool(frame.meta.get("head_moving")))
                route = models.pick("look")
                self.engine.look_gap_s = LOOK_GAP_S.get(route.via, 60) if route else 60
                if why and route:
                    seen = await asyncio.to_thread(look, frame.jpeg(), why)
                    seen.head_pan = float((frame.meta.get("head_deg") or {}).get("pan") or 0.0)
                    if self.engine.on_percept(seen):
                        bus.publish("seen", {"text": seen.summary}, src="eyes")
            except Exception as e:
                log.info("looking: %s: %s", type(e).__name__, e)

    # ---- the local ears (local models "fallback") ----------------------------------------------------------------------

    async def _go_local(self) -> None:
        """No cloud voice: on-device recognition (continuous, no wake word) and Piper take requests to the brain;
        keep_voice tries the cloud again every RETRY_S."""
        try:
            await self.start_local()
        except Exception as e:
            log.warning("local ears unavailable (%s): waiting for the cloud", e)
            return
        self.mode = "local"
        self.next_retry_t = time.monotonic() + RETRY_S
        if not self.local_fallback:  # a retry that failed again is no news
            self.local_fallback = True
            log.warning("no cloud voice after %d tries: local ears until there is one", self.wake_failures)
            await self.say_local("I can't reach my voice. I'm listening with my own ears for now.")

    async def start_local(self) -> None:
        if self.ears is not None:
            return
        if not local_models.allowed():
            raise RuntimeError("local models are off")
        from tonypi.companion.local_ears import LocalEars

        loop = asyncio.get_running_loop()
        self.ears = ears = await asyncio.to_thread(
            LocalEars, lambda text: loop.call_soon_threadsafe(self.heard_locally, text))
        todo: queue.Queue[np.ndarray] = queue.Queue(maxsize=100)
        buf = bytearray()

        def feed(chunk: bytes) -> None:  # in the event loop: batch to 0.1 s, recognise in a thread
            buf.extend(chunk)
            if len(buf) >= 3200:
                x = np.frombuffer(bytes(buf), np.int16).astype(np.float32) / 32768
                buf.clear()
                if (self.mode == "local" or self.local_fallback and self.voice != "on") and not todo.full():
                    todo.put_nowait(x)

        def recognise() -> None:
            while True:
                ears.feed(todo.get())

        threading.Thread(target=recognise, name="local-asr", daemon=True).start()
        self.audio.mic_listeners.append(feed)
        log.info("local ears ready")

    def heard_locally(self, text: str) -> None:
        """The engine judges it; the brain gets what was meant for him."""
        log.info("heard by the local ears: %r", text)
        if (target := parse_switch(text)) is not None:
            return self.switch_brain(target)
        verdict = self.engine.on_utterance(text, "local_asr")
        if verdict.stop:
            return
        if verdict.addressed == "no":
            log.info("not for him (%s): %r", verdict.note(), text)
        elif self.live.up:
            asyncio.create_task(self._ask_brain(text))
        else:
            self.say("I cannot reach my mind right now. Say, switch to local, for the small brain I carry with me.")

    async def _ask_brain(self, text: str) -> None:
        try:
            await self.live.send_text(text, "local_asr")
        except Exception as e:
            log.warning("local request %r failed: %s", text, e)
            await self.say_local("Sorry, my brain didn't get that.")

    # ---- the socket ----------------------------------------------------------------------------------------------------

    async def handle(self, msg: dict) -> dict:
        op = msg.get("op")
        if op == "say":
            return {"spoken": await self.live.say_soon(str(msg.get("text") or ""))}
        if op == "text":
            if self.asleep and (msg.get("source") != "phone_mic" or called(str(msg.get("text", "")))):
                self.wake_up("somebody wrote to him")
            return await self.live.send_text(str(msg.get("text", "")), str(msg.get("source", "typed")))
        if op == "volume":
            return self.volume(str(msg.get("to") or ""), msg.get("percent"))
        if op == "tasks":
            return {"tasks": {k: {kk: vv for kk, vv in w.items() if kk not in ("started", "brief")}
                              for k, w in self.live.workers.items()}}
        if op == "status":
            return self.status()
        if op == "models":
            return {"jobs": models.status()}
        if op == "ping":
            return {"pong": True}
        if op == "record":
            return await self._record(min(float(msg.get("seconds", 5)), 60.0), str(msg["path"]))
        if op == "inject":
            with wave.open(str(msg["wav"])) as w:
                pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels())[:, 0]
                pcm = resample(pcm, w.getframerate(), MIC_RATE)
            self.audio.inject.extend(pcm.tobytes() + bytes(MIC_RATE))  # + 0.5 s of silence after it
            return {"seconds": round(len(pcm) / MIC_RATE, 2)}
        raise ValueError(f"unknown op {op!r}")

    async def _record(self, seconds: float, path: str) -> dict:
        got: list[bytes] = []
        self.audio.mic_listeners.append(got.append)
        try:
            await asyncio.sleep(seconds)
        finally:
            self.audio.mic_listeners.remove(got.append)
        pcm = np.frombuffer(b"".join(got), np.int16)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(MIC_RATE)
            w.writeframes(pcm.tobytes())
        return {"seconds": round(len(pcm) / MIC_RATE, 2), "path": path,
                "rms": round(float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2))) if len(pcm) else 0.0, 1)}

    def status(self) -> dict:
        a, live = self.audio, self.live
        return {"mode": self.mode, "session": self.voice, "asleep_since": self.asleep or None, "voice": live.voice_name,
                "deep_brain": live.up,
                "idle_s": round(self.voice_idle_s(), 1) if self.voice == "on" else None, "busy": live.busy(),
                "wakes": self.wakes, "held_s": round(len(a.hold or ()) * CHUNK_S, 1),
                "replay": {k: (round(v, 1) if isinstance(v, float) else v) for k, v in a.replay.items()},
                "mic_peaks": [int(np.abs(np.frombuffer(b, np.int16)).max(initial=0)) for b in list(a.ring)[-50::5]],
                "autonomy": live.autonomy.status() if live.autonomy else None, "local_models": local_models.mode(),
                "senses": self.senses, "companion": self.engine.status(), "spoken_s": round(a.speaker.spoken_s, 1),
                "mic_s": round(a.mic_chunks * CHUNK_S, 1), "sent_s": round(a.sent_chunks * CHUNK_S, 1)}

    async def client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        async def answer(msg: dict) -> None:
            try:
                out = {"ok": True, **(await self.handle(msg))}
            except Exception as e:
                out = {"ok": False, "error": str(e)}
            if msg.get("rid") is not None:
                out["rid"] = msg["rid"]
            writer.write((json.dumps(out) + "\n").encode())

        async for line in reader:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            asyncio.create_task(answer(msg))  # a slow `text` (phone echo check) must not block other requests

    async def serve(self, path: str = "") -> None:
        path = path or str(sock())
        Path(path).unlink(missing_ok=True)
        server = await asyncio.start_unix_server(self.client, path=path)
        os.chmod(path, 0o666)
        log.info("listening on %s", path)
        async with server:
            await server.serve_forever()

    async def main(self) -> None:
        if local_models.local_only():  # local models "on": the offline agent is his brain, not this service
            log.warning("local models are 'on' (local only): starting the local agent instead of live mode")
            switch.request_switch("local")
            await asyncio.Event().wait()
        await self.audio.start()
        self.asleep = kept(live_dir() / "asleep.json", {}).get("since", 0.0)
        self.audio.speaker.percent = kept(live_dir() / "volume.json", {}).get("percent", NORMAL)
        self.start_senses()
        Mind(self.remind).start()
        if self.live.was_restarted() and not self.asleep:
            self.say("I'm back.")
        await asyncio.gather(self.serve(), self.keep_brain(), self.keep_voice(), self.watch_body(), self.watch_eyes(),
                             self.watch_dreams(), self.read_along(), self.write_tunes())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(Hub().main())


if __name__ == "__main__":
    main()
