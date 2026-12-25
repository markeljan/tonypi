"""The microphone and the loudspeaker: one arecord and one aplay for the whole service.

In: 16 kHz mono in 20 ms chunks, all the time. Every chunk goes to the listeners (the companion engine) and to a ring of
the last 2 s, and on to the voice session through `next_chunk()`. While a session starts the microphone is held; the held
words are then replayed into it faster than they were said, so "Teddy, wave" arrives whole although he was asleep.

Out: 48 kHz mono, from a thread of its own at the pace of the sound card, so a busy event loop never chops up his words.
`say` queues speech that is made faster than it is spoken, `stream` follows a live source and stays close behind it,
`cut` makes him stop talking. `play` is for a tune beside all that.

While he talks or plays, and until the room is quiet again, the microphone gives silence: he would answer himself. Only
`open_listeners` hear on, with his own voice taken out as far as that goes (`Echo`). Whoever is still talking when he has
finished (`others_s`), or said a word meanwhile, is let in then (`let_in`). While it is `shut` the session goes on getting
silence although he is quiet: somebody talked over him, and it will be told in words what they said.
"""

from __future__ import annotations

import asyncio
import collections
import fcntl
import itertools
import logging
import os
import re
import struct
import subprocess
import termios
import threading
import time

import numpy as np

from .echo import CLIPPED, Echo, others_since

log = logging.getLogger("tonypi.voice")

NEVER = -1e9  # on the monotonic clock, where 0.0 is "just now" right after a boot
# the USB "PnP Audio Device" by name: plugged in after boot it is card 2 (card 0 = HDMI), 2026-12-09
ALSA_DEV = os.environ.get("TONYPI_ALSA", "plughw:CARD=Device,DEV=0")
MIC_RATE, OUT_RATE = 16_000, 48_000
MIC_CHUNK = 320  # samples in 20 ms
OUT_BYTES = OUT_RATE // 50 * 2  # 20 ms
CHUNK_S = 0.02
SILENCE = bytes(OUT_BYTES)
SPEAKER_S = 0.13  # from `say` to the air: aplay's 100 ms buffer and what waits in the pipe
# At its full gain his own voice, a hand's breadth away, clips the microphone (18 % of the samples, 2026-12-23), and what is
# clipped cannot be taken out. So it runs at MIC_DB, or lower should he still be too loud for it, and what is left without
# his voice is made as loud as at MIC_DB_MAX.
MIC_DB, MIC_DB_MAX, MIC_DB_STEP = 5, 31, 4
HISS, HISS_S = 250, 3.0  # how loud (his voice is about 2500) and how long: see `_learn_room`
HISS_AFTER_S = 60  # since his last word: nobody is talking with him
STALL_S = 1.5  # aplay has read nothing for this long: the USB device hangs
STREAM_BEHIND_S = 2.0  # a live source never plays later than this
# How loud a tune is, and while he talks. As loud as it is written, 32 of 76 calls to stop came through it, and so 54, more
# than through his voice (six test voices beside whirring motors in a simulated room; without a tune all of them).
TUNE, TUNE_BESIDE = 0.3, 0.15
# How loud he talks, in percent of as loud as he can. At NORMAL his voice is as it comes. Louder, its highest tops would not
# fit any more: above BEND they are bent, because cutting them off crackles. At LOUDEST that is one sample in a hundred.
NORMAL, SOFTEST, LOUDEST = 50, 5, 100
BEND = 20_000
# Half duplex: the microphone stays muted this long after his last word has left the speaker. Too short and he hears the
# end of his own "Yes" and answers it, on and on (2026-10-30, with buffers three times as long).
ECHO_TAIL_S = float(os.environ.get("TONYPI_ECHO_TAIL_S", "0.45"))
ECHO_GONE_S = 1.5  # this long after his last word there is nothing left to take out
DUPLEX = os.environ.get("TONYPI_VOICE_DUPLEX", "0") == "1"  # 1: the session hears on while he talks, like open_listeners
PREROLL_CHUNKS = 100  # 2 s from before the first word was noticed
KEPT_CHUNKS = 800  # 16 s: what somebody said when the line to his voice broke
HOLD_MAX_CHUNKS = 1500  # 30 s
# In a replay, silences over 0.2 s are skipped. A chunk is silent below max(QUIET_RMS, QUIET_FACTOR x the noise floor of
# the held audio (its 20th percentile)): the mic runs at full gain and its floor is far above digital silence.
QUIET_RMS, QUIET_FACTOR = 100.0, 1.6


def rms(chunk: bytes) -> float:
    x = np.frombuffer(chunk, np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


def mix(a: bytes, b: bytes) -> bytes:
    a, b = (np.frombuffer(x, np.int16).astype(np.int32) for x in (a, b))
    return np.clip(a + b, -32768, 32767).astype(np.int16).tobytes()


def louder(chunk: bytes, times: float) -> bytes:
    return (np.frombuffer(chunk, np.int16) * times).clip(-32768, 32767).astype(np.int16).tobytes()


def at(percent: float, x: np.ndarray) -> np.ndarray:
    """His voice, as loud as that."""
    if percent == NORMAL:
        return x
    y, room = np.abs(x * (percent / NORMAL)), 32767 - BEND
    return (np.sign(x) * np.where(y > BEND, BEND + room * np.tanh((y - BEND) / room), y)).astype(np.int16)


def mic_gain(db: int) -> bool:
    """Set the microphone's own gain. Returns whether it could be."""
    card = ALSA_DEV.replace("plughw:", "hw:").split(",")[0]
    try:
        subprocess.run(["amixer", "-q", "-D", card, "cset", "name=Mic Capture Volume", str(db * 16)], check=True,
                       timeout=2, capture_output=True)
        return True
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("the microphone keeps its gain: %s", e)
        return False


def hiss() -> np.ndarray:
    """All that a voice can have in it, at once, as soft as a breath."""
    n = int(HISS_S * OUT_RATE)
    x = np.fft.rfft(np.random.default_rng(0).normal(0, 1, n))
    x[:int(100 * HISS_S)] = x[int(7500 * HISS_S):] = 0
    x = np.fft.irfft(x, n) * np.interp(np.arange(n), [0, 0.3 * OUT_RATE, n - 0.3 * OUT_RATE, n], [0, 1, 1, 0])
    return (x * HISS / x.std()).astype(np.int16)


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or not len(x):
        return x
    n = int(round(len(x) * dst / src))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x.astype(np.float32)).astype(np.int16)


class Speaker(threading.Thread):
    """aplay, kept running and never more than its short buffer ahead. When it hangs or dies it is started again and what
    was waiting is dropped: words that could not be heard in time must not come minutes later."""

    def __init__(self) -> None:
        super().__init__(name="speaker", daemon=True)
        self.lock = threading.Lock()
        self.percent = NORMAL  # how loud
        self.queue = bytearray()
        self.live = bytearray()
        self.given: collections.deque[bytes] = collections.deque(maxlen=50)  # for the echo canceller
        self.until = NEVER  # when his last word leaves the speaker
        self.tune, self.tune_until = np.zeros(0, np.int16), NEVER  # what is left of it, and when it is over
        self._tune_loud = TUNE
        self.spoken_s = 0.0
        self.cuts = 0  # times he was made to stop
        self.starts = 0
        self.failures = 0  # openings in a row that led to nothing
        self._last = 0  # the last sample of the 24 kHz speech before this piece

    # ---- what to play --------------------------------------------------------------------------------------------

    def say(self, pcm: bytes | np.ndarray, rate: int = OUT_RATE, percent: float | None = None) -> None:
        """More of his speech, after what is still waiting."""
        x = np.frombuffer(pcm, np.int16) if isinstance(pcm, (bytes, bytearray)) else pcm
        if not len(x):
            return
        x = at(percent or self.percent, x)
        if rate * 2 == OUT_RATE:  # the usual case: twice the samples, joined smoothly to the piece before
            out = np.empty(2 * len(x), np.int16)
            out[1::2] = x
            out[0::2] = (np.concatenate(([self._last], x[:-1])).astype(np.int32) + x) >> 1
            self._last = int(x[-1])
            x = out
        x = resample(x, rate, OUT_RATE) if rate not in (OUT_RATE, OUT_RATE // 2) else x
        with self.lock:
            self.queue += x.astype(np.int16).tobytes()
            self._heard_until(len(self.queue), len(x))

    def stream(self, pcm: np.ndarray) -> None:
        """A live source at 48 kHz that never stops, silence included (WebRTC)."""
        pcm = at(self.percent, pcm)
        with self.lock:
            self.live += pcm.tobytes()
            del self.live[:max(0, len(self.live) - int(STREAM_BEHIND_S * OUT_RATE) * 2)]
            if np.abs(pcm).max(initial=0) > 300:
                self._heard_until(len(self.live), len(pcm))

    def play(self, tune: np.ndarray) -> None:
        """A tune at 48 kHz, from now on and beside what he says: softer as long as he talks."""
        with self.lock:
            self.tune, self.tune_until = tune, time.monotonic() + len(tune) / OUT_RATE + SPEAKER_S

    def end_tune(self) -> None:
        with self.lock:
            self.tune = (self.tune[:OUT_RATE // 50] * np.linspace(1, 0, min(len(self.tune), OUT_RATE // 50))).astype(np.int16)
            self.tune_until = min(self.tune_until, time.monotonic() + SPEAKER_S)

    def cut(self, after: float = NEVER) -> None:
        """Stop talking, or say only what is to be heard until `after`."""
        with self.lock:
            self.cuts += after < time.monotonic()
            self.live.clear()
            del self.queue[max(0, len(self.queue) - 2 * int(max(0.0, self.until - after) * OUT_RATE)):]
            self.until = min(self.until, max(after, time.monotonic() + SPEAKER_S))

    @property
    def gone(self) -> bool:
        """Is there no sound card that plays? It is tried again every second."""
        return self.failures > 1

    def _heard_until(self, waiting: int, samples: int) -> None:
        self.until = time.monotonic() + waiting / 2 / OUT_RATE + SPEAKER_S
        self.spoken_s += samples / OUT_RATE

    def next(self) -> bytes:
        """The next 20 ms."""
        with self.lock:
            a, b = bytes(self.queue[:OUT_BYTES]), bytes(self.live[:OUT_BYTES])
            del self.queue[:OUT_BYTES], self.live[:OUT_BYTES]
            tune, self.tune = self.tune[:OUT_RATE // 50], self.tune[OUT_RATE // 50:]
        out = SILENCE
        for piece in filter(None, (a, b)):
            piece = piece.ljust(OUT_BYTES, b"\0")
            out = piece if out is SILENCE else mix(out, piece)
        if len(tune):  # between two of his words it does not swell at once
            was, self._tune_loud = self._tune_loud, TUNE_BESIDE if a or b else min(TUNE, self._tune_loud + 0.01)
            loud = min(1.0, self.percent / NORMAL)  # and never so loud that it covers a "stop"
            tune = (tune * np.linspace(was, self._tune_loud, len(tune)) * loud).astype(np.int16)
            out = mix(out, tune.tobytes().ljust(OUT_BYTES, b"\0"))
        return out

    # ---- the sound card ------------------------------------------------------------------------------------------

    @staticmethod
    def open() -> subprocess.Popen:
        return subprocess.Popen(["aplay", "-q", "-D", ALSA_DEV, "-f", "S16_LE", "-r", str(OUT_RATE), "-c", "1", "-t",
                                 "raw", "--buffer-time=100000", "--period-time=20000"], stdin=subprocess.PIPE)

    def run(self) -> None:
        while True:
            self.failures += 1
            try:
                proc = self.open()
            except OSError as e:
                log.warning("no speaker: %s", e)
                time.sleep(1.0)
                continue
            self.starts += 1
            log.warning("speaker stopped (%s); opening it again", self._feed(proc))
            proc.kill()
            proc.wait()
            self.cut()
            self.end_tune()
            time.sleep(1.0)

    def _feed(self, proc: subprocess.Popen) -> str:
        """Hand over the next 20 ms whenever aplay has taken the last ones. Returns what went wrong."""
        fd, taken_t, given = proc.stdin.fileno(), time.monotonic(), False
        while (code := proc.poll()) is None:
            try:
                if struct.unpack("i", fcntl.ioctl(fd, termios.FIONREAD, bytes(4)))[0] < OUT_BYTES:
                    if given:
                        self.failures = 0
                    os.write(fd, piece := self.next())
                    self.given.append(piece)
                    given = True
                    taken_t = time.monotonic()
                elif time.monotonic() - taken_t > STALL_S:
                    return "it hangs"
                else:
                    time.sleep(0.005)
            except OSError as e:
                return str(e)
        return f"aplay exit {code}"


class Audio:
    def __init__(self) -> None:
        self.speaker = Speaker()
        self.echo = Echo(self.speaker.given)
        self.mic_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=50)
        self.mic_listeners: list = []  # callables that get every chunk, silence while he talks
        self.open_listeners: list = []  # ... and what is left without his voice while he talks
        self.mic_db, self.louder = MIC_DB, 1.0  # the microphone's own gain, and what it is short of
        self.mic_starts = 0
        self.learned = 0, 0  # the starts of the microphone and of the loudspeaker since which he knows the room
        self.clipped = 0  # pieces in which he was too loud for it
        self.inject = bytearray()  # tests: takes the place of the microphone; while he talks it is added to it
        self.mic_chunks = self.sent_chunks = 0
        self.ring: collections.deque[bytes] = collections.deque(maxlen=KEPT_CHUNKS)  # for the next hold
        self.open_ring: collections.deque[bytes] = collections.deque(maxlen=PREROLL_CHUNKS)
        self.words_ring: collections.deque[bool] = collections.deque(maxlen=PREROLL_CHUNKS)  # is somebody else in it?
        self.whirrs = False  # his servos are to be heard: what there is besides his voice is not somebody else
        self.hold: collections.deque[bytes] | None = None  # the microphone since shortly before he was woken
        self.hold_released = False  # ... and the session is ready for it
        self.hold_open = False  # ... and it goes on while he talks (let_in)
        self.voice_t = NEVER  # he began to talk
        self.began_t = self.let_in_t = NEVER  # ... or to play; somebody who talks over him was let in
        self.shut = False
        self.began_n = 0  # the piece from the microphone at which he began
        self.replay_done_t = NEVER  # when a replay last caught up with the live microphone
        self.replay = {"held": 0, "sent": 0, "skipped": 0, "t0": 0.0}  # the last one, for the log and status
        self._talked = self._played = self._sounded = False  # during the last chunk
        self._quiet_run, self._quiet_rms = 0, QUIET_RMS
        self._lead, self._speed = 0, 1.5

    async def start(self) -> None:
        self.speaker.start()
        await self._open_mic()
        self._mic = asyncio.create_task(self._read_mic())  # nobody else holds on to it

    # ---- his own voice -------------------------------------------------------------------------------------------

    @property
    def voice_until(self) -> float:
        return self.speaker.until

    @property
    def talking(self) -> bool:
        """He talks, or the room still rings with it."""
        return time.monotonic() < self.speaker.until + ECHO_TAIL_S

    @property
    def sounds_until(self) -> float:
        """When the last of his words and of his tune leaves the speaker."""
        return max(self.speaker.until, self.speaker.tune_until)

    @property
    def sounds(self) -> bool:
        """He talks or plays, or the room still rings with it: what the microphone picks up now is himself."""
        return time.monotonic() < self.sounds_until + ECHO_TAIL_S

    # ---- the microphone ------------------------------------------------------------------------------------------

    async def _open_mic(self) -> None:
        self.louder = 10 ** ((MIC_DB_MAX - self.mic_db) / 20) if await asyncio.to_thread(mic_gain, self.mic_db) else 1.0
        self.rec = await asyncio.create_subprocess_exec(
            "arecord", "-q", "-D", ALSA_DEV, "-f", "S16_LE", "-r", str(MIC_RATE), "-c", "1", "-t", "raw",
            "--buffer-time=200000", "--period-time=20000",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        self.mic_starts += 1
        asyncio.create_task(drain(self.rec.stderr, "arecord"))

    async def _turn_down(self) -> None:
        db = self.mic_db - MIC_DB_STEP
        if await asyncio.to_thread(mic_gain, db):
            log.info("he is too loud for his microphone: its gain goes from %d to %d dB", self.mic_db, db)
            self.mic_db, self.clipped, self.louder = db, 0, self.louder * 10 ** (MIC_DB_STEP / 20)
            self.echo.filter.way *= 10 ** (-MIC_DB_STEP / 20)

    def _learn_room(self) -> None:
        """What does the way from the loudspeaker to the microphone do to a sound? He hisses softly, once, whenever the sound
        card has been opened. From his answers alone the filter would need about ten to learn it: they are short, and a
        voice has few tones at a time. Until then he hears himself and not whoever talks over him."""
        starts = self.mic_starts, self.speaker.starts
        if starts != self.learned and all(starts) and not (self.speaker.failures or self.replaying) \
                and time.monotonic() - self.sounds_until > HISS_AFTER_S:
            self.learned = starts
            self.echo.filter.forget()
            self.speaker.say(hiss(), percent=NORMAL)

    async def _read_mic(self) -> None:
        """Never ends: when arecord does (device busy, USB hiccup) it is started again."""
        while True:
            try:
                buf = await self.rec.stdout.readexactly(MIC_CHUNK * 2)
            except (asyncio.IncompleteReadError, OSError) as e:
                log.warning("mic stopped (%s, arecord exit %s); opening it again", type(e).__name__, self.rec.returncode)
                while True:
                    await asyncio.sleep(0.5)
                    try:
                        await self._open_mic()
                        break
                    except OSError as e2:
                        log.warning("no microphone: %s", e2)
                continue
            self.on_chunk(buf)

    def on_chunk(self, buf: bytes) -> None:
        self.mic_chunks += 1
        if self.inject:
            said, self.inject[:] = bytes(self.inject[:len(buf)]).ljust(len(buf), b"\0"), self.inject[len(buf):]
            said = louder(said, 1 / self.louder)
            buf = mix(buf, said) if self.sounds else said
        if self.sounds and np.abs(np.frombuffer(buf, np.int16).astype(np.int32)).max() >= CLIPPED:
            self.clipped += 1
            if self.clipped == 10 and self.mic_db > MIC_DB_STEP:
                asyncio.create_task(self._turn_down())
        buf = clear = louder(self.echo.clean(buf, time.monotonic() < self.sounds_until + ECHO_GONE_S), self.louder)
        self._learn_room()
        now, talks, plays, sounds = time.monotonic(), self.talking, bool(len(self.speaker.tune)), self.sounds
        if talks and not self._talked:
            self.voice_t = now
        if sounds:
            if not self._sounded or plays and not self._played:
                self.began_t, self.began_n = now, self.mic_chunks
            if not (DUPLEX or self.let_in_t > self.began_t and now > self.sounds_until):
                buf = bytes(len(buf))
        self._talked, self._played, self._sounded = talks, plays, sounds
        for f, heard in [*((f, buf) for f in self.mic_listeners), *((f, clear) for f in self.open_listeners)]:
            try:
                f(heard)
            except Exception:
                log.exception("mic listener")
        self.ring.append(buf)
        self.open_ring.append(clear)
        self.words_ring.append(self.echo.gate.words and not self.whirrs)
        if self.hold is not None:
            self.hold.append(clear if self.hold_open else buf)
            if self.hold_released:
                return  # the session reads the hold until it has caught up
            buf = bytes(len(buf))  # it is not ready: what it would hear now is replayed later
        if self.mic_q.full():
            self.mic_q.get_nowait()
        self.mic_q.put_nowait(bytes(len(buf)) if self.shut else buf)

    # ---- holding it while a session starts -----------------------------------------------------------------------

    def start_hold(self, seconds: float = PREROLL_CHUNKS * CHUNK_S) -> None:
        """Keep the last seconds and everything from now on for the session that is starting. A hold that a session left
        behind unfinished is old: start over."""
        if self.hold is None or self.hold_released:
            self.hold = collections.deque(list(self.ring)[-max(1, round(seconds / CHUNK_S)):], maxlen=HOLD_MAX_CHUNKS)
            self.hold_released, self.hold_open, self._quiet_run = False, False, 0

    def let_in(self, seconds: float, speed: float = 1.5) -> None:
        """Somebody else talks: the session hears them from `seconds` ago on, although he may still be talking. What came
        before he began it has heard already."""
        n = min(round(seconds / CHUNK_S), self.mic_chunks - self.began_n)
        self.hold = collections.deque(list(self.open_ring)[-max(n, 1):], maxlen=HOLD_MAX_CHUNKS)
        self.hold_open, self._quiet_run, self.let_in_t = True, 0, time.monotonic()
        self.release_hold(speed=speed)
        self._quiet_rms = 0.0  # skip nothing: without his own voice, what is left of theirs can be as soft as silence

    def others_s(self) -> float:
        """Since he began to talk: for how long has somebody else been talking, who still does or did a moment ago? 0:
        nobody has."""
        words = itertools.islice(reversed(self.words_ring), self.mic_chunks - self.began_n)
        return others_since(words, round(max(0, time.monotonic() - self.sounds_until) / CHUNK_S)) * CHUNK_S

    @property
    def replaying(self) -> bool:
        """Held audio is still on its way into the session; someone's words may be in it."""
        return self.hold is not None

    def release_hold(self, lead: int = 0, speed: float = 1.5) -> None:
        """The session is ready: replay the held audio into it `speed` times as fast, after `lead` silent chunks."""
        if self.hold is None:
            return
        self.hold_released, self._lead, self._speed = True, lead, speed
        if self.hold:
            self._quiet_rms = max(QUIET_RMS, QUIET_FACTOR * float(np.percentile([rms(b) for b in self.hold], 20)))
        self.replay = {"held": len(self.hold), "sent": 0, "skipped": 0, "t0": time.monotonic(),
                       "quiet_rms": round(self._quiet_rms)}
        while not self.mic_q.empty():  # the silence from while it started
            self.mic_q.get_nowait()
        # The session is usually waiting in mic_q.get() already, and from now on the microphone feeds the hold: without
        # this one chunk that wait never ends and he is deaf (2026-10-30).
        self.mic_q.put_nowait(bytes(MIC_CHUNK * 2))

    def drop_hold(self) -> None:
        self.hold, self.hold_released = None, False

    async def next_chunk(self) -> bytes:
        """The next 20 ms for the voice session: held audio first, then live."""
        self.sent_chunks += 1
        while self.hold is not None and self.hold_released:
            if self._lead > 0:
                self._lead -= 1
                await asyncio.sleep(CHUNK_S)
                return bytes(MIC_CHUNK * 2)
            if not self.hold:
                r = self.replay
                log.info("replay caught up: %.1f s held, %.1f s sent, %.1f s silence skipped, in %.1f s (quiet < %s)",
                         r["held"] * CHUNK_S, r["sent"] * CHUNK_S, r["skipped"] * CHUNK_S,
                         time.monotonic() - r["t0"], r.get("quiet_rms"))
                self.replay_done_t = time.monotonic()
                self.drop_hold()
                break
            buf = self.hold.popleft()
            self._quiet_run = self._quiet_run + 1 if rms(buf) < self._quiet_rms else 0
            if self._quiet_run > 10:
                self.replay["skipped"] += 1
                continue
            self.replay["sent"] += 1
            await asyncio.sleep(CHUNK_S / self._speed)
            return buf
        return await self.mic_q.get()


async def drain(stream, name: str) -> None:
    """Log what a child process complains about; unread, its pipe would fill up and stall it. The same again only after a
    minute: with its microphone pulled out, arecord wrote 4500 lines in a moment."""
    told: dict[str, float] = {}
    async for line in stream:
        text, now = line.decode(errors="replace").strip(), time.monotonic()
        if now - told.get(what := re.sub(r"\d+", "", text), NEVER) > 60:
            told[what] = now
            log.warning("%s: %s", name, text)
