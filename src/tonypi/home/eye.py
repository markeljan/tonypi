"""A camera's live view, shared by everyone who wants to look: above all the desk camera that shows Tony from outside.

Blink has no local stream. Every live view goes through its cloud, ends after about five minutes, has holes when the
camera's Wi-Fi is weak, and a camera takes one viewer at a time. So there is one session, opened only while somebody
holds a watch, shared by everyone, opened again when it ends, and closed soon after the last watch runs out. The last
minutes stay in memory, still encoded, so any move can be cut out afterwards.

This is evidence for scoring, never input for a control loop.
"""

from __future__ import annotations

import itertools
import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import media
from .rtp import AccessUnit
from .sync import LagEstimator

log = logging.getLogger("tonypi.home.eye")

HOLE_S = 0.5  # pictures taken further apart than this: the rest never arrived


class NoPicture(RuntimeError):
    """There is no live picture for what was asked; the message says why."""


@dataclass
class EyeConfig:
    width: int = 960  # of the pictures handed out; clips keep the camera's own size
    fps: float = 10.0  # at most this many pictures a second are handed out
    ring_s: float = 240.0
    ring_bytes: int = 64 << 20
    linger_s: float = 20.0  # after the last watch: reopening costs seconds and another cloud session
    first_picture_s: float = 45.0  # Blink may take half a minute to wake a camera
    stall_s: float = 10.0
    still_s: float = 8.0  # an unchanging picture this long is a placeholder, not a camera
    max_watch_s: float = 1800.0
    daily_minutes: float = 120.0  # Blink may suspend accounts that stream far more than usual
    retry_s: tuple[float, ...] = (2, 5, 15, 45, 120, 300)
    blocked_s: float = 300.0  # wait after a refusal only the owner can fix
    setup_s: float = 10.0  # and while there is no camera in Homebridge at all


@dataclass
class Frame:
    t: float  # when it was taken (arrival minus the lag)
    arrived: float
    seq: int
    session: int
    image: np.ndarray  # BGR


@dataclass
class Picture:
    session: int
    ts: int  # 90 kHz; plus the session's offset it is the arrival time without jitter
    key: bool
    data: bytes


@dataclass
class Clip:
    mp4: bytes
    t0: float
    t1: float
    note: str = ""


@dataclass
class Session:
    n: int
    started: float
    first_picture_s: float | None = None
    live_s: float = 0.0  # seconds of moving pictures
    missed_s: float = 0.0  # seconds of which no picture ever arrived: a weak Wi-Fi, most often
    seconds: float = 0.0
    size: tuple[int, int] = (0, 0)
    pictures: int = 0
    lost: int = 0
    kbps: int = 0
    sound_rate: int = 16_000
    offset: float = 0.0
    ended: str = ""

    def at(self, ts: int) -> float:
        return ts / 90_000 + self.offset


class LiveEye:
    """open_stream(on_video, on_audio) opens the camera (hap.LiveStream). on_frame(Frame, meta) gets every handed-out
    live picture; on_event(topic, data) gets state changes."""

    def __init__(self, name: str, open_stream: Callable, config: EyeConfig | None = None,
                 on_frame: Callable[[Frame, dict], None] | None = None,
                 on_event: Callable[[str, dict], None] | None = None, state_file: Path | None = None) -> None:
        self.name, self.open_stream, self.cfg = name, open_stream, config or EyeConfig()
        self.on_frame, self.on_event, self.state_file = on_frame, on_event, state_file
        self.lag = LagEstimator()
        self.sessions: deque[Session] = deque(maxlen=20)
        self.session: Session | None = None
        self.problem = ""
        self._watches: dict[str, tuple[float, str]] = {}
        self._idle_since = 0.0
        self._state = "off"
        self._latest: Frame | None = None
        self._ring: deque[Picture] = deque()
        self._ring_size = 0
        self._sound: deque[tuple[Session, float, str, bytes]] = deque()
        self._motion: deque[tuple[Session, int, float]] = deque(maxlen=12_000)
        self._incoming: deque[AccessUnit] = deque()
        self._failures, self._retry_at = 0, 0.0
        self._today = self._load_today()
        self._cond = threading.Condition()
        self._closing = False
        self._thread = threading.Thread(target=self._run, name=f"eye-{name}", daemon=True)

    # ---- watching ------------------------------------------------------------------------------------------------

    def start(self) -> LiveEye:
        self._thread.start()
        return self

    def close(self) -> None:
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(15)

    def watch(self, seconds: float = 60.0, why: str = "", who: str = "someone") -> dict:
        """Keep the camera open for this long from now. Asking again extends it, never shortens it."""
        until = time.time() + max(1.0, min(float(seconds), self.cfg.max_watch_s))
        with self._cond:
            old = self._watches.get(who, (0.0, ""))
            self._watches[who] = (max(old[0], until), why or old[1])
            if self._retry_at - time.time() > 0 and self._failures <= 2:
                self._retry_at = 0.0  # somebody is waiting now: a short hold is not worth keeping
            self._cond.notify_all()
        return self.status()

    def release(self, who: str = "someone") -> None:
        with self._cond:
            self._watches.pop(who, None)
            self._cond.notify_all()

    def _watching(self) -> dict[str, tuple[float, str]]:
        now = time.time()
        self._watches = {k: v for k, v in self._watches.items() if v[0] > now}
        return self._watches

    def _wanted(self) -> bool:
        now = time.time()
        if self._watching():
            self._idle_since = 0.0
            return True
        if self.session is None:
            return False
        self._idle_since = self._idle_since or now
        return now - self._idle_since < self.cfg.linger_s

    # ---- reading -------------------------------------------------------------------------------------------------

    def status(self) -> dict:
        now = time.time()
        with self._cond:
            s, f = self.session, self._latest
            left = self._retry_at - now
            return {
                "state": self._state, "problem": self.problem,
                "picture_age_s": round(now - f.arrived, 2) if f and s and f.session == s.n else None,
                "watching": [{"who": k, "why": w, "for_s": round(t - now)} for k, (t, w) in self._watching().items()],
                "retry_in_s": round(left) if left > 0 and self._watches else None,
                "lag": asdict(self.lag.lag), "session": asdict(s) if s else None,
                "today": {"minutes": round(self._today["seconds"] / 60, 1), "limit": self.cfg.daily_minutes,
                          "sessions": self._today["sessions"]},
                "recent": [asdict(x) for x in list(self.sessions)[-5:]],
            }

    def frame(self, wait_s: float = 0.0, after: int = -1, max_age_s: float = 3.0) -> Frame:
        """The newest live picture, waiting up to wait_s for one newer than `after`."""
        deadline = time.time() + wait_s
        with self._cond:
            while True:
                f = self._latest
                if f and f.seq > after and time.time() - f.arrived <= max_age_s and self._state == "live":
                    return f
                left = deadline - time.time()
                if left <= 0 or self._closing:
                    raise NoPicture(self.problem or f"no live picture (the {self.name} camera is {self._state})")
                self._cond.wait(min(left, 0.5))

    def seen_until(self, t: float, wait_s: float) -> bool:
        """Wait until the picture has come as far as t. It stops for a second or two at times and then catches up."""
        def come() -> bool:
            s, newest = self.session, self._ring[-1] if self._ring else None
            return bool(s and newest and newest.session == s.n and s.at(newest.ts) - self.lag.lag.seconds >= t)
        with self._cond:
            return self._cond.wait_for(come, max(0.0, wait_s))

    def last(self, seconds: float) -> tuple[float, float]:
        """The newest `seconds` that have arrived, as the time span they show."""
        with self._cond:
            s = self.session or (self.sessions[-1] if self.sessions else None)
            newest = self._ring[-1] if self._ring else None
        if s is None or newest is None or newest.session != s.n:
            raise NoPicture(self.problem or f"nobody was watching the {self.name} camera")
        t1 = s.at(newest.ts) - self.lag.lag.seconds
        return t1 - seconds, t1

    def record(self, seconds: float, wait_s: float = 45.0) -> tuple[float, float]:
        """Watch for `seconds` from the next live picture on; the time span it shows."""
        first = f = self.frame(wait_s)
        while f.t - first.t < seconds:
            f = self.frame(wait_s, f.seq)
        return first.t, f.t

    def _part(self, t0: float, t1: float) -> tuple[Session, list[Picture]]:
        """The pictures taken from t0 to t1, from the keyframe before, all of one session."""
        a0, a1 = t0 + self.lag.lag.seconds, t1 + self.lag.lag.seconds
        with self._cond:
            ring = list(self._ring)
            known = {x.n: x for x in [*self.sessions, self.session] if x}
        inside: dict[int, int] = {}
        for p in ring:
            if p.session in known and a0 <= known[p.session].at(p.ts) <= a1:
                inside[p.session] = inside.get(p.session, 0) + 1
        if not inside:
            raise NoPicture(self._why_nothing(ring, known, a0, a1))
        s = known[max(inside, key=inside.get)]
        part = [p for p in ring if p.session == s.n and s.at(p.ts) <= a1]
        keys = [i for i, p in enumerate(part) if p.key]
        if not keys:
            raise NoPicture("no whole picture arrived in that time")
        return s, part[max((i for i in keys if s.at(part[i].ts) <= a0), default=keys[0]):]

    def _why_nothing(self, ring: list[Picture], known: dict[int, Session], a0: float, a1: float) -> str:
        times = [known[p.session].at(p.ts) for p in ring if p.session in known]
        if not times:
            return self.problem or f"nobody was watching the {self.name} camera then"
        if a1 > times[-1]:
            return f"that has not arrived yet (the picture runs {self.lag.lag.seconds:.1f} s behind)"
        if a0 < times[0]:
            return f"that is gone: only the last {time.time() - times[0]:.0f} s are kept"
        return f"the {self.name} camera was between two live views then"

    def clip(self, t0: float, t1: float, sound: bool = True) -> Clip:
        """An MP4 of what the camera saw from t0 to t1 (epoch seconds). It starts at the keyframe before t0."""
        s, part = self._part(t0, t1)
        lag, first, last = self.lag.lag.seconds, s.at(part[0].ts), s.at(part[-1].ts)
        heard = self._heard(first - 0.2, last + 0.2, s) if sound else []
        samples = media.pcm([(x[1], x[3]) for x in heard], heard[0][2], s.sound_rate) if heard else None
        data = media.mp4([(p.ts, p.key, p.data) for p in part], s.size, samples, heard[0][1] - first if heard else 0)
        note = "" if first - lag <= t0 + 0.1 else f"starts {first - lag - t0:.1f} s late"
        return Clip(data, first - lag, last - lag, note)

    def frames(self, t0: float, t1: float, n: int = 9, width: int = 960) -> list[tuple[float, np.ndarray]]:
        """n pictures spread evenly over what the camera saw from t0 to t1."""
        s, part = self._part(t0, t1)
        lag = self.lag.lag.seconds
        wanted = [p.ts for p in part if s.at(p.ts) >= t0 + lag] or [part[-1].ts]
        picks = {wanted[round(i)] for i in np.linspace(0, len(wanted) - 1, min(n, len(wanted)))}
        decoder, out = media.VideoDecoder(), []
        for p in part:
            out += [(s.at(f.pts) - lag, media.bgr(f, width)) for f in decoder.decode(p.data, p.ts) if f.pts in picks]
        return out

    def holes(self, t0: float, t1: float) -> list[tuple[float, float]]:
        """When between t0 and t1 no picture came."""
        s, part = self._part(t0, t1)
        lag = self.lag.lag.seconds
        times = [t0, *(t for p in part if t0 < (t := s.at(p.ts) - lag) < t1), t1]
        return [(a, b) for a, b in itertools.pairwise(times) if b - a > HOLE_S]

    def _heard(self, a0: float, a1: float, s: Session | None = None) -> list[tuple[Session, float, str, bytes]]:
        """The sound frames that arrived from a0 to a1, all of one session (the last, if none is given)."""
        with self._cond:
            found = [x for x in self._sound if a0 <= x[1] <= a1 and s in (None, x[0])]
        return [x for x in found if x[0] is found[-1][0] and x[2] == found[-1][2]]

    def sound(self, t0: float, t1: float) -> tuple[np.ndarray, int]:
        """What the camera heard from t0 to t1: 16-bit mono samples and their rate, silent where nothing arrived."""
        lag = self.lag.lag.seconds
        heard = self._heard(t0 + lag, t1 + lag)
        if not heard:
            raise NoPicture("no sound arrived in that time (sound must be on for this camera in the Blink app and in "
                            "the plugin's settings)")
        return media.pcm([(x[1], x[3]) for x in heard], heard[0][2], heard[0][0].sound_rate, t0 + lag)

    def moved(self, t0: float, t1: float) -> dict:
        """Tony's body moved from t0 to t1 (epoch seconds): use it to measure how far the picture runs behind."""
        with self._cond:
            motion = [(s.at(ts), share) for s, ts, share in self._motion]
        return asdict(self.lag.moved(t0, t1, motion))

    # ---- the session ---------------------------------------------------------------------------------------------

    def _run(self) -> None:
        while not self._closing:
            with self._cond:
                if not self._watching():
                    self._set_state("off")
                    self._cond.wait(1.0)
                    continue
                if self._today["seconds"] >= self.cfg.daily_minutes * 60 and self._today["day"] == _day():
                    self.problem = (f"today's {self.cfg.daily_minutes:.0f} minutes of live view are used up "
                                    f"(daily_minutes in the home settings)")
                    self._set_state("blocked")
                    self._cond.wait(5.0)
                    continue
                left = self._retry_at - time.time()
                if left > 0:
                    self._set_state("waiting")
                    self._cond.wait(min(left, 1.0))
                    continue
            try:
                self._one_session()
            except Exception:
                log.exception("%s camera session", self.name)
                self._failed(f"the {self.name} camera failed; see journalctl -u tonypi-home")

    def _set_state(self, state: str) -> None:
        if state != self._state:
            self._state = state
            if self.on_event:
                self.on_event("home.eye", {"eye": self.name, "state": state, "problem": self.problem})

    def _failed(self, problem: str, hold_s: float | None = None) -> None:
        steps = self.cfg.retry_s
        with self._cond:
            self.problem = problem
            if hold_s is None:
                hold_s = steps[min(self._failures, len(steps) - 1)]
                self._failures += 1
            self._retry_at = time.time() + hold_s
        log.warning("%s camera: %s (next try in %.0f s)", self.name, problem, self._retry_at - time.time())

    def _on_video(self, au: AccessUnit) -> None:
        with self._cond:
            self._incoming.append(au)
            self._cond.notify_all()

    def _on_audio(self, t: float, codec: str, frame: bytes) -> None:
        with self._cond:
            if self.session:
                self._sound.append((self.session, t, codec, frame))
            while self._sound and t - self._sound[0][1] > self.cfg.ring_s:
                self._sound.popleft()

    def _one_session(self) -> None:
        cfg, now = self.cfg, time.time()
        self._roll_day()
        with self._cond:
            s = self.session = Session(self._today["count"] + 1, now)
            self._today["count"] += 1
            self._today["sessions"] += 1
            self._incoming.clear()
            self._idle_since = 0.0
            self._set_state("opening")
        self.lag.new_session()
        try:
            stream = self.open_stream(self._on_video, self._on_audio)
        except Exception as e:
            s.ended, code = f"did not open: {e}", getattr(e, "code", "")
            self._end_session(s)
            self._failed(str(e), cfg.blocked_s if code in ("refused", "off") else cfg.setup_s if code == "setup"
                         else None)
            return
        s.sound_rate = stream.sound_rate
        try:
            s.ended = self._watch_stream(s, stream)
        finally:
            stream.stop()
            s.lost, s.kbps = stream.lost, round(stream.bytes * 8 / 1000 / max(1.0, time.time() - s.started))
            self._end_session(s)
        if s.ended == "nobody is watching":
            self._failures, self.problem = 0, ""
        elif s.ended == "still":
            self._failed("Homebridge sends an old still picture instead of live video, so it got no live view it can "
                         "play from the camera's cloud", cfg.retry_s[-1])
        elif s.ended == "no picture":
            self._failed(f"the camera opened but sent no picture within {cfg.first_picture_s:.0f} s")
        elif s.live_s >= 20:  # the usual end after minutes: open the next one straight away
            self._failures, self.problem = 0, ""
            self._retry_at = time.time() + cfg.retry_s[0]
        else:
            self._failed("the live view ended after a few seconds")

    def _end_session(self, s: Session) -> None:
        s.seconds = round(time.time() - s.started, 1)
        s.live_s = round(s.live_s, 1)
        with self._cond:
            self.session = None
            self.sessions.append(s)
            self._today["seconds"] += s.seconds if s.pictures else 0.0
            self._cond.notify_all()
        self._save_today()
        log.info("%s camera session %d: %.0f s, %d pictures %dx%d, %d kbit/s, %d packets lost, %.0f s without a picture, "
                 "ended: %s", self.name, s.n, s.seconds, s.pictures, *s.size, s.kbps, s.lost, s.missed_s, s.ended)

    def _watch_stream(self, s: Session, stream) -> str:
        """Decode and hand out pictures until the session is over; the reason it ended."""
        cfg, decoder = self.cfg, media.VideoDecoder()
        fine = coarse = None
        changed_at = next_out = asked_at = 0.0  # changed_at: the last picture that differs from the one before
        while True:
            with self._cond:
                if self._closing:
                    return "closing"
                if not self._wanted():
                    return "nobody is watching"
                if not self._incoming:
                    self._cond.wait(0.25)
                self._catch_up(s)
                units = list(self._incoming)
                self._incoming.clear()
            now = time.time()
            if self._today["seconds"] + now - s.started > cfg.daily_minutes * 60:
                return "daily limit"
            if not units:
                silent = now - max(stream.last_at, s.started)
                if not s.pictures and silent > cfg.first_picture_s:
                    return "no picture"
                if s.pictures and silent > cfg.stall_s:
                    return "the camera stopped sending"
                if silent > 1.5 and now - asked_at > 1.5:
                    asked_at = now
                    if stream.ended():
                        return f"the live view ended after {now - s.started:.0f} s" if s.pictures else "no picture"
                continue
            for au in units:
                self._remember(s, au)
                if au.after_loss:
                    continue
                for f in decoder.decode(au.data, au.ts):
                    ts = f.pts if f.pts is not None else au.ts
                    t = s.at(ts)
                    if not s.pictures:
                        s.first_picture_s, s.size = round(now - s.started, 2), (f.width, f.height)
                        changed_at = t
                        if s.size == stream.placeholder:
                            return "still"
                    s.pictures += 1
                    was_fine, was_coarse = fine, coarse
                    fine, coarse = media.luma(f, 2).copy(), media.luma(f, max(1, f.width // 160)).astype(np.int16)
                    if was_fine is None or was_fine.shape != fine.shape:
                        continue  # one picture proves nothing: a camera's next one differs, a placeholder's does not
                    if not np.array_equal(was_fine, fine):
                        changed_at = t
                    self._motion.append((s, ts, float((np.abs(coarse - was_coarse) > 12).mean())))
                    if t - changed_at > cfg.still_s and s.live_s < cfg.still_s:
                        return "still"
                    if t - changed_at > 2.0:
                        self._set_state("still")
                    elif t >= next_out:
                        next_out = max(next_out + 1 / cfg.fps, t - 0.5 / cfg.fps)
                        self._hand_out(s, t, now, f)

    def _catch_up(self, s: Session) -> None:
        """If decoding fell seconds behind (the Pi is busy), go on from the newest keyframe."""
        if len(self._incoming) > 60:
            for _ in range(max((i for i, au in enumerate(self._incoming) if au.key), default=0)):
                self._remember(s, self._incoming.popleft())

    def _remember(self, s: Session, au: AccessUnit) -> None:
        with self._cond:
            s.offset = au.offset
            if s.pictures > 1 and (gap := (au.ts - self._ring[-1].ts) / 90_000) > HOLE_S:  # the first one may be old
                s.missed_s = round(s.missed_s + gap, 2)
            self._ring.append(Picture(s.n, au.ts, au.key and not au.after_loss, au.data))
            self._ring_size += len(au.data)
            while self._ring_size > self.cfg.ring_bytes or self._too_old(self._ring[0], s, au.ts):
                self._ring_size -= len(self._ring.popleft().data)

    def _too_old(self, p: Picture, s: Session, ts: int) -> bool:
        if p.session == s.n:
            return ts - p.ts > self.cfg.ring_s * 90_000
        return s.at(ts) - next((x.at(p.ts) for x in self.sessions if x.n == p.session), 0.0) > self.cfg.ring_s

    def _hand_out(self, s: Session, t: float, now: float, picture) -> None:
        image, lag = media.bgr(picture, self.cfg.width), self.lag.lag
        with self._cond:
            last = self._latest
            f = Frame(t - lag.seconds, now, last.seq + 1 if last else 1, s.n, image)
            if last and last.session == s.n:
                s.live_s += min(1.0, max(0.0, f.t - last.t))
            self._latest, self.problem = f, ""
            self._set_state("live")
            self._cond.notify_all()
        if self.on_frame:
            self.on_frame(f, {"live": True, "lag_s": lag.seconds, "lag": lag.source, "session": s.n,
                              "camera_size": list(s.size)})

    # ---- the daily budget ----------------------------------------------------------------------------------------

    def _load_today(self) -> dict:
        fresh = {"day": _day(), "seconds": 0.0, "sessions": 0, "count": 0}
        try:
            old = json.loads(self.state_file.read_text()) if self.state_file else {}
        except (OSError, ValueError):
            old = {}
        fresh["count"] = int(old.get("count", 0))
        return {**fresh, **old} if old.get("day") == fresh["day"] else fresh

    def _roll_day(self) -> None:
        if self._today["day"] != _day():
            self._today = {"day": _day(), "seconds": 0.0, "sessions": 0, "count": self._today["count"]}

    def _save_today(self) -> None:
        if self.state_file:
            try:
                self.state_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.state_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(self._today))
                tmp.replace(self.state_file)
            except OSError as e:
                log.warning("could not save %s: %s", self.state_file, e)


def _day() -> str:
    return time.strftime("%Y-%m-%d")
