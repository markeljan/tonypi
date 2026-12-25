"""Tony's senses in shared memory: every body sample and every camera frame, read without asking anyone.

    from tonypi.core.feed import BodyFeed, Eye, EyeWriter

    body = BodyFeed()
    s = body.latest()                 # newest BodyState (100 Hz), or None if tonyd never ran; s.age() says how old
    for s in body.stream(): ...       # every sample, in order
    a = body.window(2.0)              # the last 2 s as a numpy array: a["tilt"], a["joints"][:, 4]

    f = Eye("head").latest()          # newest Frame: f.bgr, f.t, f.meta, f.jpeg()
    f = Eye("desk").next(f.seq)       # wait for a newer one
    EyeWriter("desk", 1280, 720).write(bgr, t=capture_time)   # any process may add an eye

One writer per file (enforced), any number of readers, no locks: the writer fills the next slot of a ring and then
moves the head on. A reader copies a slot and checks its sequence number (and, for body samples, its CRC) afterwards,
so it never sees half a sample. Reading the newest body sample takes about 10 us, a 640x480 frame about 0.2 ms.
"""

from __future__ import annotations

import fcntl
import json
import math
import mmap
import os
import struct
import time
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .paths import run_dir

_HEAD = struct.Struct("<8sIIQ")  # magic, slot bytes, slots, records written so far
_HEAD_BYTES = 64
_SLOT = struct.Struct("<QII")  # sequence number (1, 2, ...; 0 = being written), payload bytes, crc32 (0 = not checked)
_MAGIC = b"TONYFED2"  # another number whenever a record holds something else: nobody reads the new ones the old way


class RingWriter:
    def __init__(self, path: Path, payload_bytes: int, slots: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.slots = path, slots
        self._slot_bytes = (_SLOT.size + payload_bytes + 63) // 64 * 64
        size = _HEAD_BYTES + self._slot_bytes * slots
        self._lock = open(path.with_name(path.name + ".lock"), "w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            self._lock.close()
            raise RuntimeError(f"{path} already has a writer") from e
        if not self._same_shape(size):  # new file, then swap: a reader never maps a half-made one
            tmp = path.with_name(path.name + ".new")
            with open(tmp, "wb") as f:
                f.write(_HEAD.pack(_MAGIC, self._slot_bytes, slots, 0))
                f.truncate(size)
            tmp.chmod(0o664)
            tmp.replace(path)
        with open(path, "r+b") as f:
            self._map = mmap.mmap(f.fileno(), size)
        self.count = _HEAD.unpack_from(self._map)[3]  # numbering goes on after a restart

    def _same_shape(self, size: int) -> bool:
        try:
            with open(self.path, "rb") as f:
                head = f.read(_HEAD.size)
            return self.path.stat().st_size == size and _HEAD.unpack(head)[:3] == (_MAGIC, self._slot_bytes, self.slots)
        except (OSError, struct.error):
            return False

    def write(self, *parts, check: bool = False) -> int:
        """Store one record made of `parts` (bytes-like); returns its sequence number."""
        seq = self.count + 1
        at = _HEAD_BYTES + ((seq - 1) % self.slots) * self._slot_bytes
        m = self._map
        _SLOT.pack_into(m, at, 0, 0, 0)
        pos, crc = at + _SLOT.size, 0
        for part in parts:
            m[pos:pos + len(part)] = part
            pos += len(part)
            if check:
                crc = zlib.crc32(part, crc)
        _SLOT.pack_into(m, at, seq, pos - at - _SLOT.size, crc)
        self.count = seq
        struct.pack_into("<Q", m, 16, seq)
        return seq

    def close(self) -> None:
        self._map.close()
        self._lock.close()


class RingReader:
    """Follows a ring, also across the writer's restarts."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._map: mmap.mmap | None = None
        self._ino = self._slot_bytes = self.slots = 0
        self._look_at = 0.0

    def _attach(self) -> bool:
        """Map the file if it is new or was replaced. Checked at most every 0.2 s while nothing arrives."""
        now = time.monotonic()
        if now < self._look_at:
            return self._map is not None
        self._look_at = now + 0.2
        try:
            with open(self.path, "rb") as f:
                ino = os.fstat(f.fileno()).st_ino
                if self._map is not None and ino == self._ino:
                    return True
                magic, slot_bytes, slots, _ = _HEAD.unpack(f.read(_HEAD.size))
                if magic != _MAGIC:
                    return False
                self._map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                self._ino, self._slot_bytes, self.slots = ino, slot_bytes, slots
                return True
        except (OSError, struct.error, ValueError):
            return self._map is not None

    def head(self) -> int:
        """Sequence number of the newest record (0 = none yet)."""
        if self._map is None and not self._attach():
            return 0
        return struct.unpack_from("<Q", self._map, 16)[0]

    def recheck(self) -> None:
        """Nothing new is arriving: did a new writer replace the file?"""
        self._attach()

    def read(self, seq: int) -> bytearray | None:
        """Record `seq`, or None when it was already overwritten."""
        m = self._map
        if m is None or seq < 1:
            return None
        at = _HEAD_BYTES + ((seq - 1) % self.slots) * self._slot_bytes
        start = at + _SLOT.size
        for _ in range(3):  # on the Pi's processor another core can see the new head a moment before the sample itself
            got, size, crc = _SLOT.unpack_from(m, at)
            if got != seq or size > self._slot_bytes - _SLOT.size:
                continue
            with memoryview(m) as view:
                data = bytearray(view[start:start + size])
            if struct.unpack_from("<Q", m, at)[0] == seq and (not crc or zlib.crc32(data) == crc):
                return data
        return None

    def latest(self) -> tuple[int, bytearray] | None:
        for _ in range(3):
            head = self.head()
            for seq in (head, head - 1):
                if (data := self.read(seq)) is not None:
                    return seq, data
            if not head:
                return None
        return None


# ---- the body -------------------------------------------------------------------------------------------------------

UNKNOWN = 0xFFFF  # a joint that has not been read yet, or has no target (limp)
MODES = ("active", "awake", "resting")
FLAGS = ("busy", "latched", "lying", "asleep", "falling", "held", "limp", "draining", "kneeling", "sitting")

# (field, struct code, how many). The struct layout and the numpy dtype both come from this table.
_BODY = (("seq", "Q", 1), ("t", "d", 1), ("mono", "d", 1), ("acc", "f", 3), ("gyro", "f", 3), ("up", "f", 3),
         ("tilt", "f", 1), ("tilt_rate", "f", 1), ("heading", "f", 1), ("place", "f", 3), ("joints", "H", 16),
         ("joint_age", "f", 16), ("goals", "H", 16), ("temps", "B", 16), ("head", "f", 2), ("battery_mv", "H", 1),
         ("flags", "H", 1), ("mode", "B", 1), ("idle_s", "f", 1), ("job", "I", 1), ("move", "32s", 1))
_PACK = struct.Struct("<" + "".join(c if n == 1 else f"{n}{c}" for _, c, n in _BODY))
_NP = {"Q": "<u8", "d": "<f8", "f": "<f4", "H": "<u2", "B": "u1", "I": "<u4", "32s": "S32"}
BODY_DTYPE = np.dtype([(name, _NP[c]) if n == 1 else (name, _NP[c], (n,)) for name, c, n in _BODY])
assert BODY_DTYPE.itemsize == _PACK.size


@dataclass(slots=True)
class BodyState:
    """One body sample. Board axes: upright, up = (-1, 0, 0). Joints are bus servo counts 0..1000 in motion space
    (calibration trim removed), index = servo id - 1; `lab.calibration` turns them into degrees."""

    seq: int = 0
    t: float = 0.0  # wall clock, epoch seconds
    mono: float = 0.0  # CLOCK_MONOTONIC
    acc: tuple = (-1.0, 0.0, 0.0)  # g
    gyro: tuple = (0.0, 0.0, 0.0)  # deg/s, bias removed
    up: tuple = (-1.0, 0.0, 0.0)  # which way is up (unit vector; gyro + accelerometer fused)
    tilt: float = 0.0  # degrees from upright
    tilt_rate: float = 0.0  # deg/s, + = tipping over further
    heading: float = 0.0  # degrees turned since start, + = left; drifts slowly, use differences
    place: tuple = (0.0, 0.0, 0.0)  # metres ahead of where his cables were laid out, to the left of it, degrees turned there
    joints: tuple = (UNKNOWN,) * 16  # measured
    joint_age: tuple = (math.inf,) * 16  # seconds since each was measured
    goals: tuple = (UNKNOWN,) * 16  # where each was last told to go
    temps: tuple = (0,) * 16  # servo temperature, deg C; 0 = not read yet
    head: tuple = (math.nan, math.nan)  # commanded pan (+ left), tilt (+ up) in degrees; the neck has no feedback
    battery_mv: int = 0  # 0 = not reported yet
    flags: int = 0
    mode_id: int = 1
    idle_s: float = 0.0  # since the last move, touch or word
    job: int = 0  # running job, 0 = none
    move: str = ""  # its name

    def age(self) -> float:
        return time.monotonic() - self.mono

    @property
    def mode(self) -> str:
        """active = moving or in touch with someone, awake = nothing going on, resting = quiet for long, or asleep."""
        return MODES[self.mode_id]

    busy = property(lambda s: bool(s.flags & 1))
    latched = property(lambda s: bool(s.flags & 2), doc="the user said stop; nothing moves until they ask again")
    lying = property(lambda s: bool(s.flags & 4))
    asleep = property(lambda s: bool(s.flags & 8))
    falling = property(lambda s: bool(s.flags & 16))
    held = property(lambda s: bool(s.flags & 32), doc="somebody is handling him")
    limp = property(lambda s: bool(s.flags & 64), doc="servo torque is off")
    draining = property(lambda s: bool(s.flags & 128), doc="plugged in, and his battery goes down all the same")
    kneeling = property(lambda s: bool(s.flags & 256), doc="on his knees: both hands are free, his legs carry nothing")
    sitting = property(lambda s: bool(s.flags & 512), doc="on the floor, both hands beside him")

    def to_dict(self) -> dict:
        """Everything as plain JSON values."""
        out = {name: getattr(self, name) for name in self.__slots__ if name not in ("flags", "mode_id")}
        out = {k: [None if isinstance(x, float) and not math.isfinite(x) or x == UNKNOWN else x for x in v]
               if isinstance(v, tuple) else v for k, v in out.items()}
        return {**out, "mode": self.mode, **{f: bool(self.flags >> i & 1) for i, f in enumerate(FLAGS)}}


def flags(**on: bool) -> int:
    return sum(1 << i for i, name in enumerate(FLAGS) if on.get(name))


def _unpack(seq: int, data) -> BodyState:
    v = _PACK.unpack(data)
    out, i = [], 0
    for name, _, n in _BODY:
        out.append(v[i] if n == 1 else v[i:i + n])
        i += n
    out[0] = seq
    out[-1] = out[-1].rstrip(b"\0").decode(errors="replace")
    return BodyState(*out)


class BodyFeedWriter:
    """tonyd's side: one record per IMU sample."""

    def __init__(self, seconds: float = 10.0, hz: int = 100) -> None:
        self._ring = RingWriter(run_dir() / "body.feed", _PACK.size, max(16, int(seconds * hz)))

    def write(self, s: BodyState) -> int:
        s.seq = self._ring.count + 1
        self._ring.write(_PACK.pack(
            s.seq, s.t, s.mono, *s.acc, *s.gyro, *s.up, s.tilt, s.tilt_rate, s.heading, *s.place, *s.joints,
            *s.joint_age, *s.goals, *s.temps, *s.head, s.battery_mv, s.flags, s.mode_id, s.idle_s, s.job,
            s.move.encode()[:32]),
            check=True)
        return s.seq

    def close(self) -> None:
        self._ring.close()


class BodyFeed:
    def __init__(self) -> None:
        self._ring = RingReader(run_dir() / "body.feed")

    def latest(self, max_age: float | None = None) -> BodyState | None:
        """The newest sample. max_age: None instead of anything older (tonyd is down)."""
        got = self._ring.latest()
        s = _unpack(*got) if got else None
        if s is None or s.age() > 0.5:  # quiet: maybe tonyd restarted with a new file
            self._ring.recheck()
            got = self._ring.latest()
            s = _unpack(*got) if got else None
        return None if s is None or (max_age is not None and s.age() > max_age) else s

    def stream(self, timeout: float | None = None) -> Iterator[BodyState]:
        """Every sample from now on, in order; ends after `timeout` seconds without one. A reader that falls more than
        the ring behind loses the oldest."""
        return self._stream(self._ring.head(), timeout)

    def _stream(self, last: int, timeout: float | None) -> Iterator[BodyState]:
        ring, heard = self._ring, time.monotonic()
        while True:
            head = ring.head()
            if head < last:
                last = 0  # a new file
            if head == last:
                if timeout is not None and time.monotonic() - heard > timeout:
                    return
                if time.monotonic() - heard > 0.5:
                    ring.recheck()
                time.sleep(0.002)
                continue
            heard = time.monotonic()
            for seq in range(max(last + 1, head - ring.slots + 2), head + 1):
                data = ring.read(seq)
                if data is not None:
                    yield _unpack(seq, data)
            last = head

    def window(self, seconds: float) -> np.ndarray:
        """The last `seconds` as one structured array (fields as in BodyState), oldest first."""
        ring, head = self._ring, self._ring.head()
        rows, start = [], time.monotonic() - seconds
        for seq in range(head, max(0, head - ring.slots + 1), -1):
            data = ring.read(seq)
            if data is None:
                continue
            if struct.unpack_from("<d", data, 16)[0] < start:
                break
            rows.append(bytes(data))
        return np.frombuffer(b"".join(reversed(rows)), BODY_DTYPE)


# ---- the eyes -------------------------------------------------------------------------------------------------------

_FRAME = struct.Struct("<ddIIII")  # t, mono, height, width, channels, meta bytes
_META_BYTES = 4096


@dataclass(slots=True)
class Frame:
    bgr: np.ndarray  # height x width x 3, uint8, yours to change
    t: float  # when it was captured, epoch seconds
    mono: float
    seq: int
    eye: str
    meta: dict = field(default_factory=dict)

    def age(self) -> float:
        return time.monotonic() - self.mono

    def jpeg(self, quality: int = 85, max_side: int | None = None) -> bytes:
        import cv2

        img = self.bgr
        if max_side and max(img.shape[:2]) > max_side:
            k = max_side / max(img.shape[:2])
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


class EyeWriter:
    """The one writer of an eye. Frames up to width x height; smaller ones are fine."""

    def __init__(self, eye: str, width: int, height: int, slots: int = 4) -> None:
        self._ring = RingWriter(run_dir() / "eyes" / eye, _FRAME.size + _META_BYTES + width * height * 3, slots)
        self._max = width * height * 3

    def write(self, bgr: np.ndarray, t: float | None = None, meta: dict | None = None) -> int:
        """t: capture time (epoch seconds; default now)."""
        if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.nbytes > self._max:
            raise ValueError(f"a uint8 height x width x 3 frame up to {self._max} bytes is needed, got {bgr.shape}")
        now = time.time()
        t = now if t is None else t
        raw = json.dumps(meta or {}, separators=(",", ":"), default=str).encode()
        if len(raw) > _META_BYTES:
            raise ValueError(f"frame metadata is {len(raw)} bytes (max {_META_BYTES})")
        head = _FRAME.pack(t, time.monotonic() - (now - t), *bgr.shape, len(raw))
        return self._ring.write(head, raw, memoryview(np.ascontiguousarray(bgr)).cast("B"))

    def close(self) -> None:
        self._ring.close()


class Eye:
    def __init__(self, eye: str = "head") -> None:
        self.eye = eye
        self._ring = RingReader(run_dir() / "eyes" / eye)

    def _frame(self, got: tuple[int, bytearray] | None) -> Frame | None:
        if got is None:
            return None
        seq, data = got
        t, mono, h, w, c, n = _FRAME.unpack_from(data)
        meta = json.loads(data[_FRAME.size:_FRAME.size + n] or b"{}")
        bgr = np.frombuffer(data, np.uint8, h * w * c, _FRAME.size + n).reshape(h, w, c)
        return Frame(bgr, t, mono, seq, self.eye, meta)

    def latest(self, max_age: float | None = 2.0) -> Frame | None:
        """The newest frame, or None when there is none younger than max_age seconds."""
        f = self._frame(self._ring.latest())
        if f is None or f.age() > 1.0:
            self._ring.recheck()
            f = self._frame(self._ring.latest())
        return None if f is None or (max_age is not None and f.age() > max_age) else f

    def next(self, after: int = 0, timeout: float = 2.0) -> Frame | None:
        """The first frame newer than sequence number `after` (skipping to the newest), waiting up to `timeout`."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self._ring.head() not in (after, 0) and (f := self.latest(None)) is not None and f.seq != after:
                return f
            self._ring.recheck()
            time.sleep(0.004)
        return None


def eyes() -> list[str]:
    """Names of all eyes that have ever written a frame since boot."""
    folder = run_dir() / "eyes"
    return sorted(p.name for p in folder.glob("*") if p.suffix not in (".lock", ".new")) if folder.is_dir() else []
