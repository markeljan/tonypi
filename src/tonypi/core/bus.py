"""Events between Tony's processes, without a broker.

    from tonypi.core import bus

    bus.publish("heard", {"text": "wave please"}, src="voice")      # returns at once, never raises
    for ev in bus.subscribe("heard", "felt"):                        # "felt" also matches "felt.lifted"
        print(ev.topic, ev.data, ev.age())
    bus.subscribe("moved", on_event=score)                           # the same, on a background thread

Every subscriber owns one Unix datagram socket in <run dir>/bus; a publisher sends the event straight to each of them
(about 50 us). Nothing has to be running first and nothing can go down for everyone: a dead subscriber's socket is
removed by the next publisher, and a subscriber that stopped reading loses its own events, never anyone else's.
The last few thousand events also stay in <run dir>/events.jsonl, so a late joiner can catch up: `recent()`.

Topics are dot-separated words. Who publishes what is listed in docs/CORE.md. High-rate data (body samples, camera
frames) does not belong here: see feed.py.
"""

from __future__ import annotations

import atexit
import errno
import itertools
import json
import logging
import os
import queue
import socket
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from .paths import run_dir

log = logging.getLogger(__name__)

MAX_BYTES = 180_000  # one datagram; events are small, pictures and audio go through feed.py
HISTORY_BYTES = 2_000_000
BLOCK = 1 << 16  # read at once, from the end
REMEMBER_BYTES = 4_000  # longer ones (the servo frames in `moving`) are for whoever listens now
ONLY_NOW = "dream.scene"  # so is this: every few seconds for hours, it would push out all that happened before


@dataclass(slots=True)
class Event:
    topic: str
    data: dict = field(default_factory=dict)
    src: str = ""
    t: float = 0.0  # wall clock, epoch seconds
    mono: float = 0.0  # CLOCK_MONOTONIC, comparable between processes on this machine

    def age(self) -> float:
        """Seconds since it was published."""
        return time.monotonic() - self.mono


def matches(topic: str, prefixes: tuple[str, ...]) -> bool:
    """No prefixes = everything. "felt" matches "felt" and "felt.lifted", not "feltpen"."""
    return not prefixes or any(topic == p or topic.startswith(p + ".") for p in prefixes)


def _decode(raw: bytes | str) -> Event | None:
    try:
        d = json.loads(raw)
        return Event(d["topic"], d.get("data") or {}, d.get("src", ""), d.get("t", 0.0), d.get("mono", 0.0))
    except (ValueError, KeyError, TypeError):
        return None


# ---- publishing -----------------------------------------------------------------------------------------------------

_lock = threading.Lock()
_out: tuple[int, socket.socket] | None = None  # (pid, socket): a forked child makes its own
_stuck: dict[str, float] = {}  # subscribers that do not read -> when to wait for them again


def _socket() -> socket.socket:
    global _out
    if _out is None or _out[0] != os.getpid():
        s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        s.setblocking(False)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * MAX_BYTES)
        _out = (os.getpid(), s)
    return _out[1]


def publish(topic: str, data: dict | None = None, src: str = "") -> Event:
    """Send one event to every subscriber on this machine. Never raises, and takes a few ms at most."""
    ev = Event(topic, data or {}, src, time.time(), time.monotonic())
    try:
        raw = json.dumps({"topic": topic, "t": round(ev.t, 4), "mono": round(ev.mono, 6), "src": src, "data": ev.data},
                         separators=(",", ":"), default=str).encode()
        if len(raw) > MAX_BYTES:
            log.warning("event %s is %d bytes (max %d): not sent; put big data in a file and send its path", topic,
                        len(raw), MAX_BYTES)
            return ev
        with _lock:
            if len(raw) < REMEMBER_BYTES and topic != ONLY_NOW:
                _remember(raw)
            _send(raw)
    except Exception:  # an event must never break the code that reports it
        log.exception("event %s not published", topic)
    return ev


def _send(raw: bytes) -> None:
    folder = run_dir() / "bus"
    try:
        names = os.listdir(folder)
    except FileNotFoundError:
        return
    s = _socket()
    for name in names:
        path = f"{folder}/{name}"
        try:
            s.sendto(raw, path)
        except (ConnectionRefusedError, FileNotFoundError):  # its process is gone
            Path(path).unlink(missing_ok=True)
        except OSError as e:
            if e.errno in (errno.EAGAIN, errno.ENOBUFS):
                _wait_for(s, raw, path)
            else:
                log.debug("event to %s: %s", name, e)


def _wait_for(s: socket.socket, raw: bytes, path: str) -> None:
    """Its queue is full (Linux keeps 10 to 512 datagrams). A reader that is only late gets 3 ms to catch up; one
    that does not read at all costs that once a second, and loses its own events."""
    now = time.monotonic()
    if _stuck.get(path, 0.0) > now:
        return
    for _ in range(3):
        time.sleep(0.001)
        try:
            s.sendto(raw, path)
            return
        except OSError:
            continue
    _stuck[path] = now + 1.0


def _remember(raw: bytes) -> None:
    path = run_dir() / "events.jsonl"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o664)
    except FileNotFoundError:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o664)
    try:
        os.write(fd, raw + b"\n")
        full = os.fstat(fd).st_size > HISTORY_BYTES
    finally:
        os.close(fd)
    if full:
        path.replace(path.with_suffix(".old.jsonl"))


def _newest_first(path: Path) -> Iterator[bytes]:
    """The lines of a file from the last one back; no more of it is read than somebody goes on asking for."""
    with open(path, "rb") as f:
        at, rest = f.seek(0, os.SEEK_END), b""
        while at:
            size = min(at, BLOCK)
            at -= size
            f.seek(at)
            rest, *lines = (f.read(size) + rest).split(b"\n")
            yield from reversed(lines)
        yield rest


def recent(*prefixes: str, n: int = 50, max_age_s: float | None = None) -> list[Event]:
    """The newest events already sent (oldest first), so a process that starts later knows what just happened. With
    max_age_s it is a quick question (0.3 ms), without it he may have to go through everything he remembers."""
    now, out = time.monotonic(), []
    base, named = run_dir() / "events.jsonl", [f'"{p}'.encode() for p in prefixes]
    for path in (base, base.with_suffix(".old.jsonl")):
        try:
            for line in _newest_first(path):
                if max_age_s is None and named and not any(name in line for name in named):
                    continue  # nobody asks for its age either
                if (ev := _decode(line)) is None:
                    continue
                if max_age_s is not None and now - ev.mono > max_age_s:
                    return out[::-1]
                if matches(ev.topic, prefixes):
                    out.append(ev)
                    if len(out) >= n:
                        return out[::-1]
        except OSError:
            continue
    return out[::-1]


# ---- subscribing ----------------------------------------------------------------------------------------------------

_ids = itertools.count(1)


class Subscription:
    """Iterate it, or get(timeout), or give on_event. A reader thread empties the socket, so a slow handler only grows
    this process's own queue (bounded: the oldest events are dropped first)."""

    def __init__(self, prefixes: tuple[str, ...] = (), on_event: Callable[[Event], None] | None = None,
                 maxlen: int = 2000) -> None:
        self.prefixes, self.on_event, self.dropped = prefixes, on_event, 0
        self._queue: queue.Queue[Event | None] = queue.Queue(maxlen)
        folder = run_dir() / "bus"
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"{os.getpid()}-{next(_ids)}-{os.urandom(3).hex()}"
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * MAX_BYTES)
        self._sock.bind(str(self.path))
        self._open = True
        atexit.register(self.close)
        threading.Thread(target=self._read, name="bus-read", daemon=True).start()
        if on_event is not None:
            threading.Thread(target=self._handle, name="bus-handle", daemon=True).start()

    def _read(self) -> None:
        while self._open:
            try:
                raw = self._sock.recv(2 * MAX_BYTES)
            except OSError:
                break
            ev = _decode(raw)
            if ev is None or not matches(ev.topic, self.prefixes):
                continue
            while True:
                try:
                    self._queue.put_nowait(ev)
                    break
                except queue.Full:
                    self.dropped += 1
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        pass
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

    def _handle(self) -> None:
        for ev in self:
            try:
                self.on_event(ev)
            except Exception:
                log.exception("handler of %s failed", ev.topic)

    @property
    def closed(self) -> bool:
        return not self._open

    def get(self, timeout: float | None = None) -> Event | None:
        """The next event, or None after `timeout` seconds (or when closed)."""
        try:
            return self._queue.get(timeout=timeout) if self._open or not self._queue.empty() else None
        except queue.Empty:
            return None

    def __iter__(self) -> Iterator[Event]:
        while (ev := self._queue.get()) is not None:
            yield ev

    def close(self) -> None:
        if not self._open:
            return
        self._open = False
        atexit.unregister(self.close)
        self.path.unlink(missing_ok=True)
        try:
            self._sock.shutdown(socket.SHUT_RDWR)  # wakes the reader
        except OSError:
            pass
        self._sock.close()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

    def __enter__(self) -> Subscription:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def subscribe(*prefixes: str, on_event: Callable[[Event], None] | None = None, maxlen: int = 2000) -> Subscription:
    """Events whose topic is, or starts with, one of `prefixes` (none = all of them)."""
    return Subscription(tuple(prefixes), on_event, maxlen)


if __name__ == "__main__":  # from a shell: python -m tonypi.core.bus warn "a sentence he can say" kind
    import sys

    publish(sys.argv[1], dict(zip(("text", "kind"), sys.argv[2:])), src="shell")
