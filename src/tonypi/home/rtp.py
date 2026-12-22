"""Receive one camera stream: SRTP packets in, H.264 pictures (still encoded) and sound packets out.

Runs in this process, with no ffmpeg child: libsrtp decrypts, PyAV decodes later, and only if somebody looks.
"""

from __future__ import annotations

import logging
import os
import select
import socket
import struct
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from pylibsrtp import Error as SrtpError
from pylibsrtp import Policy, Session

log = logging.getLogger("tonypi.home.rtp")

START_CODE = b"\0\0\0\1"
RTCP_EVERY_S = 0.5  # HomeKit's interval; cameras end a stream whose viewer goes silent
REORDER_HOLD_S = 0.08  # on one machine packets only go missing when a buffer overflows
VIDEO_CLOCK = 90_000


@dataclass
class AccessUnit:
    """One encoded picture (Annex B). ts / 90000 + offset is when it would have arrived without jitter (epoch s)."""
    ts: int  # RTP time, unwrapped (90 kHz)
    offset: float
    key: bool
    data: bytes
    after_loss: bool = False


@dataclass
class RtpPacket:
    seq: int
    ts: int
    marker: bool
    ssrc: int
    payload: bytes
    at: float


def parse_rtp(data: bytes, at: float) -> RtpPacket | None:
    if len(data) < 12 or data[0] >> 6 != 2:
        return None
    b0, b1, seq, ts, ssrc = struct.unpack("!BBHII", data[:12])
    start = 12 + 4 * (b0 & 15)
    if b0 & 16:  # header extension
        if len(data) < start + 4:
            return None
        start += 4 + 4 * struct.unpack("!H", data[start + 2:start + 4])[0]
    end = len(data) - (data[-1] if b0 & 32 else 0)
    return RtpPacket(seq, ts, bool(b1 & 128), ssrc, data[start:end], at) if end > start else None


class Srtp:
    """Decrypts with whichever key the camera uses: most send under the key we gave, some under their own."""

    def __init__(self, keys: list[bytes]) -> None:
        self.keys = [k for k in dict.fromkeys(keys) if len(k) == 30]
        self.starts = 0  # how often a sender started
        self._session: Session | None = None
        self._refused: list[bytes] = []

    def open(self, data: bytes) -> list[bytes]:
        """The decrypted packet, or none. A plugin that restarts its sender counts from the start again, which libsrtp
        takes for a replay: after a few refusals in a row they are opened again with a new session."""
        if self._session is not None:
            try:
                out = self._session.unprotect(data)
                self._refused = []
                return [out]
            except SrtpError:
                self._refused.append(data)
                if len(self._refused) < 8:
                    return []
        held, self._refused = self._refused or [data], []
        for key in self.keys:
            session, out = Session(Policy(key=key, ssrc_type=Policy.SSRC_ANY_INBOUND)), []
            for packet in held:
                try:
                    out.append(session.unprotect(packet))
                except SrtpError:
                    pass
            if out:
                self._session = session
                self.starts += 1
                return out
        return []


class Ticks:
    """RTP times (32 bits, wrapping, and starting over when the sender restarts) as one growing count."""

    def __init__(self, rate: int) -> None:
        self.rate, self.value = rate, 0
        self._raw: int | None = None
        self._at = 0.0

    def __call__(self, raw: int, at: float) -> int:
        if self._raw is not None:
            step = (raw - self._raw + (1 << 31)) % (1 << 32) - (1 << 31)
            waited = (at - self._at) * self.rate
            fits = step > -self.rate and abs(step - waited) < 10 * self.rate
            self.value += step if fits else round(waited)
        self._raw, self._at = raw, at
        return self.value


class Reorder:
    """Packets in sequence. A missing one is waited for shortly, then skipped and reported as a gap."""

    def __init__(self, hold_s: float = REORDER_HOLD_S) -> None:
        self.hold_s, self.next = hold_s, None  # next: the sequence number to come, not wrapped
        self.waiting: dict[int, RtpPacket] = {}
        self.lost = 0

    def restart(self) -> None:
        self.next = None
        self.waiting.clear()

    def feed(self, p: RtpPacket) -> list[tuple[RtpPacket, bool]]:
        """The packets that are now in order, each with whether something before it is missing."""
        out, gap = [], False
        if self.next is None:
            self.next = p.seq
        ahead = (p.seq - self.next + 32768) % 65536 - 32768
        if ahead >= 0:
            self.waiting[self.next + ahead] = p
        while self.waiting:
            if self.next in self.waiting:
                out.append((self.waiting.pop(self.next), gap))
                self.next, gap = self.next + 1, False
                continue
            first = min(self.waiting)
            if p.at - self.waiting[first].at < self.hold_s and len(self.waiting) < 256:
                break
            self.lost += first - self.next
            self.next, gap = first, True
        return out


class H264Assembler:
    """RTP payloads (RFC 6184: single NAL, STAP-A, FU-A) to whole pictures, with the parameter sets on every keyframe."""

    def __init__(self) -> None:
        self.nals: list[bytes] = []
        self.fragment: bytearray | None = None
        self.ts: int | None = None
        self.sps = self.pps = b""
        self.broken = False  # something of this picture is missing
        self.after_loss = True  # true until the next whole keyframe

    def feed(self, p: RtpPacket, gap: bool) -> tuple[int, bool, bytes, bool] | None:
        """(ts, keyframe, Annex B data, after_loss) when this packet completes a picture."""
        done = None
        if gap:
            self.broken, self.after_loss, self.fragment = True, True, None
        if self.ts is not None and p.ts != self.ts and self.nals:
            done = self._finish()  # the marker packet was lost
        self.ts = p.ts
        kind = p.payload[0] & 31
        if 1 <= kind <= 23:
            self._nal(p.payload)
        elif kind == 24:
            i = 1
            while i + 2 <= len(p.payload):
                size = struct.unpack("!H", p.payload[i:i + 2])[0]
                self._nal(p.payload[i + 2:i + 2 + size])
                i += 2 + size
        elif kind == 28 and len(p.payload) > 2:
            indicator, header = p.payload[0], p.payload[1]
            if header & 0x80:
                self.fragment = bytearray([(indicator & 0xE0) | (header & 0x1F)])
            if self.fragment is not None:
                self.fragment += p.payload[2:]
                if header & 0x40:
                    self._nal(bytes(self.fragment))
                    self.fragment = None
        return self._finish() if p.marker else done

    def _nal(self, nal: bytes) -> None:
        if not nal:
            return
        kind = nal[0] & 31
        if kind == 7:
            self.sps = nal
        elif kind == 8:
            self.pps = nal
        elif kind != 9:  # access unit delimiters carry nothing
            self.nals.append(nal)

    def _finish(self) -> tuple[int, bool, bytes, bool] | None:
        nals, self.nals = self.nals, []
        broken, self.broken = self.broken, False
        self.fragment = None
        if not any(1 <= n[0] & 31 <= 5 for n in nals):
            return None
        key = any(n[0] & 31 == 5 for n in nals)
        if key and not broken and self.sps and self.pps:
            self.after_loss = False
            nals = [self.sps, self.pps, *nals]
        return self.ts, key, b"".join(START_CODE + n for n in nals), self.after_loss


class Timeline:
    """Ties a stream's clock to ours: epoch time = media time + offset. The stream's clock gives the spacing (video
    through a cloud arrives in bursts), and its least delayed packets of the last half minute give the offset."""

    def __init__(self, window_s: float = 30.0) -> None:
        self.window_s = window_s
        self._offsets: deque[tuple[float, float]] = deque()  # growing offsets; the first is the least delayed

    def __call__(self, media_s: float, at: float) -> float:
        while self._offsets and self._offsets[-1][1] >= at - media_s:
            self._offsets.pop()
        self._offsets.append((at, at - media_s))
        while at - self._offsets[0][0] > self.window_s:
            self._offsets.popleft()
        return self._offsets[0][1]


class SoundAssembler:
    """RTP payloads to sound frames. AAC-ELD comes as RFC 3640: a list of frame sizes, then the frames, or one part of
    a frame that is too big for a packet. Opus comes as it is. Some plugins offer Opus and send AAC-ELD, so the
    packets decide, not the offer."""

    def __init__(self) -> None:
        self.part = b""

    def feed(self, payload: bytes) -> tuple[str, list[bytes]]:
        bits = int.from_bytes(payload[:2])
        n, rest = bits // 16, payload[2 + bits // 8:]
        sizes = [int.from_bytes(payload[i:i + 2]) >> 3 for i in range(2, 2 + 2 * n, 2)]
        if bits % 16 or not 1 <= n <= 12 or not rest or (sum(sizes) != len(rest) if n > 1 else sizes[0] < len(rest)):
            return "opus", [payload]
        if sizes[0] > len(rest):
            self.part += rest
            if len(self.part) < sizes[0]:
                return "aac-eld", []
            rest, self.part = self.part[-sizes[0]:], b""
        out = []
        for size in sizes:
            out.append(rest[:size])
            rest = rest[size:]
        return "aac-eld", out


class Lane:
    """One UDP socket of a stream: its packets, decrypted and in order."""

    def __init__(self, address: str, buffer: int) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, buffer)  # a keyframe arrives as one burst
        self.sock.bind((address, 0))
        self.sock.setblocking(False)
        self.port = self.sock.getsockname()[1]
        self.order, self.srtp = Reorder(), Srtp([])
        self.packets = self.bytes = self.starts = 0

    def read(self, at: float):
        """(packet, something before it is missing, the sender just started) for everything that is waiting."""
        while True:
            try:
                data = self.sock.recv(2048)
            except (BlockingIOError, OSError):
                return
            if len(data) <= 12 or 192 <= data[1] <= 223:  # RTCP shares the port
                continue
            for plain in self.srtp.open(data):
                p = parse_rtp(plain, at)
                if p is None:
                    continue
                started = self.starts != self.srtp.starts
                if started:
                    self.starts = self.srtp.starts
                    self.order.restart()
                self.packets += 1
                self.bytes += len(p.payload)
                for q, gap in self.order.feed(p):
                    yield q, gap, started
                    started = False


class MediaReceiver:
    """The picture and sound of one stream, and the thread that reads them. on_audio gets (arrival time, codec, frame)."""

    def __init__(self, address: str, on_video: Callable[[AccessUnit], None],
                 on_audio: Callable[[float, str, bytes], None]) -> None:
        self.address, self.on_video, self.on_audio = address, on_video, on_audio
        self.video, self.audio = Lane(address, 4 << 20), Lane(address, 1 << 18)
        self.sound_rate = 16_000
        self.last_at = 0.0
        self._closing = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def lost(self) -> int:
        return self.video.order.lost

    @property
    def bytes(self) -> int:
        return self.video.bytes

    def begin(self, endpoints, our_key: bytes) -> None:
        self.endpoints = endpoints
        self.video.srtp = Srtp([our_key, endpoints.video_key])
        self.audio.srtp = Srtp([our_key, endpoints.audio_key])
        self._feedback = Session(Policy(key=endpoints.video_key or our_key, ssrc_type=Policy.SSRC_ANY_OUTBOUND))
        self._ssrc = struct.unpack("!I", os.urandom(4))[0] | 1
        self._thread = threading.Thread(target=self._run, name="home-rtp", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._closing.set()
        if self._thread is not None:
            self._thread.join(2)
        self.video.sock.close()
        self.audio.sock.close()

    def _run(self) -> None:
        pictures, video_ts, video_time = H264Assembler(), Ticks(VIDEO_CLOCK), Timeline()
        sound, audio_ts, audio_time = SoundAssembler(), Ticks(48_000), Timeline()
        next_feedback = 0.0
        while not self._closing.is_set():
            select.select([self.video.sock, self.audio.sock], [], [], 0.1)
            at = time.time()
            for p, _, _ in self.audio.read(at):
                codec, frames = sound.feed(p.payload)
                audio_ts.rate = 48_000 if codec == "opus" else self.sound_rate
                media_s = audio_ts(p.ts, p.at) / audio_ts.rate
                offset = audio_time(media_s, p.at)
                for i, frame in enumerate(frames):
                    self.on_audio(media_s + i * 512 / self.sound_rate + offset, codec, frame)
            for p, gap, started in self.video.read(at):
                self.last_at = at
                if started:
                    pictures = H264Assembler()
                done = pictures.feed(p, gap)
                if done:
                    ts = video_ts(done[0], p.at)
                    self.on_video(AccessUnit(ts, video_time(ts / VIDEO_CLOCK, p.at), *done[1:]))
            if at >= next_feedback:
                next_feedback = at + RTCP_EVERY_S
                self._send_feedback(pictures.after_loss)

    def _send_feedback(self, want_keyframe: bool) -> None:
        e, order = self.endpoints, self.video.order
        report = struct.pack("!BBHI", 0x81, 201, 7, self._ssrc) + struct.pack(
            "!IIIIII", e.video_ssrc, min(order.lost, 0x7FFFFF), ((order.next or 1) - 1) & 0xFFFFFFFF, 0, 0, 0)
        if want_keyframe:  # cameras that copy their video ignore it
            report += struct.pack("!BBHII", 0x81, 206, 2, self._ssrc, e.video_ssrc)
        try:
            self.video.sock.sendto(self._feedback.protect_rtcp(report), (e.address, e.video_port))
        except (OSError, SrtpError) as err:
            log.debug("feedback not sent: %s", err)
