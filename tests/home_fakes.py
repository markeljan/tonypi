"""Stand-ins for the camera and Homebridge, so the home tests need neither: a filmed robot, a camera session that
replays it, a HomeKit camera that streams it for real (HTTP + SRTP), and Homebridge's REST API."""

from __future__ import annotations

import base64
import functools
import json
import os
import socket
import struct
import threading
import time
import urllib.parse
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from tonypi.home import tlv
from tonypi.home.owner import BLINK
from tonypi.home.rtp import AccessUnit

FPS = 10


@functools.cache
def film(seconds: float = 12, moves: tuple = ((4.0, 6.0),), size: tuple = (640, 360), frozen: bool = False) -> list:
    """[(time, keyframe, H.264)] of a noisy room in which a white robot waves a black arm during `moves`."""
    import av

    w, h = size
    rng = np.random.default_rng(1)
    room = np.kron(rng.integers(60, 190, (h // 20, w // 20), dtype=np.uint8), np.ones((20, 20), np.uint8))
    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height, codec.pix_fmt = w, h, "yuv420p"
    codec.time_base, codec.framerate, codec.gop_size = Fraction(1, FPS), Fraction(FPS), 300 if frozen else FPS
    codec.options = {"preset": "ultrafast", "tune": "zerolatency"}
    out = []
    for n in range(round(seconds * FPS)):
        t = n / FPS
        y = room.copy() if frozen else np.clip(room + rng.integers(-3, 4, room.shape), 0, 255).astype(np.uint8)
        y[h // 2:h // 2 + 100, 200:240] = 235
        x = 240 + (round(40 * np.sin(2 * np.pi * t)) if any(a <= t <= b for a, b in moves) else 0)
        y[h // 2 + 20:h // 2 + 36, x:x + 40] = 16
        f = np.full((h * 3 // 2, w), 128, np.uint8)
        f[:h] = y
        frame = av.VideoFrame.from_ndarray(f, "yuv420p")
        frame.pts = n
        out += [(p.pts / FPS, p.is_keyframe, bytes(p)) for p in codec.encode(frame)]
    return out


class Replay:
    """A camera session (what hap.LiveStream is to the eye) that plays a film faster than real time."""
    placeholder, sound_rate, lost = (320, 240), 16_000, 0

    def __init__(self, pictures: list, on_video, on_audio, began: float, speed: float = 40.0) -> None:
        self.last_at, self.bytes, self.over, self.stopped = time.time(), 0, False, False
        threading.Thread(target=self._play, args=(pictures, on_video, began, speed), daemon=True).start()

    def _play(self, pictures: list, on_video, began: float, speed: float) -> None:
        for t, key, data in pictures:
            if self.stopped:
                return
            self.last_at = time.time()
            self.bytes += len(data)
            on_video(AccessUnit(round(t * 90_000), began, key, data))
            time.sleep(1 / FPS / speed)
        self.over = True

    def ended(self) -> bool:
        return self.over

    def stop(self) -> None:
        self.stopped = True


# ---- a HomeKit camera -----------------------------------------------------------------------------------------------

STATUS, SETUP, SELECTED = 10, 11, 12


class HomeKitCamera:
    """One camera behind a bridge that takes its PIN: answers SetupEndpoints and sends SRTP like Homebridge does."""

    def __init__(self, pictures: list, pin: str = "111-22-333") -> None:
        self.pictures, self.pin, self.busy, self.asked = pictures, pin, False, {}
        self._stop = threading.Event()
        self._setup = b""
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:
                iid = int(self.path.rsplit(".", 1)[1])
                value = outer._setup if iid == SETUP else tlv.encode(1, 1 if outer.busy else 0)
                self._say({"characteristics": [{"aid": 1, "iid": iid, "value": base64.b64encode(value).decode()}]})

            def do_PUT(self) -> None:
                c = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["characteristics"][0]
                if self.headers["Authorization"] == outer.pin:
                    outer._write(c["iid"], base64.b64decode(c["value"]))
                self._say(None)

            def _say(self, body) -> None:
                ok = self.headers["Authorization"] == outer.pin
                data = json.dumps(body).encode() if ok and body else b""
                self.send_response(470 if not ok else 200 if data else 204)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def _write(self, iid: int, value: bytes) -> None:
        got = tlv.decode(value)
        if iid == SETUP:
            where, srtp = tlv.decode(got[3]), tlv.decode(got[4])
            self._to = where[2].decode(), struct.unpack("<H", where[3])[0]
            self._key = srtp[2] + srtp[3]
            key = tlv.encode(1, 0, 2, self._key[:16], 3, self._key[16:])
            self._setup = tlv.encode(1, got[1], 2, 0, 3, tlv.encode(1, 0, 2, "127.0.0.1", 3, tlv.u16(9), 4, tlv.u16(9)),
                                     4, key, 5, key, 6, tlv.u32(7), 7, tlv.u32(8))
        elif tlv.decode(got[1])[2] == b"\1":  # start
            shape = tlv.decode(tlv.decode(got[2])[3])
            self.asked = {"width": struct.unpack("<H", shape[1])[0], "height": struct.unpack("<H", shape[2])[0]}
            self.busy = True
            self._stop.clear()
            threading.Thread(target=self._send, daemon=True).start()
        else:
            self.end()

    def end(self) -> None:
        self._stop.set()
        self.busy = False

    def _send(self) -> None:
        from pylibsrtp import Policy, Session

        srtp, seq, start = Session(Policy(key=self._key, ssrc_type=Policy.SSRC_ANY_OUTBOUND)), 65_530, time.time()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            for t, _, data in self.pictures:
                if self._stop.wait(max(0.0, start + t - time.time())):
                    return
                nals = [n.rstrip(b"\0") for n in data.replace(b"\0\0\0\1", b"\0\0\1").split(b"\0\0\1") if n]
                parts = [p for n in nals for p in fragments(n)]
                for i, part in enumerate(parts):
                    head = struct.pack("!BBHII", 0x80, 99 | (128 if i == len(parts) - 1 else 0), seq & 0xFFFF,
                                       (0xFFFF_0000 + round(t * 90_000)) & 0xFFFF_FFFF, 7)
                    s.sendto(srtp.protect(head + part), self._to)
                    seq += 1


def fragments(nal: bytes, size: int = 900) -> list[bytes]:
    """RTP payloads of one NAL unit: itself, or FU-A parts."""
    if len(nal) <= size:
        return [nal]
    head, body = nal[0], nal[1:]
    parts = [body[i:i + size] for i in range(0, len(body), size)]
    return [bytes([head & 0xE0 | 28, head & 31 | (0x80 if i == 0 else 0) | (0x40 if i == len(parts) - 1 else 0)]) + p
            for i, p in enumerate(parts)]


# ---- Homebridge's REST API ------------------------------------------------------------------------------------------

def service(name: str, kind: str, chars: dict, maker: str = "", port: int = 0) -> dict:
    """One entry of GET /api/accessories. chars: name -> (format, value, limits)."""
    return {"aid": abs(hash(name)) % 1000, "iid": 1, "type": kind, "humanType": kind, "serviceName": name,
            "uniqueId": f"{name}-{kind}".replace(" ", "").lower(), "values": {k: c[1] for k, c in chars.items()},
            "accessoryInformation": {"Name": name, "Manufacturer": maker, "Model": "test"},
            "instance": {"username": "AA", "ipAddress": "127.0.0.1", "port": port},
            "serviceCharacteristics": [{"type": k, "iid": {"StreamingStatus": STATUS, "SetupEndpoints": SETUP,
                                                           "SelectedRTPStreamConfiguration": SELECTED}.get(k, 1),
                                        "format": c[0], "value": c[1], "canRead": True, "canWrite": True,
                                        **(c[2] if len(c) > 2 else {})} for k, c in chars.items()]}


def camera_service(name: str, port: int, maker: str = "Blink") -> dict:
    return service(name, "CameraRTPStreamManagement",
                   {k: ("tlv8", "") for k in ("StreamingStatus", "SetupEndpoints", "SelectedRTPStreamConfiguration")},
                   maker, port)


BLINK_SETTINGS = f"GET /config-editor/plugin/{urllib.parse.quote(BLINK, safe='')}"


class Page:
    """Homebridge's page: what it was asked is in .asked, what it answers is in .answers ("GET /path" -> JSON)."""

    def __init__(self, services: list[dict], password: str = "right") -> None:
        self.services, self.password, self.logins, self.asked = services, password, 0, []
        self.answers = {"GET /server/pairing": {"pincode": "111-22-333"}, "GET /server/port/new": {"port": 5555},
                        BLINK_SETTINGS: [{"platform": "BlinkSecurity", "username": "me", "password": "s3cret"}]}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _go(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"null")
                status, out = outer._answer(self.command, self.path.removeprefix("/api"), body,
                                            self.headers.get("Authorization"))
                data = json.dumps(out).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_PUT = _go

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def _answer(self, method: str, path: str, body, token: str | None) -> tuple[int, object]:
        if path == "/auth/login":
            self.logins += 1
            self.token = f"Bearer {os.urandom(4).hex()}"
            return (201, {"access_token": self.token[7:], "expires_in": 28_800}) if body["password"] == self.password \
                else (403, {"message": "wrong"})
        if token != self.token:
            return 401, {"message": "Unauthorized"}
        self.asked.append((method, path, body))
        if path == "/accessories":
            return 200, self.services
        if path.startswith("/accessories/"):
            s = next(s for s in self.services if s["uniqueId"] == path.split("/")[2])
            if method == "PUT":
                s["values"][body["characteristicType"]] = body["value"]
            return 200, s
        found = self.answers.get(f"{method} {path}")
        return (200, found) if found is not None else (404, {"message": "Not Found"})
