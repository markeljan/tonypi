"""Open a Homebridge camera the way a HomeKit hub does: ask for a stream, say where to send it and with which key.

Homebridge runs in insecure mode (hb-service starts it with -I), so the bridge's PIN in the Authorization header is
enough and no pairing is needed. Every request of one stream goes over one persistent connection, because HAP ties a
stream to the connection that set it up and ends it when that connection closes.
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import socket
import struct
import threading
from dataclasses import dataclass, field

from . import tlv

START, END = 1, 0
AUDIO_CODECS = {2: "aac-eld", 3: "opus"}
RATES = {0: 8000, 1: 16000, 2: 24000}
VIDEO_PT, AUDIO_PT = 99, 110
AUDIO_KBPS = 64  # below 48 the AAC-ELD encoder switches to a band replication that only Fraunhofer's decoder reads
HAP_STATUS = {-70401: "refused", -70402: "device does not answer", -70403: "busy", -70404: "read only",
              -70405: "write only", -70408: "timed out", -70409: "no such characteristic", -70410: "bad value",
              -70411: "not allowed"}


class HapError(RuntimeError):
    """code: refused (PIN or insecure mode), busy (no free stream), off, unreachable, failed."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class Camera:
    """Where a camera's stream controls are: the bridge that carries it and the characteristic ids."""
    name: str
    host: str
    port: int
    aid: int
    streams: list[dict] = field(default_factory=list)  # per stream slot: setup, selected, audio, video, active, status
    unique_id: str = ""  # Homebridge's id, for GET /api/accessories/{id}/snapshot
    model: str = ""
    maker: str = ""
    has_microphone: bool = False
    battery: bool = False


STREAM_FIELDS = {"SetupEndpoints": "setup", "SelectedRTPStreamConfiguration": "selected",
                 "SupportedAudioStreamConfiguration": "audio", "SupportedVideoStreamConfiguration": "video",
                 "Active": "active", "StreamingStatus": "status"}


def cameras(services: list[dict]) -> list[Camera]:
    """The cameras in Homebridge's accessory list (GET /api/accessories)."""
    found: dict[tuple, Camera] = {}
    has = {(s["instance"].get("username"), s["aid"], s["type"]) for s in services}
    for s in services:
        if s["type"] != "CameraRTPStreamManagement":
            continue
        inst, info = s["instance"], s.get("accessoryInformation") or {}
        key = (inst.get("username"), s["aid"])
        cam = found.get(key)
        if cam is None:
            cam = found[key] = Camera(name=info.get("Name") or s.get("serviceName") or "Camera",
                                      host=inst["ipAddress"], port=int(inst["port"]), aid=s["aid"],
                                      unique_id=s["uniqueId"], model=info.get("Model", ""),
                                      maker=info.get("Manufacturer", ""), has_microphone=(*key, "Microphone") in has,
                                      battery=(*key, "Battery") in has)
        ids = {STREAM_FIELDS[c["type"]]: c["iid"] for c in s["serviceCharacteristics"] if c["type"] in STREAM_FIELDS}
        if "setup" in ids and "selected" in ids:
            cam.streams.append(ids)
    return [c for c in found.values() if c.streams]


class HapConnection:
    def __init__(self, host: str, port: int, pin: str, timeout: float = 12.0) -> None:
        self.host, self.port, self.pin = host, port, pin
        self._http = http.client.HTTPConnection(host, port, timeout=timeout)
        self._lock = threading.Lock()

    def request(self, method: str, path: str, body: dict | None = None) -> bytes:
        data = None if body is None else json.dumps(body).encode()
        headers = {"Authorization": self.pin, "Content-Type": "application/hap+json"}
        with self._lock:
            try:
                self._http.request(method, path, body=data, headers=headers)
                r = self._http.getresponse()
                out = r.read()
            except (OSError, http.client.HTTPException) as e:
                self._http.close()
                raise HapError("unreachable", f"Homebridge at {self.host}:{self.port} did not answer: "
                                              f"{type(e).__name__}: {e}") from e
        if r.status in (401, 470):
            raise HapError("refused", "Homebridge refused the PIN, or it does not run in insecure mode (-I)")
        if r.status >= 300:
            raise HapError("failed", f"HAP {method} {path.split('?')[0]} answered HTTP {r.status}")
        return out

    def _checked(self, raw: bytes, what: str) -> dict:
        for c in (json.loads(raw) if raw else {}).get("characteristics", []):
            if c.get("status"):
                code = "refused" if c["status"] == -70401 else "busy" if c["status"] == -70403 else "failed"
                raise HapError(code, f"{what}: {HAP_STATUS.get(c['status'], c['status'])}")
            return c
        return {}

    def read(self, aid: int, iid: int):
        return self._checked(self.request("GET", f"/characteristics?id={aid}.{iid}"), f"read {aid}.{iid}").get("value")

    def write(self, aid: int, iid: int, value) -> None:
        self._checked(self.request("PUT", "/characteristics", {"characteristics": [
            {"aid": aid, "iid": iid, "value": value}]}), f"write {aid}.{iid}")

    def snapshot(self, aid: int, width: int = 1280, height: int = 720) -> bytes:
        return self.request("POST", "/resource", {"aid": aid, "resource-type": "image",
                                                  "image-width": width, "image-height": height})

    def close(self) -> None:
        self._http.close()


@dataclass
class Endpoints:
    """The camera's answer to a stream request."""
    address: str
    video_port: int
    audio_port: int
    video_ssrc: int
    audio_ssrc: int
    video_key: bytes  # SRTP key + salt the camera sends with
    audio_key: bytes


class StreamRequest(HapConnection):
    """One live stream of one camera: setup() -> start() -> stop()."""

    def __init__(self, camera: Camera, pin: str, slot: int = 0, timeout: float = 12.0) -> None:
        super().__init__(camera.host, camera.port, pin, timeout)
        self.camera, self.ids = camera, camera.streams[slot]
        self.session = os.urandom(16)
        self.key = os.urandom(30)  # AES-128 key + 14-byte salt
        self.audio_codec, self.audio_rate = "opus", 16000
        self.endpoints: Endpoints | None = None
        self.started = False

    def _b64(self, iid: int) -> bytes:
        return base64.b64decode(self.read(self.camera.aid, iid) or "")

    def audio_offers(self) -> list[tuple[str, list[int]]]:
        out = []
        if "audio" in self.ids:
            for kind, value in tlv.decode_list(self._b64(self.ids["audio"])):
                entry = tlv.decode(value) if kind == 1 else {}
                codec = AUDIO_CODECS.get(entry[1][0]) if entry.get(1) else None
                if codec:
                    rates = [RATES[v[0]] for k, v in tlv.decode_list(entry.get(2, b"")) if k == 3 and v[0] in RATES]
                    out.append((codec, rates or [16000]))
        return out

    def setup(self, address: str, video_port: int, audio_port: int) -> Endpoints:
        """Tell the camera where to send its media (our address and UDP ports) and with which SRTP key."""
        if "active" in self.ids and self.read(self.camera.aid, self.ids["active"]) in (0, False):
            raise HapError("off", f"streaming is turned off for {self.camera.name} in the Home app")
        offers = self.audio_offers()
        if offers:
            self.audio_codec, rates = next((o for o in offers if o[0] == "opus"), offers[0])
            self.audio_rate = max(rates)
        srtp = tlv.encode(1, 0, 2, self.key[:16], 3, self.key[16:])
        self.write(self.camera.aid, self.ids["setup"], base64.b64encode(tlv.encode(
            1, self.session, 3, tlv.encode(1, 0, 2, address, 3, tlv.u16(video_port), 4, tlv.u16(audio_port)),
            4, srtp, 5, srtp)).decode())
        answer = tlv.decode(self._b64(self.ids["setup"]))
        status = answer.get(2, b"\xff")[0]
        if status == 1:
            raise HapError("busy", f"{self.camera.name} already streams to as many viewers as it can")
        if status != 0 or answer.get(1) != self.session or not all(k in answer for k in (3, 4, 6)):
            raise HapError("failed", f"{self.camera.name} did not set up a stream (status {status})")
        where, video = tlv.decode(answer[3]), tlv.decode(answer[4])
        audio = tlv.decode(answer[5]) if 5 in answer else video
        vport = struct.unpack("<H", where[3])[0]
        vssrc = struct.unpack("<I", answer[6])[0]
        self.endpoints = Endpoints(
            address=where[2].decode(), video_port=vport,
            audio_port=struct.unpack("<H", where[4])[0] if 4 in where else vport, video_ssrc=vssrc,
            audio_ssrc=struct.unpack("<I", answer[7])[0] if 7 in answer else vssrc + 1,
            video_key=video.get(2, b"") + video.get(3, b""), audio_key=audio.get(2, b"") + audio.get(3, b""))
        return self.endpoints

    def free(self) -> bool:
        """Whether this stream slot is unused (before setup), or ended (after start)."""
        if "status" not in self.ids:
            return not self.started
        return tlv.decode(self._b64(self.ids["status"])).get(1, b"\0")[0] == 0

    def _select(self, command: int, *parts) -> None:
        value = tlv.encode(1, tlv.encode(1, self.session, 2, command), *parts)
        self.write(self.camera.aid, self.ids["selected"], base64.b64encode(value).decode())

    def start(self, width: int = 1280, height: int = 720, fps: int = 15, kbps: int = 2000) -> None:
        e = self.endpoints
        assert e is not None, "setup() first"
        codec = {v: k for k, v in AUDIO_CODECS.items()}[self.audio_codec]
        rate = {v: k for k, v in RATES.items()}[self.audio_rate]
        video = tlv.encode(1, 0, 2, tlv.encode(1, 1, 2, 0, 3, 0),  # H.264 main profile, level 3.1
                           3, tlv.encode(1, tlv.u16(width), 2, tlv.u16(height), 3, fps),
                           4, tlv.encode(1, VIDEO_PT, 2, tlv.u32(e.video_ssrc), 3, tlv.u16(kbps), 4, tlv.f32(0.5),
                                         5, tlv.u16(1378)))
        audio = tlv.encode(1, codec, 2, tlv.encode(1, 1, 2, 0, 3, rate, 4, 20),  # mono, variable bitrate, 20 ms
                           3, tlv.encode(1, AUDIO_PT, 2, tlv.u32(e.audio_ssrc), 3, tlv.u16(AUDIO_KBPS), 4,
                                         tlv.f32(5.0), 6, 13), 4, 0)
        self._select(START, 2, video, 3, audio)
        self.started = True

    def stop(self) -> None:
        try:
            if self.started:
                self.started = False
                self._select(END)
        except HapError:
            pass  # the camera or bridge is gone: closing the connection ends the stream as well
        finally:
            self.close()


class LiveStream:
    """A running live view of one camera, from the request to the last packet."""

    def __init__(self, camera: Camera, pin: str, on_video, on_audio) -> None:
        from .rtp import MediaReceiver

        self.camera = camera
        # The Blink plugin copies the camera's own video whatever size is asked. Only the still picture that it sends
        # when it has no live view gets the asked size, so ask for one that no Blink camera has.
        self.placeholder = (320, 240) if camera.maker.lower() == "blink" else None
        self._request: StreamRequest | None = None
        self._media = MediaReceiver(local_address(camera.host), on_video, on_audio)
        try:
            self._request = self._open(pin)
            e = self._request.setup(self._media.address, self._media.video.port, self._media.audio.port)
            self._media.sound_rate = self.sound_rate = self._request.audio_rate
            self._media.begin(e, self._request.key)
            self._request.start(*(self.placeholder or (1280, 720)))
        except BaseException:
            self.stop()
            raise

    def _open(self, pin: str) -> StreamRequest:
        """The first stream slot that nobody uses."""
        for slot in range(len(self.camera.streams)):
            r = StreamRequest(self.camera, pin, slot)
            if r.free():
                return r
            r.close()
        raise HapError("busy", f"{self.camera.name} already streams to as many viewers as it can")

    last_at = property(lambda self: self._media.last_at)
    lost = property(lambda self: self._media.lost)
    bytes = property(lambda self: self._media.bytes)

    def ended(self) -> bool:
        """Whether the camera closed the stream (it says so nowhere in the media)."""
        try:
            return self._request.free()
        except HapError:
            return True

    def stop(self) -> None:
        if self._request:
            self._request.stop()
        self._media.close()


def local_address(host: str) -> str:
    """The address this machine uses to reach a host (what the camera must send its media to)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect((host, 9))
        return s.getsockname()[0]
