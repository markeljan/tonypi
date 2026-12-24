"""tonypi-home: the one process that holds the live views and talks to Homebridge. It answers on 127.0.0.1:8771:

    GET  /status /devices /cameras /moves /where /scan /plugins
    GET  /picture /still                       one JPEG: live, or the camera's last still picture
    GET  /clip /sheet /sound                   MP4, contact sheet (JPEG), WAV of ?last=8 | job=12 | t0=..&t1=..
    GET  /stream                               live MJPEG
    POST /watch /release /set /install /configure /restart

Everything that shows a camera takes camera=; without it, it is the desk camera, which watches Tony. Asking for a
picture opens the camera, which takes a few seconds; hold a watch to keep it open. On Tony's event bus it publishes
home.eye, home.changed, eval.desk and (his camera does not show him) warn, and it writes the live desk picture to the
"desk" eye (tonypi.core.feed).

It only watches. Nothing here can move Tony.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import logging
import signal
import threading
import time
import urllib.parse
from collections import deque
from dataclasses import asdict
from functools import cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tonypi.core.files import kept
from tonypi.core.paths import user_dir

from . import hap, judge, media, settings
from .eye import EyeConfig, Frame, LiveEye, NoPicture
from .homebridge import Homebridge, HomebridgeError
from .moves import Scorer
from .owner import SIGN_IN, signed_in

log = logging.getLogger("tonypi.home")

LOOK_S = 30.0  # asking for one picture keeps the camera open this long
AUTO_S = 90.0  # and so does Tony moving
STILL_S = 0.3  # after a move ended, the pictures show him at rest
AHEAD_S = 0.7  # standing still for so long, he will not go on at once
TALK_S, SOON_S = 180.0, 600.0  # a word after so much quiet begins a conversation; so long after one he may be sent somewhere
OLD_S = 900.0  # a look that old is taken again then
SHARE = 0.6  # of the day's minutes: with so much used up the camera opens only for who asks
WALKS = ("walk_", "step_", "turn_")  # where he is after these can be reckoned, if his body says how far he went ...
DOWN = ("lie_down", "sit_down", "kneel")  # ... after these not, and he does not walk before he is up again ...
UP = ("get_up", "push_ups")  # ... after these not ...
HANDS = ("felt.lifted", "felt.tilted", "felt.turned", "felt.slid", "felt.set_down", "fell")  # ... and after these neither
SWAY_CM = 2  # his feet stay where they are, and yet his body reckons with so much after some moves
MISSED_S = 3600.0  # he does not say more often than this that his camera does not show him any more
BATTERY_MINUTES = 10.0  # Blink's two years on one set of batteries include 98 minutes of live view in all
PLUGGED_IN_MINUTES = 120.0


class Home:
    def __init__(self, scorer: type[Scorer] = Scorer) -> None:
        self._hb: Homebridge | None = None
        self._hb_config: dict | None = None
        self._eyes: dict[str, LiveEye] = {}
        self._lock = threading.RLock()
        self._closing = threading.Event()
        self.bus = importlib.import_module("tonypi.core.bus") if importlib.util.find_spec("tonypi.core") else None
        self.desk = self.eye()
        self.scorer = scorer(self.desk, self.publish, settings.DATA / "moves", about=_about)
        self.ask = judge.ask_soon
        self._where: dict = {}  # the last look at where he stands
        self._shown, self._missed = False, 0.0  # whether it showed his feet, and when he last said that it does not any more
        self._path: deque[tuple] = deque(maxlen=60)  # his steps and turns: when, and as judge.carried wants them
        # since when nobody knows how he stands without a new look, and since when he may be elsewhere in the picture; when
        # the move he is in began (0 = he rests) and the last one ended; when somebody talked to him, and when somebody
        # asked where he stands
        self._lost = self._away = self._began = self._rests = self._talked = self._asked = 0.0
        self._looks, self._look_now = threading.Lock(), threading.Event()
        threading.Thread(target=self._look_ahead, name="home-looks", daemon=True).start()
        threading.Thread(target=self._follow_devices, name="home-devices", daemon=True).start()
        self._events = self.bus.subscribe("moving", "moved", "mode", "home.watch", "heard", "felt", "fell",
                                          on_event=self._on_event) if self.bus else None

    def close(self) -> None:
        self._closing.set()
        self._look_now.set()
        if self._events:
            self._events.close()
        for eye in self._eyes.values():
            eye.close()  # ends the live view at the camera too

    def publish(self, topic: str, data: dict) -> None:
        if self.bus:
            self.bus.publish(topic, data, src="home")

    # ---- cameras -------------------------------------------------------------------------------------------------

    def homebridge(self) -> Homebridge:
        """Signed in with the settings as they are now."""
        config = settings.load()
        with self._lock:
            if self._hb is None or config.get("homebridge") != self._hb_config:
                self._hb, self._hb_config = Homebridge.from_settings(config), config.get("homebridge")
            return self._hb

    def eye(self, camera: str = "") -> LiveEye:
        """The live view of a camera; without a name, of the one that watches Tony."""
        name = camera.strip() or "desk"
        if name != "desk":
            name = self.homebridge().camera(name).name
            if name == self._desk_name():
                name = "desk"
        with self._lock:
            if name not in self._eyes:
                shared = SharedEye(name) if name == "desk" and self.bus else None
                self._eyes[name] = LiveEye(
                    name, lambda video, audio: self._open(name, video, audio), EyeConfig(), shared, self.publish,
                    settings.DATA / f"eye-{''.join(c if c.isalnum() else '_' for c in name)}.json").start()
            return self._eyes[name]

    def _desk_name(self) -> str:
        return self.homebridge().camera(settings.load().get("desk_camera", "")).name

    def _open(self, name: str, on_video, on_audio) -> hap.LiveStream:
        config, hb = settings.load(), self.homebridge()
        camera = hb.camera(config.get("desk_camera", "") if name == "desk" else name)
        if camera.maker == "Blink" and not signed_in(hb):
            raise HomebridgeError("setup", SIGN_IN)
        self._eyes[name].cfg.daily_minutes = float(config.get("daily_minutes") or (
            BATTERY_MINUTES if camera.battery else PLUGGED_IN_MINUTES))
        return hb.open(camera, on_video, on_audio)

    def _looking(self, camera: str, seconds: float = LOOK_S) -> LiveEye:
        eye = self.eye(camera)
        eye.watch(seconds, "a look", "look")
        return eye

    def _span(self, eye: LiveEye, last: float, t0: float, t1: float) -> tuple[float, float]:
        """The time to cut out: from t0 to t1, or the last seconds (from now on, if the camera was closed)."""
        if t0:
            return t0, t1 or time.time()
        eye.watch(last + LOOK_S, "a look", "look")
        if eye.status()["state"] == "live" and eye.session and eye.session.live_s >= last:
            return eye.last(last)
        return eye.record(last)

    # ---- what happens around Tony ----------------------------------------------------------------------------------

    def _on_event(self, ev) -> None:
        if ev.topic == "home.watch":
            self.desk.watch(float(ev.data.get("seconds") or 120), str(ev.data.get("why") or ""), ev.src or "someone")
        elif ev.topic == "moving":
            self._began = time.time()
        elif ev.topic in HANDS:
            self._lost = time.time()
            if ev.topic != "fell":  # he lies near where he stood
                self._away = self._lost
        elif ev.topic == "heard":
            now, before = time.time(), self._talked
            if ev.data.get("to_me", True):
                self._talked = now
                if now - before > TALK_S and self._looks_ahead():
                    self._look_now.set()
        elif ev.topic == "moved" or ev.data.get("mode") == "active":
            if self._may_watch():
                self.desk.watch(AUTO_S, "Tony is moving", "auto")
            if ev.topic == "moved":
                self.scorer.add(ev.data, self._away)
                self._moved(ev.data)

    def _may_watch(self) -> bool:
        """Whether to open the desk camera though nobody asked for it: only where the owner wants that. The rest of the day's
        minutes is for who asks."""
        config, today = settings.load(), self.desk.status()["today"]
        return bool(config.get("auto_watch") and config.get("homebridge")) and (
            today["minutes"] < SHARE * today["limit"])

    @staticmethod
    def _on_cables() -> bool:
        """Only then does he need somebody who sees him before he walks (core.client, tonyd/leash.py)."""
        return kept(user_dir() / "tether.json", {}).get("on", True)

    def _looks_ahead(self) -> bool:
        return self._may_watch() and self._on_cables()

    def _moved(self, move: dict) -> None:
        self._began, self._rests = 0.0, float(move.get("t_end") or time.time())
        name, turned, went = str(move.get("move", "")), move.get("turn_deg") or 0.0, move.get("went_cm")
        if name.startswith((*DOWN, *UP)) or any(move.get(k) for k in ("lying", "recoveries", "got_up_first")) or (
                went is None and (name.startswith(WALKS) or abs(turned) >= 5)):
            self._lost = self._away = self._rests
        elif max(abs(v) for v in (*(went or ()), turned)) >= 1:
            self._path.append((float(move["t_start"]), *(went or (0.0, 0.0)), turned))
            if max(abs(v) for v in went or (0.0,)) > SWAY_CM:
                self._away = self._rests
        else:
            return
        down = move.get("lying") or name.startswith(DOWN)
        if not down and time.time() - max(self._talked, self._asked) < SOON_S and self._looks_ahead():
            self._look_now.set()

    def _look_ahead(self) -> None:
        """Look where he stands before somebody has to wait for it: when a conversation begins, and after he went
        somewhere while he is talked to or was asked about it."""
        while self._look_now.wait() and not self._closing.is_set():
            self._look_now.clear()
            while self._moving() or time.time() < self._rests + AHEAD_S:  # on his way, or about to go on
                if self._closing.wait(0.1):
                    return
            try:
                self._look(45.0, max(time.time() - OLD_S, self._path[-1][0] if self._path else 0.0))
            except (NoPicture, judge.NoVerdict) as e:
                log.info("nobody sees where he stands: %s", e)
            except Exception:
                log.exception("looking where he stands")

    def _follow_devices(self) -> None:
        """Hand on every change of a device (a motion sensor, a light, a doorbell) as home.changed."""
        wait = 5.0
        while not self._closing.is_set():
            try:
                for change in self.homebridge().changes(self._closing):
                    wait = 5.0
                    self.publish("home.changed", change)
            except Exception as e:  # Homebridge is not set up yet, restarts or is down: get_status says which
                log.debug("live device changes: %s: %s", type(e).__name__, e)
            self._closing.wait(wait)
            wait = min(60.0, wait * 2)

    # ---- the requests: get_x answers GET /x, post_x answers POST /x --------------------------------------------------

    def get_status(self) -> dict:
        try:
            hb = self.homebridge()
            cameras = hb.cameras()
            state = {"ok": True, "cameras": [asdict_camera(c) for c in cameras], "page": hb.page()}
            if all(c.maker == "Blink" for c in cameras) and not signed_in(hb):
                state |= {"ok": False, "code": "setup", "problem": SIGN_IN}
        except HomebridgeError as e:
            state = {"ok": False, "code": e.code, "problem": str(e)}
        return {"homebridge": state, "eyes": {name: eye.status() for name, eye in self._eyes.items()}}

    def get_picture(self, camera: str = "", wait: float = 45.0) -> tuple:
        eye = self._looking(camera, max(LOOK_S, wait))
        f = eye.frame(wait)
        return "image/jpeg", media.jpeg(f.image), _headers(f)

    def get_where(self, wait: float = 45.0, max_age_s: float = 0.0) -> dict:
        """Where Tony is, for his next step (judge.where), and how old that look is (age_s). A new one takes some seconds:
        ask while he stands still. max_age_s: one so old will do; what he walked and turned since then is reckoned with
        (judge.carried). wait=0: only such a one, so the answer comes at once."""
        self._asked = time.time()
        found = self._look(wait, self._asked - max_age_s)
        return found | {"age_s": round(time.time() - found["taken"], 1)}

    def _known(self, since: float) -> dict | None:
        """What the last look says now, if it is not older than that and he did not get lost."""
        look = self._where
        if not look or look["taken"] <= max(self._lost, since):
            return None
        return judge.carried(look, [way for t, *way in list(self._path) if t >= look["taken"]])

    def _moving(self) -> bool:
        return time.time() < self._began + 60  # longer than that, and the end of the move was lost

    def _look(self, wait: float, since: float) -> dict:
        if found := self._known(since):
            return found
        if wait <= 0 or not self._looks.acquire(timeout=wait):
            raise NoPicture("nobody has looked where he stands since he went there")
        try:
            if found := self._known(since):  # somebody else was just looking
                return found
            eye, end = self._looking("desk", max(LOOK_S, wait)), time.time() + wait
            f = eye.frame(wait)
            while self._moving() or f.t - 0.2 < max(self._rests + STILL_S, self._lost):  # on his way, or in a hand
                f = eye.frame(end - time.time(), f.seq)
            (t, image), = eye.frames(f.t - 0.2, f.t, 1, width=1920)
            look = judge.look(image, self.scorer.known(self._away), settings.place(), self.ask)
            self.scorer.saw(look["box"], t)
            self._where = {"taken": round(t, 2), **look}
            self._miss_him(look)
            if not (found := self._known(0.0)):
                raise NoPicture("he was taken somewhere else while we looked")
            return found
        finally:
            self._looks.release()

    def _miss_him(self, look: dict) -> None:
        """The camera was knocked round, or he was put down elsewhere. He may not walk then, so he says it, once: how the
        camera stands is up to the people who live there, and he makes do with what it shows."""
        if look["visible"] and look["pose"] not in ("standing", "unclear"):
            return  # kneeling, lying or in a hand nobody sees his feet anyway
        shown, self._shown = self._shown, look["feet"]
        if shown and not look["feet"] and time.time() - self._missed > MISSED_S and self._on_cables():
            self._missed = time.time()
            aim = f" It would have to look {look['aim']}." if look["aim"] else ""
            self.publish("warn", {"kind": "desk camera", "text": f"My camera on the desk doesn't show "
                                  f"{'my feet' if look['visible'] else 'me'} any more, so I'd rather not walk around.{aim}"})

    def get_still(self, camera: str = "") -> tuple:
        hb = self.homebridge()
        return "image/jpeg", hb.picture(hb.camera(camera or settings.load().get("desk_camera", ""))), {}

    def get_clip(self, camera: str = "", last: float = 6.0, job: int = 0, t0: float = 0.0, t1: float = 0.0,
                 sound: bool = True) -> tuple:
        if job:
            return "video/mp4", self._kept(job, "clip"), {}
        eye = self.eye(camera)
        clip = eye.clip(*self._span(eye, last, t0, t1), sound)
        return "video/mp4", clip.mp4, {"X-From": f"{clip.t0:.2f}", "X-To": f"{clip.t1:.2f}", "X-Note": clip.note}

    def get_sheet(self, camera: str = "", last: float = 6.0, job: int = 0, t0: float = 0.0, t1: float = 0.0,
                  n: int = 9) -> tuple:
        if job:
            return "image/jpeg", self._kept(job, "sheet"), {}
        eye = self.eye(camera)
        a, b = self._span(eye, last, t0, t1)
        shots = eye.frames(a, b, max(1, min(n, 16)))
        return "image/jpeg", media.jpeg(media.sheet([(f"{t - a:.1f} s", image) for t, image in shots])), {
            "X-From": f"{a:.2f}", "X-To": f"{b:.2f}"}

    def get_sound(self, camera: str = "", last: float = 6.0, t0: float = 0.0, t1: float = 0.0) -> tuple:
        eye = self.eye(camera)
        samples, rate = eye.sound(*self._span(eye, last, t0, t1))
        return "audio/wav", media.wav(samples, rate), {"X-Loudness-dBFS": f"{media.loudness(samples):.0f}"}

    def _kept(self, job: int, what: str) -> bytes:
        found = self.scorer.found(job, 1)
        if not found or what not in found[0]:
            raise NoPicture(f"job {job} was not seen from the desk")
        return Path(found[0][what]).read_bytes()

    def get_moves(self, job: int = 0, n: int = 10) -> list[dict]:
        return self.scorer.found(job, n)

    def post_watch(self, seconds: float = 120.0, why: str = "", who: str = "someone", camera: str = "") -> dict:
        return self.eye(camera).watch(seconds, why, who)

    def post_release(self, who: str = "someone", camera: str = "") -> dict:
        eye = self.eye(camera)
        eye.release(who)
        return eye.status()

    def get_devices(self, name: str = "") -> list[dict]:
        hb = self.homebridge()
        found = hb.devices()
        return [asdict(d) for d in ([hb.find(name, found)] if name else found)]

    def get_cameras(self) -> list[dict]:
        return [asdict_camera(c) for c in self.homebridge().cameras()]

    def post_set(self, device: str = "", control: str = "", value=None) -> dict:
        return self.homebridge().set(device, control, value, settings.load().get("allow") or [])

    def get_scan(self, seconds: float = 6.0) -> list[dict]:
        from .scan import scan

        return [asdict(f) for f in scan(max(2.0, min(seconds, 30.0)))]

    def get_plugins(self, search: str = "", name: str = "") -> object:
        """search = words: what Homebridge offers; name = an installed plugin: its settings; else what is installed."""
        hb = self.homebridge()
        if search:
            return hb.search(search)
        if name:
            return {**hb.options(name), "now": [_no_secrets(b) for b in hb.config(name)]}
        return [{"name": p["name"], "version": p.get("installedVersion"), "newer": p.get("updateAvailable"),
                 "about": p.get("description")} for p in hb.plugins()]

    def post_install(self, plugin: str = "", version: str = "latest") -> dict:
        # an agent's tool call may last 240 s; Homebridge goes on by itself when this one stops waiting
        return {"plugin": plugin, "log": self.homebridge().install(plugin, version, timeout=200)[-600:]}

    def post_configure(self, plugin: str = "", settings_: dict | None = None) -> dict:
        return self.homebridge().configure(plugin, settings_ or {})

    def post_restart(self) -> dict:
        for eye in self._eyes.values():
            if eye.session:
                raise HomebridgeError("refused", f"the {eye.name} camera is live now; release it first")
        hb = self.homebridge()
        hb.restart()
        return {"restarted": True, "devices": [d.name for d in hb.devices()]}


class SharedEye:
    """Puts the live pictures into shared memory for every other process."""

    def __init__(self, name: str) -> None:
        self.name, self._writer, self._bytes = name, None, 0

    def __call__(self, frame: Frame, meta: dict) -> None:
        from tonypi.core.feed import EyeWriter

        if frame.image.nbytes > self._bytes:
            if self._writer:
                self._writer.close()
            h, w = frame.image.shape[:2]
            self._writer, self._bytes = EyeWriter(self.name, w, h), frame.image.nbytes
        self._writer.write(frame.image, t=frame.t, meta=meta)


def asdict_camera(c: hap.Camera) -> dict:
    return {"name": c.name, "maker": c.maker, "model": c.model, "battery": c.battery, "sound": c.has_microphone}


def _headers(f: Frame) -> dict:
    return {"X-Taken": f"{f.t:.2f}", "X-Age-S": f"{time.time() - f.t:.1f}"}


def _no_secrets(block: dict) -> dict:
    from .homebridge import is_secret

    return {k: "(set)" if v and is_secret(k, {}) else v for k, v in block.items()}


@cache
def _about(move: str) -> str:
    """What a move is meant to look like, in the words of Tony's own library."""
    from tonypi.tonyd.client import TonydClient, TonydError

    client = TonydClient()
    try:
        return client.skills().get(move, "")
    except TonydError:
        return ""
    finally:
        client.close()


# ---- HTTP -----------------------------------------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    home: Home

    def do_GET(self) -> None:
        self._answer("get", dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(self.path).query)))

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            given = json.loads(raw or b"{}")
        except ValueError:
            given = None
        self._answer("post", given)

    def _answer(self, verb: str, given) -> None:
        path = urllib.parse.urlsplit(self.path).path.strip("/")
        if verb == "get" and path == "stream":
            return self._stream(given or {})
        fn = getattr(self.home, f"{verb}_{path}", None) if path.isalpha() else None
        if fn is None:
            return self._send(404, {"error": f"no {verb.upper()} /{path}", "code": "not_found"})
        try:
            if not isinstance(given, dict):
                raise ValueError("the request body is not a JSON object")
            out = fn(**_fitted(fn, given))
        except (NoPicture, judge.NoVerdict) as e:
            return self._send(503, {"error": str(e), "code": "no_picture" if isinstance(e, NoPicture) else "no_model"})
        except HomebridgeError as e:
            return self._send(409 if e.code in ("setup", "refused", "not_found") else 502,
                              {"error": str(e), "code": e.code})
        except (ValueError, TypeError) as e:
            return self._send(400, {"error": str(e), "code": "bad_request"})
        except Exception as e:
            log.exception("%s /%s", verb.upper(), path)
            return self._send(500, {"error": f"{type(e).__name__}: {e}", "code": "failed"})
        if isinstance(out, tuple):
            return self._send(200, out[1], out[0], out[2])
        self._send(200, out)

    def _send(self, status: int, body, kind: str = "application/json", headers: dict | None = None) -> None:
        data = body if isinstance(body, bytes) else json.dumps(body, default=str).encode()
        try:
            self.send_response(status)
            for k, v in {"Content-Type": kind, "Content-Length": len(data), **(headers or {})}.items():
                self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            self.close_connection = True  # whoever asked is gone

    def _stream(self, given: dict) -> None:
        """Live pictures one after the other, for a browser or a dashboard, until the reader hangs up."""
        who, seq = f"stream {threading.get_ident()}", -1
        try:
            eye = self.home.eye(given.get("camera", ""))
            eye.watch(60, "live stream", who)
            f = eye.frame(45)
        except (NoPicture, HomebridgeError) as e:
            return self._send(503, {"error": str(e), "code": getattr(e, "code", "no_picture")})
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=picture")
        self.end_headers()
        try:
            while True:
                data, seq = media.jpeg(f.image, 75), f.seq
                self.wfile.write(b"--picture\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n"
                                 % (len(data), data))
                eye.watch(30, "live stream", who)
                f = eye.frame(45, seq)
        except (OSError, NoPicture):
            pass
        finally:
            eye.release(who)

    def log_message(self, format: str, *args) -> None:
        log.debug(format, *args)


def _fitted(fn, given: dict) -> dict:
    """The parameters as the types fn's defaults have; query strings carry only text."""
    known, out = {k.rstrip("_"): (k, p.default) for k, p in inspect.signature(fn).parameters.items()}, {}
    for k, v in given.items():
        if k not in known:
            raise ValueError(f"no parameter '{k}'; there are: {', '.join(known) or 'none'}")
        name, default = known[k]
        if isinstance(default, bool):
            v = str(v).lower() in ("1", "true", "yes", "on")
        elif isinstance(default, (int, float, str)):
            v = type(default)(v)
        out[name] = v
    return out


def serve(port: int = 8771) -> None:
    home = Home()
    server = ThreadingHTTPServer(("127.0.0.1", port), type("HomeHandler", (Handler,), {"home": home}))
    server.daemon_threads = True
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: threading.Thread(target=server.shutdown).start())
    log.info("answering on http://127.0.0.1:%d", server.server_port)
    try:
        server.serve_forever()
    finally:
        home.close()
