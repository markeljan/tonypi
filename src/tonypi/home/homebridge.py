"""Homebridge on the Pi, through its own REST API (port 8581): devices, cameras, plugins and their settings."""

from __future__ import annotations

import http.client
import json
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field

from . import hap, settings

NOT_SET_UP = ("Homebridge is not set up on this robot yet (no login in ~/.config/tonypi/home.json); "
              "sudo provision/homebridge.sh does it")
KINDS = {"Lightbulb": "light", "Switch": "switch", "Outlet": "outlet", "Fan": "fan", "Fanv2": "fan",
         "Thermostat": "thermostat", "HeaterCooler": "heater or cooler", "LockMechanism": "lock",
         "GarageDoorOpener": "garage door", "Door": "door", "Window": "window", "WindowCovering": "blind",
         "SecuritySystem": "alarm", "MotionSensor": "motion sensor", "ContactSensor": "contact sensor",
         "OccupancySensor": "occupancy sensor", "TemperatureSensor": "temperature sensor",
         "HumiditySensor": "humidity sensor", "LightSensor": "light sensor", "LeakSensor": "leak sensor",
         "SmokeSensor": "smoke sensor", "CarbonMonoxideSensor": "CO sensor", "AirQualitySensor": "air sensor",
         "Television": "TV", "Speaker": "speaker", "SmartSpeaker": "speaker", "Doorbell": "doorbell",
         "CameraRTPStreamManagement": "camera", "Valve": "valve", "IrrigationSystem": "sprinkler",
         "StatelessProgrammableSwitch": "button", "AirPurifier": "air purifier"}
SKIP = {"ProtocolInformation", "AccessoryInformation", "InputSource"}
MEDIA = {"CameraRTPStreamManagement", "Microphone", "DataStreamTransportManagement", "CameraRecordingManagement"}
GUARDED = {"LockMechanism", "GarageDoorOpener", "Door", "Window", "SecuritySystem"}  # opening these is the owner's call
SECRET_WORDS = ("password", "token", "secret", "pin", "apikey", "api_key", "username", "email", "otp", "code")


class HomebridgeError(RuntimeError):
    """code: setup (the owner has to do something), unreachable, not_found, refused, failed."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class Device:
    """One device: everything Homebridge shows under one accessory name."""
    name: str
    id: str
    kinds: list[str]
    maker: str = ""
    model: str = ""
    state: dict = field(default_factory=dict)
    controls: dict = field(default_factory=dict)  # name -> {"id": service, "type": characteristic, limits}
    guarded: bool = False
    battery: bool = False


class Homebridge:
    def __init__(self, url: str, username: str, password: str) -> None:
        self.url, self._login = url.rstrip("/"), {"username": username, "password": password}
        self._token, self._token_until, self._login_after = "", 0.0, 0.0
        self._pin = ""
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, config: dict | None = None) -> Homebridge:
        c = (settings.load() if config is None else config).get("homebridge") or {}
        if not c.get("password"):
            raise HomebridgeError("setup", NOT_SET_UP)
        return cls(c.get("url", "http://127.0.0.1:8581"), c["username"], c["password"])

    # ---- requests ------------------------------------------------------------------------------------------------

    def _http(self, method: str, path: str, body=None, token: str = "", timeout: float = 20) -> bytes:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        r = urllib.request.Request(f"{self.url}/api{path}", method=method, headers=headers,
                                   data=None if body is None else json.dumps(body).encode())
        with urllib.request.urlopen(r, timeout=timeout) as f:
            return f.read()

    def _signed_in(self) -> str:
        with self._lock:
            if time.time() < self._token_until:
                return self._token
            if time.time() < self._login_after:
                raise HomebridgeError("setup", "Homebridge refused the login in ~/.config/tonypi/home.json")
            try:
                t = json.loads(self._http("POST", "/auth/login", self._login))
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 412, 429):  # too many tries lock the account, so wait before the next
                    self._login_after = time.time() + 300
                    raise HomebridgeError("setup", "Homebridge refused the login in ~/.config/tonypi/home.json "
                                                   f"(HTTP {e.code})") from e
                raise
            self._token = t["access_token"]
            self._token_until = time.time() + min(float(t.get("expires_in") or 3600), 28_800) * 0.8
            return self._token

    def raw(self, method: str, path: str, body=None, timeout: float = 20) -> bytes:
        try:
            for last in (False, True):
                try:
                    return self._http(method, path, body, self._signed_in(), timeout)
                except urllib.error.HTTPError as e:
                    if e.code == 401 and not last:  # signed out: log in once more
                        self._token_until = 0.0
                        continue
                    try:
                        said = json.loads(e.read()).get("message", "")
                    except ValueError:
                        said = ""
                    raise HomebridgeError("not_found" if e.code == 404 else "failed",
                                          f"Homebridge: {said or f'HTTP {e.code}'} ({method} {path})") from e
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            raise HomebridgeError("unreachable", f"Homebridge does not answer at {self.url} "
                                                 f"({getattr(e, 'reason', e)})") from e
        raise AssertionError("unreachable")

    def call(self, method: str, path: str, body=None, timeout: float = 20):
        data = self.raw(method, path, body, timeout)
        return json.loads(data) if data else None

    # ---- devices -------------------------------------------------------------------------------------------------

    def services(self) -> list[dict]:
        return self.call("GET", "/accessories")

    def devices(self, services: list[dict] | None = None) -> list[Device]:
        found: dict[tuple, Device] = {}
        for s in self.services() if services is None else services:
            if s["type"] in SKIP:
                continue
            info = s.get("accessoryInformation") or {}
            key = (s["instance"].get("username"), s["aid"])
            d = found.get(key)
            if d is None:
                d = found[key] = Device(info.get("Name") or s.get("serviceName") or "?", s["uniqueId"][:8], [],
                                        info.get("Manufacturer", ""), info.get("Model", ""))
            kind = KINDS.get(s["type"], s.get("humanType", s["type"]).lower())
            if s["type"] in ("Battery", "BatteryService"):
                d.battery = True
            elif s["type"] not in MEDIA - {"CameraRTPStreamManagement"} and kind not in d.kinds:
                d.kinds.append(kind)
            d.guarded |= s["type"] in GUARDED
            label = s.get("serviceName") or d.name
            for c in _readable(s):
                key_ = c["type"] if c["type"] not in d.state else f"{label}: {c['type']}"
                if c.get("canRead"):
                    d.state[key_] = c.get("value")
                if c.get("canWrite"):
                    limits = {k: c[k] for k in ("minValue", "maxValue", "validValues", "unit") if c.get(k) is not None}
                    d.controls[key_] = {"id": s["uniqueId"], "type": c["type"], "format": c.get("format"), **limits}
        return list(found.values())

    def find(self, name: str, devices: list[Device] | None = None) -> Device:
        devices = self.devices() if devices is None else devices
        want = name.strip().lower()
        for test in (lambda d: d.name.lower() == want or d.id == want, lambda d: want in d.name.lower(),
                     lambda d: all(w in f"{d.name} {' '.join(d.kinds)}".lower() for w in want.split())):
            hits = [d for d in devices if want and test(d)]
            if len(hits) == 1:
                return hits[0]
            if hits:
                raise HomebridgeError("not_found", f"'{name}' fits several devices: {', '.join(d.name for d in hits)}")
        raise HomebridgeError("not_found", f"no device called '{name}'; there are: "
                                           f"{', '.join(sorted(d.name for d in devices)) or 'none'}")

    def set(self, name: str, what: str, value, allow: list[str] | tuple = ()) -> dict:
        """Switch one characteristic of a device; its new state."""
        d = self.find(name)
        if d.guarded and d.name.lower() not in {a.lower() for a in allow}:
            raise HomebridgeError("refused", f"{d.name} is a {d.kinds[0]}: only the owner may allow Tony to switch it "
                                             "('allow' in ~/.config/tonypi/home.json)")
        want = what.replace(" ", "").replace("_", "").lower()
        hits = [k for k in d.controls if k.replace(" ", "").lower() == want] or \
               [k for k in d.controls if want in k.replace(" ", "").lower()]
        if len(hits) != 1:
            raise HomebridgeError("not_found", f"{d.name} has no single control '{what}'; it has: "
                                               f"{', '.join(d.controls) or 'none'}")
        c = d.controls[hits[0]]
        value = _fit(value, c, hits[0])
        self.call("PUT", f"/accessories/{c['id']}", {"characteristicType": c["type"], "value": str(value).lower()
                                                     if isinstance(value, bool) else value})
        now = self.call("GET", f"/accessories/{c['id']}") or {}
        return {"device": d.name, "control": hits[0], "set": value, "now": (now.get("values") or {}).get(c["type"])}

    # ---- cameras -------------------------------------------------------------------------------------------------

    def pin(self) -> str:
        if not self._pin:
            self._pin = self.call("GET", "/server/pairing")["pincode"]
        return self._pin

    def cameras(self) -> list[hap.Camera]:
        return hap.cameras(self.services())

    def camera(self, name: str = "", cams: list[hap.Camera] | None = None) -> hap.Camera:
        cams = self.cameras() if cams is None else cams
        if not cams:
            raise HomebridgeError("setup", "Homebridge has no camera yet")
        want = name.strip().lower()
        hits = [c for c in cams if c.name.lower() == want] or [c for c in cams if want and want in c.name.lower()]
        if not want:
            hits = cams if len(cams) == 1 else [c for c in cams if "desk" in c.name.lower()]
        if len(hits) != 1:
            raise HomebridgeError("not_found", f"which camera? There are: {', '.join(c.name for c in cams)}")
        return hits[0]

    def picture(self, camera: hap.Camera) -> bytes:
        """The camera's last still picture (JPEG). It may be old: Blink's is up to an hour old."""
        data = self.raw("GET", f"/accessories/{camera.unique_id}/snapshot", timeout=30)
        if not data:
            raise HomebridgeError("failed", f"{camera.name} has no still picture")
        return data

    def open(self, camera: hap.Camera, on_video, on_audio) -> hap.LiveStream:
        return hap.LiveStream(camera, self.pin(), on_video, on_audio)

    # ---- plugins -------------------------------------------------------------------------------------------------

    def plugins(self) -> list[dict]:
        return self.call("GET", "/plugins")

    def search(self, words: str) -> list[dict]:
        """Plugins for a brand or device, the ones Homebridge has verified first."""
        r = self.call("GET", f"/plugins/search/{_q(words)}", timeout=40)
        return [{"name": p["name"], "verified": bool(p.get("verifiedPlugin")), "installed": p.get("installedVersion"),
                 "latest": p.get("latestVersion"), "updated": (p.get("lastUpdated") or "")[:10],
                 "about": p.get("description") or ""} for p in r]

    def options(self, plugin: str) -> dict:
        """What an installed plugin can be told: its settings, and which of them only the owner should type."""
        try:
            s = self.call("GET", f"/plugins/config-schema/{_q(plugin)}")
        except HomebridgeError as e:
            if e.code != "not_found":
                raise
            s = self.call("GET", f"/plugins/alias/{_q(plugin)}")  # no settings form: only its name and type
        props = (s.get("schema") or {}).get("properties") or {}
        out, secret = {}, []
        for k, p in props.items():
            if is_secret(k, p):
                secret.append(k)
            else:
                out[k] = {x: p[x] for x in ("title", "type", "default", "enum", "description") if x in p}
        return {"alias": s.get("pluginAlias"), "type": s.get("pluginType"), "settings": out, "owner_types": secret,
                "required": _required(s)}

    def config(self, plugin: str) -> list[dict]:
        return self.call("GET", f"/config-editor/plugin/{_q(plugin)}")

    def configure(self, plugin: str, changes: dict) -> dict:
        """Merge settings into a plugin's config (Homebridge keeps a backup of every version). A new plugin gets its
        own process, so a crash or restart of one leaves the others alone."""
        options = self.options(plugin)
        blocked = [k for k in changes if k in options["owner_types"] or is_secret(k, {})]
        if blocked:
            raise HomebridgeError("refused", f"{', '.join(blocked)}: the owner types these in Homebridge's own page, "
                                             f"{self.page(plugin)}")
        blocks = self.config(plugin) or [{"name": options["alias"], "_bridge": self._new_bridge()}]
        blocks[0].update(changes)
        self.call("POST", f"/config-editor/plugin/{_q(plugin)}", blocks)
        missing = [k for k in options["required"] if not blocks[0].get(k)]
        return {"plugin": plugin, "changed": sorted(changes), "owner_still_types": missing,
                "page": self.page(plugin) if missing else ""}

    def _new_bridge(self) -> dict:
        mac = ":".join(f"{random.randrange(256):02X}" for _ in range(5))
        return {"username": f"0E:{mac}", "port": self.call("GET", "/server/port/new")["port"]}

    def page(self, plugin: str = "") -> str:
        return "http://tonypi.local:8581/plugins"

    def install(self, plugin: str, version: str = "latest", allow_unverified: bool = False,
                timeout: float = 600) -> str:
        """Install a plugin through Homebridge itself; the end of its log."""
        hit = self.call("GET", f"/plugins/lookup/{_q(plugin)}")
        if not hit.get("verifiedPlugin") and not allow_unverified:
            raise HomebridgeError("refused", f"{plugin} is not verified by Homebridge; it would run on this robot, so "
                                             "ask the owner first")
        log = []
        with Page(self.url, "/plugins", self._signed_in()) as page:
            page.send("install", {"name": plugin, "version": version})
            for name, args in page.events(timeout):
                if name == "stdout" and args:
                    log.append(str(args[0]))
                if name in ("exception", "answer"):
                    said = args[0] if args and isinstance(args[0], dict) else {}
                    text = _plain("".join(log)).strip()[-1500:]
                    if name == "exception" or said.get("error") or said.get("message"):
                        raise HomebridgeError("failed", f"installing {plugin} failed: {text or said or args}")
                    self.plugins()  # Homebridge finds the new plugin's settings only after listing what is installed
                    return text
        raise HomebridgeError("failed", f"installing {plugin} is still going on after {timeout:.0f} s; look in some "
                                        "minutes whether it is among the installed ones")

    def owner_settings(self, plugin: str, values: dict) -> None:
        """Settings the owner typed at the robot's own terminal (owner.py), secrets included; None removes one."""
        blocks = self.config(plugin)
        if not blocks:
            raise HomebridgeError("setup", f"{plugin} is not set up; sudo provision/homebridge.sh does it")
        merged = {**blocks[0], **values}
        self.call("POST", f"/config-editor/plugin/{_q(plugin)}",
                  [{k: v for k, v in merged.items() if v is not None}, *blocks[1:]])

    def log(self, seconds: float = 1.5, restart: bool = False, until: str = "") -> Iterator[str]:
        """The lines of Homebridge's log: the last ones and what is added within seconds. With restart, Homebridge is
        restarted first and only what it says from then on counts. until: a pattern that ends it a moment later."""
        with Page(self.url, "/log", self._signed_in()) as page:
            page.send("tail-log", {"cols": 250, "rows": 100})
            if restart:
                for _ in page.events(2.0):
                    pass  # what was said before
                self.call("PUT", "/server/restart", {})
            rest, end = "", time.time() + seconds
            while (left := end - time.time()) > 0:
                for name, args in page.events(min(left, 0.5)):
                    if name != "stdout":
                        continue
                    *lines, rest = (rest + _plain(str(args[0]))).split("\n")
                    for line in lines:
                        if until and re.search(until, line):
                            end = min(end, time.time() + 1.5)
                        yield line

    def restart(self, wait_s: float = 90) -> None:
        """Restart Homebridge (its page stays up) and wait until its devices are back."""
        self.call("PUT", "/server/restart", {})
        time.sleep(3)
        deadline = time.time() + wait_s
        while time.time() < deadline:
            try:
                if (self.call("GET", "/status/homebridge") or {}).get("status") == "ok":
                    return
            except HomebridgeError:
                pass
            time.sleep(1)
        raise HomebridgeError("failed", f"Homebridge did not come back within {wait_s:.0f} s; its log: hb-service logs")

    # ---- what changes --------------------------------------------------------------------------------------------

    def changes(self, stop: threading.Event):
        """Every change of a device from now on, as it happens (Homebridge pushes them); ends with the connection."""
        known: dict[tuple, object] = {}
        with Page(self.url, "/accessories", self._signed_in()) as page:
            page.send("get-accessories")
            while not stop.is_set():
                for name, args in page.events(2.0):
                    for s in args[0] if name == "accessories-data" else ():
                        for c in _readable(s):
                            key, now = (s["uniqueId"], c["type"]), c.get("value")
                            was = known.get(key, now)
                            known[key] = now
                            if now != was and not (c.get("format") == "float" and abs(now - was) < 1):
                                yield {"device": (s.get("accessoryInformation") or {}).get("Name") or s["serviceName"],
                                       "kind": KINDS.get(s["type"], s["type"]), "what": c["type"], "value": now,
                                       "was": was}


class Page:
    """The Socket.IO side of Homebridge's page: installing plugins and live device changes exist only there."""

    def __init__(self, url: str, namespace: str, token: str) -> None:
        from websockets.sync.client import connect

        self._ns = namespace
        self._ws = connect(url.replace("http", "ws", 1) + "/socket.io/?EIO=4&transport=websocket", max_size=1 << 24,
                           open_timeout=15, proxy=None)
        self._ws.recv(timeout=15)  # engine.io's hello
        self._ws.send(f"40{namespace}," + json.dumps({"token": token}))
        next(self.events(15), None)  # "ready"

    def send(self, event: str, *data) -> None:
        """Its answer, if it has one, arrives as an "answer" event."""
        self._ws.send(f"42{self._ns},1" + json.dumps([event, *data]))

    def events(self, timeout: float):
        """(name, arguments) of what arrives within timeout seconds."""
        deadline = time.time() + timeout
        while (left := deadline - time.time()) > 0:
            try:
                m = self._ws.recv(timeout=left)
            except TimeoutError:
                return
            kind, rest = m[:2], m[2:].removeprefix(f"{self._ns},")
            if m == "2":
                self._ws.send("3")
            elif kind == "40":
                yield "ready", []
            elif kind == "42":
                name, *args = json.loads(rest)
                yield name, args
            elif kind == "43":
                yield "answer", json.loads(rest[1:] or "[]")
            elif kind == "44":
                raise HomebridgeError("refused", f"Homebridge refused the login for its live page: {rest}")

    def __enter__(self) -> Page:
        return self

    def __exit__(self, *exc) -> None:
        self._ws.close()


def _readable(service: dict) -> list[dict]:
    """The characteristics that mean something to a reader (not stream setups and names)."""
    if service["type"] in SKIP | MEDIA:
        return []
    return [c for c in service["serviceCharacteristics"]
            if c.get("format") not in ("tlv8", "data") and c["type"] not in ("Name", "ConfiguredName", "Version")]


def is_secret(key: str, prop: dict) -> bool:
    k = key.replace("-", "_").lower()
    return prop.get("format") in ("password", "email") or any(k == w or k.endswith(f"_{w}") or
                                                              (len(w) > 5 and w in k) for w in SECRET_WORDS)


def _required(schema: dict) -> list[str]:
    s = schema.get("schema") or {}
    marked = [k for k, p in (s.get("properties") or {}).items() if p.get("required") is True]
    return list(dict.fromkeys([*(s.get("required") or [] if isinstance(s.get("required"), list) else []), *marked]))


def _fit(value, c: dict, name: str):
    """The value as this control takes it, or an error that says what it takes."""
    if c["format"] == "bool":
        word = str(value).strip().lower()
        if word not in (on := ("on", "true", "1", "yes")) + ("off", "false", "0", "no"):
            raise HomebridgeError("refused", f"{name} takes on or off, not {value!r}")
        return word in on
    if c["format"] == "string":
        return str(value)
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise HomebridgeError("refused", f"{name} takes a number, not {value!r}") from None
    lo, hi, only = c.get("minValue"), c.get("maxValue"), c.get("validValues")
    if (lo is not None and v < lo) or (hi is not None and v > hi) or (only and v not in only):
        raise HomebridgeError("refused", f"{name} takes {only or f'{lo} to {hi}'}, not {value}")
    return v if c["format"] == "float" else round(v)


def _q(s: str) -> str:
    return urllib.parse.quote(s, safe="")


def _plain(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text).replace("\r", "")
