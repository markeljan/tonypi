"""What is done once, at the robot's own terminal: setting Homebridge up, and the sign-ins only the owner can type.

    tonypi-home setup      (provision/homebridge.sh runs it) an account for Tony, the Blink plugin, harmless settings
    tonypi-home blink      the owner signs in to Blink: email, password, the code Blink sends
    tonypi-home page       the owner gets a login of their own for Homebridge's page

What the owner types stays on this robot, in Homebridge's own config, and is never shown or logged.
"""

from __future__ import annotations

import fcntl
import getpass
import json
import os
import re
import secrets
import signal
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager

from . import settings
from .homebridge import Homebridge, HomebridgeError

BLINK = "@jackietreeh0rn/homebridge-blink-security"
BLINK_SETTINGS = {
    "enable-audio": True,  # needs Audio Streaming in the Blink app as well (the camera's settings, Privacy)
    # nobody but the owner arms, disarms or blinds the cameras, and they do it in the Blink app
    "hide-alarm": True, "hide-manual-arm-switch": True, "hide-enabled-switch": True, "hide-privacy-switch": True,
    # ask Blink's servers less often than the plugin would: they limit accounts that poll a lot
    "blink-status-polling-seconds": 30, "camera-status-polling-seconds": 60, "camera-motion-polling-seconds": 30}
NOTE = """
Before you sign in:
- Blink has no official way in for other programs. This uses an unofficial plugin that Homebridge has checked. Blink's
  terms do not allow it, and Blink may limit or suspend an account that is used unusually much. Tony therefore looks
  at most {minutes:.0f} minutes a day.
- What you type is kept in Homebridge's settings on this robot and is sent only to Blink.
- The plugin turns off "save live views" in your Blink account, or every look of Tony's would become a saved clip.
"""
SIGN_IN = "Blink is not signed in. The owner does that in a terminal: ssh -t pi@tonypi.local tonypi-home blink"
SAYS = (  # what the plugin's log can say about a sign-in; what counts most first
    ("ok", r"Blink discovered: (.*)"), ("locked", r"Blink is limiting sign-ins.*"),
    ("code", r"2FA verification required"), ("wrong code", r"2FA (?:verification )?failed.*"),
    ("refused", r"sign-in failed with status \d+"), ("failed", r"Blink initialization failed.*"))
MEANS = {"locked": "Blink limits sign-ins to this account now. Wait an hour, then run this again.",
         "refused": "Blink refused the email or the password (it also refuses networks behind a VPN).",
         "wrong code": "Blink did not take the code.",
         "failed": "the Blink plugin could not start; `tonypi-home log` says why.",
         "silent": "the Blink plugin said nothing; `tonypi-home log` may say why."}
ENDS = (signal.SIGINT, signal.SIGHUP, signal.SIGTERM)  # Ctrl-C, the window was closed, a newer sign-in began


# ---- setting up -----------------------------------------------------------------------------------------------------

def setup(url: str = "http://127.0.0.1:8581") -> None:
    """After Homebridge is installed. Safe to repeat: an existing account, login or setting stays as it is."""
    first = _when_up(url)
    config = settings.load()
    if not (config.get("homebridge") or {}).get("password"):
        if not first:
            sys.exit(f"Homebridge has an account already, but Tony has none. Add a user for Tony at {url} (Users) and "
                     f"put it in {settings.CONFIG}: " '{"homebridge": {"url": ..., "username": ..., "password": ...}}')
        login = {"username": "tony", "password": secrets.token_urlsafe(24)}
        token = _json(f"{url}/api/setup-wizard/get-setup-wizard-token")["access_token"]
        _save({**config, "homebridge": {"url": url, **login}})  # before the account: a lost password locks Tony out
        _json(f"{url}/api/setup-wizard/create-first-user", {"name": "Tony", **login, "admin": True}, token)
        print("account for Tony: made, its password is in", settings.CONFIG)
    hb = Homebridge.from_settings()
    if BLINK not in {p["name"] for p in hb.plugins() if p.get("installedVersion")}:
        print("installing the Blink plugin (about a minute)")
        deadline = time.time() + 90  # a Homebridge that just started has not read its list of verified plugins yet
        while not any(p["name"] == BLINK and p["verified"] for p in hb.search(BLINK)) and time.time() < deadline:
            time.sleep(3)
        hb.install(BLINK)
    now = (hb.config(BLINK) or [{}])[0]
    missing = {k: v for k, v in BLINK_SETTINGS.items() if k not in now}
    if missing:
        hb.configure(BLINK, missing)
        hb.restart()
    print("Homebridge is ready." + ("" if now.get("password") else " Next, the owner signs in to Blink: "
                                    "ssh -t pi@tonypi.local tonypi-home blink"))


def _when_up(url: str, wait_s: float = 180) -> bool:
    """Waits for Homebridge's page; whether it still has no account."""
    deadline = time.time() + wait_s
    while True:
        try:
            return not _json(f"{url}/api/auth/settings")["env"]["setupWizardComplete"]
        except (OSError, ValueError) as e:
            if time.time() > deadline:
                sys.exit(f"Homebridge does not answer at {url} ({e}); systemctl status homebridge")
            time.sleep(1)


def _json(url: str, body: dict | None = None, token: str = ""):
    headers = {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {token}"} if token else {})
    request = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), headers)
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=20) as r:
        return json.loads(r.read() or b"null")


def _save(config: dict) -> None:
    settings.CONFIG.parent.mkdir(parents=True, exist_ok=True)
    tmp = settings.CONFIG.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        json.dump(config, f, indent=1)
    tmp.replace(settings.CONFIG)


# ---- the owner's sign-ins -------------------------------------------------------------------------------------------

def signed_in(hb: Homebridge) -> bool:
    """Whether a Blink login is stored. The cameras say nothing about it: Homebridge remembers them without one."""
    return bool((hb.config(BLINK) or [{}])[0].get("password"))


def blink() -> None:
    if not sys.stdin.isatty():
        sys.exit("the owner runs this in a terminal: ssh -t pi@tonypi.local tonypi-home blink")
    hb = Homebridge.from_settings()
    with _newest_window():
        _sign_in(hb)


@contextmanager
def _newest_window() -> Iterator[None]:
    """Two sign-ins at once would undo each other: a new one first ends the one that is still open elsewhere."""
    with open(settings.CONFIG.with_name("home-blink.lock"), "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another sign-in window is still open. Closing that one first ...")
            f.seek(0)
            os.kill(int(f.read()), signal.SIGTERM)
            fcntl.flock(f, fcntl.LOCK_EX)  # it takes back what was typed there, then lets go
        f.truncate(0)
        print(os.getpid(), file=f, flush=True)
        yield


def _when_ended(do) -> None:
    for s in ENDS:
        signal.signal(s, do)


def _stop(*_) -> None:
    _when_ended(signal.SIG_IGN)
    raise KeyboardInterrupt


def _sign_in(hb: Homebridge) -> None:
    from .service import PLUGGED_IN_MINUTES

    now = (hb.config(BLINK) or [{}])[0]
    before = {k: now.get(k) for k in ("username", "password")}
    have = [c.name for c in hb.cameras() if c.maker == "Blink"] if before["password"] else []
    if have and input(f"Blink is signed in already ({', '.join(have)}). Sign in again? [y/N] ").strip().lower() != "y":
        return _choose(hb)
    print(NOTE.format(minutes=settings.load().get("daily_minutes") or PLUGGED_IN_MINUTES))
    said, typed, since = "", False, time.time()
    _when_ended(_stop)
    try:
        email = input("Blink email: ").strip()
        password = getpass.getpass("Blink password (stays hidden): ")
        typed = True
        hb.owner_settings(BLINK, {"username": email, "password": password, "pin": None})
        print("signing in, about half a minute ...")
        said, words = _restart(hb)
        for ask in ("Blink has sent you a code. Type it here: ",
                    "Blink did not take that code. If a newer one has arrived, type it here (or only Enter to stop): "):
            if said not in ("code", "wrong code") or not (code := input(ask).strip()):
                break
            hb.owner_settings(BLINK, {"pin": code})
            print("checking it ...")
            said, words = _restart(hb)
    except (KeyboardInterrupt, EOFError):
        said = "stopped"
    finally:  # a wrong password must not stay: the plugin would try it again and again, and Blink lock the account
        try:
            _when_ended(signal.SIG_IGN)
        except KeyboardInterrupt:  # closing a window first ends the input, and its signal arrives only here
            pass
        if typed:
            hb.owner_settings(BLINK, {"pin": None, **({} if said == "ok" else before)})
            for copy in hb.call("GET", "/config-editor/backups"):  # Homebridge copies its settings before every change
                if int(copy["id"]) >= since * 1000:
                    hb.call("DELETE", f"/config-editor/backups/{copy['id']}")
            if said != "ok":
                hb.restart()
        _when_ended(signal.SIG_DFL)
    if said != "ok":
        sys.exit(f"\nNot signed in: {MEANS.get(said, 'you stopped it.')} What you typed has been removed again"
                 f"{', and the sign-in from before is back' if before['password'] else ''}.")
    print(f"Signed in. Blink has {words}.")
    _choose(hb)


def _restart(hb: Homebridge, wait_s: float = 120) -> tuple[str, str]:
    """Restart Homebridge and wait for what the plugin says about its sign-in."""
    lines = list(hb.log(wait_s, restart=True, until="|".join(pattern for _, pattern in SAYS)))
    for said, pattern in SAYS:
        for line in lines:
            if m := re.search(pattern, line):
                return said, m[m.lastindex or 0]
    return "silent", ""


def _choose(hb: Homebridge) -> None:
    """Which camera looks at Tony, and does it work?"""
    deadline = time.time() + 120
    while not (cameras := [c for c in hb.cameras() if c.maker == "Blink"]):
        if time.time() > deadline:
            sys.exit("Blink is signed in, but Homebridge shows no camera yet. Is one set up in the Blink app?")
        time.sleep(2)
    pick = cameras[0]
    if len(cameras) > 1:
        print("Which camera looks at Tony?")
        for i, c in enumerate(cameras, 1):
            print(f"  {i}. {c.name}")
        while not ((n := input("Number: ").strip()).isdigit() and 1 <= int(n) <= len(cameras)):
            pass
        pick = cameras[int(n) - 1]
    _save({**settings.load(), "desk_camera": pick.name})
    if pick.battery:
        print(f"{pick.name} runs on batteries. Live view empties them quickly, so Tony looks at most 10 minutes a day. "
              "Plugged into USB power it can be more (daily_minutes in the settings).")
    print(f"Opening {pick.name} ...")
    from .cli import check

    check()


def page() -> None:
    if not sys.stdin.isatty():
        sys.exit("the owner runs this in a terminal: ssh -t pi@tonypi.local tonypi-home page")
    hb = Homebridge.from_settings()
    name = input("Name for your login: ").strip()
    password = getpass.getpass("Choose a password (stays hidden): ")
    if not name or len(password) < 8 or password != getpass.getpass("Again: "):
        sys.exit("a name, and the same password of at least 8 characters twice, please")
    try:
        hb.call("POST", "/users", {"name": name, "username": name.lower(), "password": password, "admin": True})
    except HomebridgeError as e:
        sys.exit(str(e))
    print(f"Done: sign in as {name.lower()} at {hb.page().removesuffix('/plugins')}")
