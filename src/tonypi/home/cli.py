"""tonypi-home: serve (the service), or ask it something from a terminal.

    tonypi-home serve
    tonypi-home status | where | devices | cameras | moves | scan | plugins search=hue
    tonypi-home picture camera=Desk > now.jpg         any GET of service.py; key=value become its parameters
    tonypi-home check                                 does the desk camera work? Opens it for 20 s and reports
    tonypi-home log                                   the end of Homebridge's log
    tonypi-home setup | blink | page                  once, at the robot's terminal: see owner.py
"""

from __future__ import annotations

import json
import logging
import sys
import time

from . import desk


def main() -> None:
    what, *rest = sys.argv[1:] or ["help"]
    if what == "serve":
        from .service import serve

        logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
        return serve()
    if what in ("help", "-h", "--help"):
        return print(__doc__)
    if what in ("setup", "blink", "page", "log"):
        from . import owner
        from .homebridge import Homebridge, HomebridgeError

        try:
            return print(*Homebridge.from_settings().log(), sep="\n") if what == "log" else getattr(owner, what)(*rest)
        except HomebridgeError as e:
            sys.exit(f"{e.code}: {e}")
    try:
        if what == "check":
            return check()
        a = desk.get(what, timeout=150, **dict(r.split("=", 1) for r in rest))
    except desk.HomeError as e:
        sys.exit(f"{e.code}: {e}")
    if a.headers.get("content-type") == "application/json":
        return print(json.dumps(a.json(), indent=1))
    if sys.stdout.isatty():
        sys.exit(f"{what} is {len(a.data)} bytes of {a.headers.get('content-type')}; send it to a file with > name")
    sys.stdout.buffer.write(a.data)


def check(seconds: float = 20) -> None:
    status = desk.get("status").json()
    if not status["homebridge"]["ok"]:
        sys.exit(f"Homebridge: {status['homebridge']['problem']}")
    print("Homebridge:", ", ".join(f"{c['name']} ({c['maker']} {c['model']})" for c in status["homebridge"]["cameras"])
          or "no camera yet")
    asked = time.time()
    with desk.watching("check", seconds + 60):
        print(f"first live picture after {time.time() - asked:.1f} s")
        time.sleep(seconds)
        eye = desk.get("status").json()["eyes"]["desk"]
        s = eye["session"] or {}
        print(f"{s.get('pictures')} pictures of {s.get('size')} in {s.get('live_s', 0):.0f} s, {s.get('kbps')} kbit/s, "
              f"{s.get('lost')} packets lost, today {eye['today']['minutes']} of {eye['today']['limit']:.0f} minutes")
        if s.get("missed_s"):
            print(f"in between nothing came for {s['missed_s']:.1f} s: most often the camera's Wi-Fi is weak")
        try:
            print(f"sound: average {desk.get('sound', last=5).headers['x-loudness-dbfs']} dBFS")
        except desk.HomeError as e:
            print("sound:", e)
