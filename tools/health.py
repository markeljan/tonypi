#!/usr/bin/env python3
"""Is Tony all right? One line for each part of him. Only looks, never moves; exit code 1 when something is wrong.

    uv run python tools/health.py [--wait SECONDS]     # --wait: he has just been started, give him this long
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import subprocess
import sys
import time

from tonypi.core import bus
from tonypi.core.client import LabClient
from tonypi.core.feed import BodyFeed, Eye
from tonypi.core.paths import run_dir, user_dir
from tonypi.tonyd.client import TonydClient

SOLES_OFF_MM = 5
DARK = 50  # the mean of a picture, 0 to 255. In the dark the camera keeps its eye open for longer and takes fewer of them
TOOLS = "http://127.0.0.1:8765/mcp"


class Wrong(Exception):
    """What is wrong with it."""


def per_second(newest) -> float:
    """How many new samples or frames `newest` shows in a second."""
    first, t = newest(), time.monotonic()
    time.sleep(1)
    last = newest()
    if last is None:
        raise Wrong("nothing comes from it")
    return 0.0 if first is None else (last.seq - first.seq) / (time.monotonic() - t)


def body() -> str:
    client = TonydClient()
    client.state()
    t = time.monotonic()
    s = client.state()
    ms = 1000 * (time.monotonic() - t)
    client.close()
    feed = BodyFeed()
    rate = per_second(lambda: feed.latest(1.0))
    if rate < 80:
        raise Wrong(f"only {rate:.0f} samples a second, there should be 100")
    if not s["hottest"] or not s["battery_mv"]:
        raise Wrong("the servos or the battery do not answer")
    _, joint, deg = s["hottest"]
    trend = s.get("battery_per_hour")
    return (f"answers in {ms:.1f} ms, {rate:.0f} samples a second, battery {s['battery_mv'] / 1000:.1f} V"
            + (f" ({trend:+.2f} V an hour)" if trend is not None else "")
            + f", hottest servo {joint} {deg} C, tilt {s['tilt_deg']}, {s['torque_on']} motors on"
            + (", STOPPED until his human asks him for something" if s["stop_latched"] else ""))


def camera() -> str:
    eye = Eye()
    rate = per_second(lambda: eye.latest(1.0))
    dark = (frame := eye.latest(1.0)) is not None and frame.bgr.mean() < DARK
    if rate < (3 if dark else 10):
        raise Wrong(f"only {rate:.0f} pictures a second")
    return f"{rate:.0f} pictures a second{', it is dark where he looks' if dark else ''}"


def lab() -> str:
    w = LabClient().call("world", timeout=5)
    k, off = w["stiffness"], w["soles_off_mm"]
    if off is not None and off > SOLES_OFF_MM:
        raise Wrong(f"joint zeros: he stands, but his soles are {off} mm from lying flat (docs/MOTION_LAB.md)")
    return (f"has compared {w['moves_seen']} real moves, servo stiffness {k['believes']} give or take {k['give_or_take']}"
            + ("" if off is None else f"; soles flat within {off} mm"))


def tools() -> str:
    """What his everyday brain can do: everything the tool server offers, and nothing of the learning tools."""
    from mcp import Client

    async def names() -> set[str]:
        async with asyncio.timeout(10), Client(TOOLS) as c:
            return {t.name for t in (await c.list_tools()).tools}

    try:
        with socket.create_connection(("127.0.0.1", 8765), 2):  # says plainly that nobody is there
            found = asyncio.run(names())
    except ExceptionGroup as e:
        raise Wrong(str(e.exceptions[0])) from e
    if "move" not in found or "set_torque" in found:
        raise Wrong("his everyday brain has " + ("the learning tools (joints, torque, calibration): TONYPI_MCP_PROFILE is set "
                                                 "for tonypi-mcp" if "set_torque" in found else "no way to move"))
    return f"{len(found)} for his everyday brain, at {TOOLS}"


def voice() -> str:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(5)
        s.connect(str(run_dir() / "voice.sock"))
        s.sendall(b'{"op": "ping"}\n')
        if not json.loads(s.makefile().readline()).get("ok"):
            raise Wrong("it does not answer")
    return "answers"


def services() -> str:
    def ask(*args: str) -> str:
        return subprocess.run(["systemctl", *args], capture_output=True, text=True, check=True).stdout

    names = [line.split()[0] for line in ask("list-unit-files", "tonypi-*.service", "homebridge.service",
                                             "--state=enabled", "--no-legend").splitlines()]
    units = [dict(line.split("=", 1) for line in block.splitlines())
             for block in ask("show", "-p", "Id,Type,ActiveState", *names).strip().split("\n\n")]
    down = [u["Id"] for u in units if u["ActiveState"] == "failed" or u["Type"] != "oneshot" and u["ActiveState"] != "active"]
    if down:
        raise Wrong("not running: " + ", ".join(down))
    return f"all {len(units)} run"


def files() -> str:
    """What he keeps. If the power went while he wrote, a file can be damaged, and he goes on without it."""
    damaged, n = [], 0  # simulation/ has the model of his body, and JSON files that nobody reads any more
    for n, path in enumerate((p for p in user_dir().rglob("*.json") if user_dir() / "simulation" not in p.parents), 1):
        try:
            json.loads(path.read_text())
        except ValueError:
            damaged.append(str(path.relative_to(user_dir())))
    if damaged:
        raise Wrong(f"damaged, he goes on without: {', '.join(damaged)}")
    return f"all {n} can be read"


PARTS = (services, body, camera, lab, tools, voice, files)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wait", type=float, default=0, help="seconds until everything has to work")
    ap.add_argument("--tell", action="store_true", help="he has just been updated, and says how it went")
    args = ap.parse_args()
    end, wrong = time.monotonic() + args.wait, []
    for part in PARTS:
        while True:
            try:
                ok, text = True, part()
            except (Wrong, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as e:
                ok, text = False, str(e)
            if ok or time.monotonic() > end:
                break
            time.sleep(1)
        if not ok:
            wrong.append(part.__name__)
        print(f"{'ok   ' if ok else 'WRONG'} {part.__name__:9} {text}", flush=True)
    if args.tell:
        how = f"but something is wrong with my {' and my '.join(wrong)}" if wrong else "and every part of me works"
        bus.publish("warn", {"text": f"I have my newest version now, {how}.", "kind": "update"}, src="shell")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
