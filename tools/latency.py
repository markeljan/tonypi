"""How long Tony's nerves take, measured on the simulated board (hal/emulator.py): no robot needed.

    uv run python tools/latency.py                      this checkout
    uv run python tools/latency.py --src ../old/src     another version of the code, for a before / after

Starts tonyd on a pseudo-terminal that behaves like the controller board (same protocol, same servo bus timing), then
times from the caller's side: command to first servo moving, stop to every servo standing still, a fall to the moment
the move is given up, and how old the body data is.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tonypi.config import eeprom  # noqa: E402
from tonypi.hal.emulator import Emulator, Puppet  # noqa: E402
from tonypi.lab.calibration import Calibration  # noqa: E402
from tonypi.lab.moves import move_digest, standing  # noqa: E402
from tonypi.tonyd.client import TonydClient, TonydError  # noqa: E402

LAUNCH = """
import os, sys, pathlib
from tonypi.tonyd import server
from tonypi.tonyd.body import Body
run = pathlib.Path(os.environ["TONYPI_RUN_DIR"])
server.STOP_LATCH = run / "stop-latched"
d = server.Tonyd(Body(sys.argv[1])).start()
d.serve(str(run / "tonyd.sock"))
"""


def slow_wave() -> list[dict]:
    up = {str(i): 500 for i in range(1, 17)}
    return [{"ms": 800, "pos": up | {"8": 700, "16": 300}}, {"ms": 800, "pos": up}]


def home(tmp: Path) -> dict[str, str]:
    """A private user directory with one checked move, so the everyday path can be timed."""
    user = tmp / "user"
    (user / "moves").mkdir(parents=True)
    move = {"name": "bench_wave", "description": "timing", "return_to_start": True, "return_ms": 800,
            "keyframes": [{"ms": 800, "pose": {"left_shoulder_pitch": -60, "right_shoulder_pitch": -60}}]}
    (user / "moves/bench_wave.json").write_text(json.dumps(move | {"verified": {"digest": move_digest(move)}}))
    return {"TONYPI_RUN_DIR": str(tmp), "TONYPI_USER_DIR": str(user), "TONYPI_JOBS_LOG": str(user / "jobs.jsonl"),
            "TONYPI_BRAIN_DIR": str(user / "brain"), "TONYPI_LIVE_DIR": str(user / "live"),
            "TONYD_SOCK": str(tmp / "tonyd.sock"), "TONYD_SNAP_DIR": str(tmp)}


def ms(values: list[float]) -> str:
    v = sorted(values)
    return f"{1000 * statistics.median(v):7.1f} ms   (worst of {len(v)}: {1000 * v[-1]:.1f})"


def wait(cond, timeout=5.0, step=0.0005):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if (got := cond()) is not None:
            return got
        time.sleep(step)
    raise TimeoutError("nothing happened")


def first(e: Emulator, kind: str, after: float) -> float | None:
    return next((t for t, k, _ in list(e.log) if k == kind and t >= after), None)


def still_since(e: Emulator, after: float) -> float | None:
    """When the last servo stopped moving: what a person watching the arm would call stopped."""
    s = e.body.servos
    ends = [s.t0[i] + s.dur[i] for i in s.goal if s.on[i]]
    return max([after, *ends]) if all(t <= time.monotonic() for t in ends) else None


def gave_up(e: Emulator, after: float) -> float:
    """The last moment any servo was still driving somewhere."""
    s, last = e.body.servos, after
    while time.monotonic() - last < 0.15:
        now = time.monotonic()
        if any(s.on[i] and now < s.t0[i] + s.dur[i] for i in s.goal):
            last = now
        time.sleep(0.001)
    return last


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=str(ROOT / "src"), help="the src directory of the version to time")
    ap.add_argument("-n", type=int, default=10)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    out: dict[str, list[float]] = {}
    puppet, cal = Puppet(), Calibration()
    puppet.pos.update({s: cal.to_pulse(s, deg) for s, deg in standing().items()})
    with tempfile.TemporaryDirectory() as td, Emulator(puppet, eeprom=eeprom()) as e:
        env = os.environ | home(Path(td)) | {"PYTHONPATH": args.src}
        proc = subprocess.Popen([sys.executable, "-c", LAUNCH, e.device], env=env, stderr=subprocess.DEVNULL)
        try:
            c = TonydClient(str(Path(td) / "tonyd.sock"))
            wait(lambda: c.call("ping") if (Path(td) / "tonyd.sock").exists() else None, 15, 0.05)
            time.sleep(4)  # let it settle and read everything once
            for name, op in (("everyday move: command to first servo", {"op": "execute", "skill": "bench_wave"}),
                             ("raw frames: command to first servo", {"op": "play", "frames": slow_wave()})):
                for _ in range(args.n):
                    t = time.monotonic()
                    c.call(**op)
                    out.setdefault(name, []).append(wait(lambda: first(e, "move", t)) - t)
                    time.sleep(0.25)
                    t = time.monotonic()
                    c.stop()
                    out.setdefault("stop: request to all servos still", []).append(wait(lambda: still_since(e, t)) - t)
                    wait(lambda: None if c.state()["busy"] else True)
                    time.sleep(0.2)
            for name, fn in (("joint positions: time to get them", c.joints), ("full state: time to get it", c.state)):
                for _ in range(30):
                    t = time.monotonic()
                    fn()
                    out.setdefault(name, []).append(time.monotonic() - t)
            for _ in range(3):
                c.call("execute", skill="bench_wave")
                time.sleep(0.2)
                t = time.monotonic()
                e.body.tip(-90, 0.6)
                out.setdefault("fall (0.6 s to the floor): start to servos letting go", []).append(gave_up(e, t) - t)
                e.body.tip(0, 0.01)
                time.sleep(2.0)
        finally:
            proc.terminate()
            proc.wait(5)
    if args.json:
        print(json.dumps({k: [round(1000 * x, 2) for x in v] for k, v in out.items()}))
    else:
        for name, values in out.items():
            print(f"{name:52s} {ms(values)}")


if __name__ == "__main__":
    try:
        main()
    except (TimeoutError, TonydError) as err:
        sys.exit(f"latency: {err}")
