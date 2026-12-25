"""His pulse: one row a minute about his battery, his warmth and his computer, in a file that survives a power cut.

When he falls silent the last rows say what came before: an empty battery, heat, a full memory, a loose network cable.
And when his charging cable is in but the battery goes down all the same, he says so himself.

`cut_off` is for the moment when nobody answers him over the network: whether it is his own cable, which whoever stands
beside him can mend.
"""

from __future__ import annotations

import logging
import os
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

from tonypi.core.paths import user_dir

log = logging.getLogger("tonypi.tonyd")
SAMPLES, SAMPLE_S = 30, 2.0  # one row a minute
KEEP_BYTES = 300_000  # twice this much is kept, about eight days
HEAD = "time,volts,volts_per_hour,servo_c,computer_c,load,free_mb,network,rested"
LOOK_BACK_S, LEAST_S = 2400, 1500  # how his battery changes, from the minutes at rest out of the last 40, at least 25 apart
NOT_CHARGING = -0.12  # volts an hour. His computer alone takes about 0.25 when nothing charges him
NOT_FULL_V = 12.3  # above this a charger may have stopped because he is full
AGAIN_S = 3 * 3600
DAY = 1440  # rows
LOOSE = "I can't reach my mind. My network cable has come out. Can you push it back in?"
STUCK = "I can't reach my mind. My network has stopped. Can you pull out my network cable, and push it back in?"


class Now(NamedTuple):
    battery_mv: int | None
    servo_c: int | None
    rests: bool  # motors off and nothing to do: they would bend the battery's voltage
    plugged_in: bool  # as far as he was told


class Pulse:
    def __init__(self, path: Path, look: Callable[[], Now], warn: Callable[[str], None]) -> None:
        self.path, self.look, self.warn = path, look, warn
        self.rested: deque[tuple[float, float]] = deque()  # (when, volts) of the minutes at rest
        self.per_hour: float | None = None  # volts; + = he is being charged
        self.draining = False  # plugged in, and his battery goes down all the same
        self.warned = -1e9
        self.sent: dict[str, str] = {}  # what each network port had sent a minute ago
        self._over = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._run, name="pulse", daemon=True).start()

    def close(self) -> None:
        self._over.set()

    def _run(self) -> None:
        seen = []
        while not self._over.wait(SAMPLE_S):
            try:
                seen.append(self.look())
                if len(seen) == SAMPLES:
                    minute, seen = seen, []
                    self.beat(time.monotonic(), minute)
            except Exception:
                log.exception("pulse")

    def beat(self, now: float, minute: Sequence[Now]) -> None:
        known, last, rested = [s.battery_mv for s in minute if s.battery_mv], minute[-1], all(s.rests for s in minute)
        volts = statistics.median(known) / 1000 if known else None
        if rested and volts:
            self.rested.append((now, volts))
        while self.rested and now - self.rested[0][0] > LOOK_BACK_S:
            self.rested.popleft()
        self.per_hour = trend(self.rested)
        self._write(volts, last.servo_c, rested)
        self.draining = bool(last.plugged_in and volts and volts < NOT_FULL_V
                             and self.per_hour is not None and self.per_hour < NOT_CHARGING)
        if self.draining and now - self.warned > AGAIN_S:
            self.warned = now
            self.warn(f"I am plugged in, but my battery is still going down. It is at {volts:.1f} volts. "
                      "Can you look at my charger?")

    def _write(self, volts: float | None, servo_c: int | None, rested: bool) -> None:
        before, self.sent = self.sent, ports()
        network = "+".join(p + " stuck" * (before.get(p) == n) for p, n in sorted(self.sent.items())) or "none"
        row = (time.strftime("%Y-%m-%dT%H:%M:%S%z"), volts and f"{volts:.3f}", self.per_hour and f"{self.per_hour:.2f}",
               servo_c, *computer(), network, int(rested))
        if self.path.exists() and self.path.stat().st_size > KEEP_BYTES:
            os.replace(self.path, self.path.with_suffix(".old.csv"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            if not f.tell():
                f.write(HEAD + "\n")
            f.write(",".join("" if x is None else str(x) for x in row) + "\n")
            f.flush()
            os.fsync(f.fileno())


def trend(points: Sequence[tuple[float, float]]) -> float | None:
    """Volts an hour through (seconds, volts), or None while they say too little."""
    if len(points) < 12 or points[-1][0] - points[0][0] < LEAST_S:
        return None
    return 3600 * statistics.linear_regression(*zip(*points)).slope


def read(path: Path | str) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def ports() -> dict[str, str]:
    """The network ports that are up, with the packets each has sent. One that sent none for a whole minute is stuck: a
    Raspberry Pi 5's does that now and then (provision/files/tonypi-net-check)."""
    return {p.name: read(p / "statistics/tx_packets") for p in Path("/sys/class/net").glob("*")
            if p.name != "lo" and read(p / "operstate") == "up"}


def cut_off(path: Path | None = None) -> str:
    """What he says when nobody answers him and it is his own cable: LOOSE, STUCK, or nothing when that is not to blame. Only
    a cable that was in within the last day has come out: he may as well live on Wi-Fi."""
    try:
        rows = (path or user_dir() / "pulse.csv").read_text().splitlines()[-DAY:]
    except OSError:
        return ""
    seen = [row.split(",")[HEAD.split(",").index("network")] for row in rows if row.count(",") == HEAD.count(",")]
    if cables := [p for p in ports() if p.startswith("e")]:
        return STUCK if seen and all(f"{p} stuck" in seen[-1] for p in cables) else ""
    return LOOSE if any(s.startswith("e") for s in seen) else ""


def computer() -> tuple[float | None, float, int | None]:
    """Degrees C, load, free memory in MB."""
    heat = read("/sys/class/thermal/thermal_zone0/temp")
    memory = dict(line.split(":") for line in read("/proc/meminfo").splitlines() if ":" in line)
    free = int(memory["MemAvailable"].split()[0]) // 1024 if "MemAvailable" in memory else None
    return round(int(heat) / 1000, 1) if heat else None, round(os.getloadavg()[0], 2), free
