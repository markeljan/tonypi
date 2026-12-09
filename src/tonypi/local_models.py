"""Local models switch: whether Tony may run models on the Pi itself (owner's direction, 2026-12-09).

Tony thinks with flagship cloud models over wifi. The on-device models (LFM3-Omni on llama-server, sherpa-onnx speech
recognition, Piper TTS) stay installed but are governed by one setting:

  off       (default) never load or use a local model. A cloud failure is retried; Tony stays quiet meanwhile.
  on        local only: the offline LFM3 agent (tonypi-agent) is Tony's brain, sherpa hears, Piper speaks.
  fallback  cloud first; local models stand in while the internet is down or cloud inference keeps failing, and
            stand down again once the cloud answers.

The mode comes from TONYPI_LOCAL_MODELS when set, else from ~/.config/tonypi/local-models.json ({"mode": ...}),
else "off". `tonypi-models status | set off|on|fallback [--apply]` reads and writes it.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path

MODES = ("off", "on", "fallback")
DEFAULT = "off"
CONFIG = Path(os.environ.get("TONYPI_LOCAL_MODELS_FILE", str(Path.home() / ".config/tonypi/local-models.json")))
# Hosts the cloud brain and senses use; any one answering on 443 counts as online.
PROBE_HOSTS = tuple(h for h in os.environ.get(
    "TONYPI_ONLINE_HOSTS", "api.openai.com,chatgpt.com,api.anthropic.com").split(",") if h)


def mode() -> str:
    """The current mode (re-read each call, so `tonypi-models set` applies without a restart where possible)."""
    env = os.environ.get("TONYPI_LOCAL_MODELS", "").strip().lower()
    if env in MODES:
        return env
    try:
        value = str(json.loads(CONFIG.read_text()).get("mode", DEFAULT)).lower()
    except (OSError, ValueError, AttributeError):
        return DEFAULT
    return value if value in MODES else DEFAULT


def set_mode(value: str) -> str:
    value = value.strip().lower()
    if value not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG.with_suffix(".tmp")
    tmp.write_text(json.dumps({"mode": value, "set_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")
    tmp.replace(CONFIG)
    return value


def allowed() -> bool:
    """May a local model be loaded at all?"""
    return mode() != "off"


def local_only() -> bool:
    return mode() == "on"


class Connectivity:
    """Is the internet (the cloud models) reachable? A TCP connect to PROBE_HOSTS:443, cached for `ttl_s`."""

    def __init__(self, hosts: tuple[str, ...] = PROBE_HOSTS, ttl_s: float = 10.0, timeout_s: float = 2.0,
                 clock=time.monotonic) -> None:
        self.hosts, self.ttl_s, self.timeout_s, self.clock = hosts, ttl_s, timeout_s, clock
        self._t, self._ok = -1e9, True
        self._lock = threading.Lock()

    def _probe(self) -> bool:
        for host in self.hosts:
            try:
                with socket.create_connection((host, 443), timeout=self.timeout_s):
                    return True
            except OSError:
                continue
        return False

    def online(self) -> bool:
        with self._lock:
            if self.clock() - self._t < self.ttl_s:
                return self._ok
        ok = self._probe()
        with self._lock:
            self._t, self._ok = self.clock(), ok
        return ok


class CloudHealth:
    """Counts consecutive cloud inference failures for one service; `failing` once `threshold` in a row failed.
    A success clears it. Used to decide when the local models stand in (fallback mode)."""

    def __init__(self, threshold: int = 2) -> None:
        self.threshold, self.failures, self.last_error = threshold, 0, ""

    def ok(self) -> None:
        self.failures, self.last_error = 0, ""

    def failed(self, error: object = "") -> None:
        self.failures += 1
        self.last_error = str(error)[:200]

    @property
    def failing(self) -> bool:
        return self.failures >= self.threshold


def use_local(health: CloudHealth | None = None, net: Connectivity | None = None) -> bool:
    """Should the local models do this job right now? off: never; on: always; fallback: when the cloud keeps failing
    or the internet is down."""
    m = mode()
    if m == "off":
        return False
    if m == "on":
        return True
    if health is not None and health.failing:
        return True
    return net is not None and not net.online()


# ---- CLI ---------------------------------------------------------------------------------------------------------

def _systemctl(*args: str) -> None:
    subprocess.run(["sudo", "systemctl", *args], check=False)


def apply(value: str) -> list[str]:
    """Make the Pi's services match the mode (on the robot): llama-server only when local models may run, and the
    brain unit that fits (on: the offline agent; off / fallback: live mode)."""
    done = []
    if value == "off":
        _systemctl("disable", "--now", "tonypi-llm.service")
        done.append("tonypi-llm disabled and stopped (frees ~3 GB)")
    else:
        _systemctl("enable", "tonypi-llm.service")
        if value == "on":
            _systemctl("start", "tonypi-llm.service")
        done.append("tonypi-llm enabled" + (" and started" if value == "on" else " (starts when needed)"))
    from tonypi import switch

    target = "local" if value == "on" else "live"
    if switch.current() != target:
        switch.request_switch(target)
        done.append(f"switching the brain to {switch.LABEL[target]}")
    return done


def main() -> None:
    ap = argparse.ArgumentParser(prog="tonypi-models", description="Tony's local models: off | on | fallback")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("status", help="show the mode and whether the cloud is reachable")
    s = sub.add_parser("set", help="set the mode")
    s.add_argument("mode", choices=MODES)
    s.add_argument("--apply", action="store_true", help="also start/stop tonypi-llm and switch the brain unit")
    args = ap.parse_args()
    if args.cmd == "set":
        value = set_mode(args.mode)
        print(f"local models: {value} (saved to {CONFIG})")
        if os.environ.get("TONYPI_LOCAL_MODELS") and os.environ["TONYPI_LOCAL_MODELS"] != value:
            print(f"note: TONYPI_LOCAL_MODELS={os.environ['TONYPI_LOCAL_MODELS']} in this environment overrides it")
        if args.apply:
            for line in apply(value):
                print(" -", line)
        else:
            print("restart tonypi-voice (or pass --apply) for running services to follow it")
        return
    print(json.dumps({"mode": mode(), "config": str(CONFIG), "online": Connectivity().online()}))


if __name__ == "__main__":
    main()
