"""Where Tony's files live. TONYPI_RUN_DIR moves them all, so a simulated Tony never meets the real one."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def run_dir() -> Path:
    """Sockets, events and shared memory. On the robot /run/tonypi: RAM-backed, and unlike /dev/shm it is not emptied
    by logind when the last ssh session ends. Without it (a laptop, a test) a per-user temporary directory."""
    if env := os.environ.get("TONYPI_RUN_DIR"):
        return Path(env)
    system = Path("/run/tonypi")
    if system.is_dir() and os.access(system, os.W_OK):
        return system
    return Path(tempfile.gettempdir()) / f"tonypi-{os.getuid()}"


def user_dir() -> Path:
    """Tony's own data (moves, calibration, job log, what he learned about his body): survives reboots and reinstalls.
    A run dir of one's own has its own: how strong a simulated Tony's servos are is nothing the real one should learn."""
    if env := os.environ.get("TONYPI_USER_DIR"):
        return Path(env)
    if env := os.environ.get("TONYPI_RUN_DIR"):
        return Path(env) / "user"
    return Path.home() / ".local/share/tonypi"


def robot_lock() -> Path:
    """Held (flock) by whoever needs the body for a while: a learning batch, a self-made move, a test by hand."""
    if env := os.environ.get("TONYPI_ROBOT_LOCK"):
        return Path(env)
    if env := os.environ.get("TONYPI_RUN_DIR"):
        return Path(env) / "robot.lock"
    return Path("/run/lock/tonypi-robot.lock")
