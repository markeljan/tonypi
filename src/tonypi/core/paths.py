"""Where Tony's files live. TONYPI_RUN_DIR moves them all, so a simulated Tony never meets the real one."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

REAL = Path("/run/tonypi")


def run_dir() -> Path:
    """Sockets, events and shared memory. On the robot /run/tonypi: RAM-backed, and unlike /dev/shm it is not emptied
    by logind when the last ssh session ends. Without it (a laptop, a test) a per-user temporary directory."""
    if env := os.environ.get("TONYPI_RUN_DIR"):
        return Path(env)
    if REAL.is_dir() and os.access(REAL, os.W_OK):
        return REAL
    return Path(tempfile.gettempdir()) / f"tonypi-{os.getuid()}"


def _own() -> Path | None:
    """The run dir of a simulated Tony or a test. Not the real one's, also when somebody names it: it is empty after a
    reboot, and nothing that should last may go there."""
    env = os.environ.get("TONYPI_RUN_DIR")
    return Path(env) if env and Path(env).resolve() != REAL.resolve() else None


def user_dir() -> Path:
    """Tony's own data (moves, calibration, job log, what he learned about his body): survives reboots and reinstalls.
    A run dir of one's own has its own: how strong a simulated Tony's servos are is nothing the real one should learn."""
    if env := os.environ.get("TONYPI_USER_DIR"):
        return Path(env)
    return own / "user" if (own := _own()) else Path.home() / ".local/share/tonypi"


def robot_lock() -> Path:
    """Held (flock) by whoever needs the body for a while: a learning batch, a self-made move, a test by hand."""
    if env := os.environ.get("TONYPI_ROBOT_LOCK"):
        return Path(env)
    return own / "robot.lock" if (own := _own()) else Path("/run/lock/tonypi-robot.lock")
