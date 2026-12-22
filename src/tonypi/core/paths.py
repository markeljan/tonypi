"""Where Tony's files live. TONYPI_RUN_DIR and TONYPI_USER_DIR move them, so a simulated Tony never meets the real one."""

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
    """Tony's own data (moves, calibration, job log): survives reboots and reinstalls."""
    return Path(os.environ.get("TONYPI_USER_DIR", Path.home() / ".local/share/tonypi"))
