"""tonyd: the body daemon (single owner of the controller board and camera). See server.py."""

import os

from tonypi.core.paths import run_dir


def sock_path() -> str:
    return os.environ.get("TONYD_SOCK") or str(run_dir() / "tonyd.sock")
