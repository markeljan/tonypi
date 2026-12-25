"""The newest version of him, when his human asks for it ("update yourself"). tools/update.sh does the work, in a unit of
its own, because it restarts whoever asked: `journalctl -u tonypi-update -o cat` has what it did and the way back."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
IN_S = 8  # so long he has to say that he is gone for a moment


def _run(*args: str) -> str:
    """What it prints. ValueError with its last words when it fails."""
    try:
        got = subprocess.run(args, cwd=REPO, capture_output=True, text=True, timeout=45, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ValueError(f"{args[0]}: {e}") from None
    if got.returncode:
        raise ValueError((got.stderr or got.stdout).strip()[-300:] or f"{' '.join(args[:2])} failed")
    return got.stdout.strip()


def update() -> list[str]:
    """Begins it if there is a newer version, and says what is new in it, the latest first. ValueError: not now."""
    _run("git", "fetch", "-q", "origin")
    new = _run("git", "log", "--no-merges", "--format=%s", "HEAD..origin/main").splitlines()
    if new:
        if changed := _run("git", "status", "--porcelain", "--untracked-files=no"):
            raise ValueError(f"somebody is at work on my code: {changed[:200]}")
        _run("sudo", "systemd-run", "--collect", "--unit=tonypi-update", "--uid=pi", "--setenv=TONYPI_TELL=1",
             f"--on-active={IN_S}", "--timer-property=AccuracySec=1", str(REPO / "tools/update.sh"))
    return new
