"""tonypi-voice: his ears, his mouth and the live voice between them (service.py)."""

from pathlib import Path

from tonypi.core.paths import run_dir


def sock() -> Path:
    """Where the voice service answers."""
    return run_dir() / "voice.sock"
