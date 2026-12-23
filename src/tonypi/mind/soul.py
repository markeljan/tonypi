"""Who he is, in front of every prompt: soul.md first, then the role he plays right now (roles/<role>.md)."""

from __future__ import annotations

import os
from pathlib import Path

ROLES = Path(__file__).parent / "roles"
SOUL = Path(__file__).resolve().parents[3] / "soul.md"  # the root of the repository, where the owner edits it


def soul() -> str:
    """The character, read each time: an edit counts from the next conversation on."""
    return Path(os.environ.get("TONYPI_SOUL") or SOUL).read_text().strip()


def role(name: str) -> str:
    return (ROLES / f"{name}.md").read_text().strip()


def prompt(name: str, *blocks: str) -> str:
    """The whole system prompt for a role. What changes often (memory, the body, the time) goes last, in `blocks`, so
    a provider can keep the rest in its cache."""
    return "\n\n".join(x.strip() for x in (soul(), role(name), *blocks) if x and x.strip())
