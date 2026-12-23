"""Tony's own files, for a robot that somebody switches off whenever they like.

What was written in the last half minute is not on the disk yet then, and a new file can be there with nothing in it: the
file system (ext4) writes its name first. So `keep` makes sure of a new one before it gets its name, and `kept` goes on
without a file that says nothing. One damaged file never keeps him from starting.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

log = logging.getLogger("tonypi.files")
_told: set[Path] = set()


def keep(path: Path, data, mode: int = 0o666) -> None:
    """Write `data` as JSON, a string as it is. Whoever reads the file finds the old content or the new, never a part."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}")
    with open(part, "w", opener=lambda name, flags: os.open(name, flags, mode)) as f:
        f.write(data if isinstance(data, str) else json.dumps(data, indent=1) + "\n")
        if not path.exists():  # when a file replaces another, ext4 does this by itself, and nobody waits for the disk
            f.flush()
            os.fsync(f.fileno())
    part.replace(path)


def kept(path: Path, default=None):
    """What `keep` wrote, or `default` when there is no such file or nothing in it that makes sense."""
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default
    except (OSError, ValueError) as e:
        if path not in _told:
            _told.add(path)
            log.warning("%s is damaged, going on without it: %s", path, e)
        return default
