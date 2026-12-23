"""Settings and paths. ~/.config/tonypi/home.json (chmod 600: it holds Homebridge's password), written by
provision/homebridge.sh:

    {"homebridge": {"url": "http://127.0.0.1:8581", "username": "tony", "password": "..."},
     "desk_camera": "Desk",      the camera that watches Tony; empty = the only one, or the one called desk
     "daily_minutes": 120,       most live view a day (without it: 120, or 10 for a camera on batteries)
     "auto_watch": true,         open the desk camera by itself while Tony moves
     "place": "the carpet",      where Tony may walk, in words that a vision model finds in the desk camera's picture
     "allow": ["Front door"]}    locks, garage doors and alarms the agent may switch; only the owner edits this
"""

from __future__ import annotations

import json
import os
from pathlib import Path

CONFIG = Path(os.environ.get("TONYPI_HOME_CONFIG", Path.home() / ".config/tonypi/home.json"))
DATA = Path(os.environ.get("TONYPI_HOME_DATA", Path.home() / ".local/share/tonypi/home"))
EYE_URL = os.environ.get("TONYPI_DESK_EYE", "http://127.0.0.1:8771")


def load() -> dict:
    try:
        return json.loads(CONFIG.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise RuntimeError(f"cannot read {CONFIG}: {e}") from e


def place() -> str:
    return load().get("place") or "the carpet"
