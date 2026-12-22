"""Hiwonder's recorded moves: the owner's own imports, else the 116 official ones that ship in data/original (MIT)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

REPO_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
# How frames are sent, on the robot (tonyd/motor.py) and in the simulator (lab/physics.py). A servo starts every timed
# move from where the joint is, and under load the joint hangs a little below its target. Told to take until the next
# frame, it keeps setting out from below and holds only half as stiffly. So in a stream (frames up to STREAM_MS long) it
# gets the share ARRIVE of the time to get there, and a joint that stays where it is is not told again. 1.0 = the whole
# time. Still to be compared on the real body: arriving early is a small start and stop with every frame.
STREAM_MS, ARRIVE = 100, 0.4
DATA_DIR = Path(os.environ.get("TONYPI_FACTORY_MOTIONS_DIR", Path.home() / ".local/share/tonypi/factory-motions"))
ORIGINAL_DIR = REPO_DATA_DIR / "original"


def read_factory(name: str, directory: Path = DATA_DIR) -> dict:
    for folder in (directory, ORIGINAL_DIR):
        if (path := folder / f"{name}.json").is_file():
            return json.loads(path.read_text())
    raise ValueError(f"factory motion {name!r} missing in {directory}; import your own actions with "
                     "tools/import_factory_motions.py (see docs/FACTORY_MOTIONS.md)")


def move_ms(frame_ms: int) -> int:
    """How long the servos get for a frame of this length."""
    return frame_ms if frame_ms > STREAM_MS else max(20, round(frame_ms * ARRIVE))


@dataclass
class Frame:
    ms: int
    pos: dict[int, int]


@dataclass
class Motion:
    name: str
    frames: list[Frame]

    @property
    def duration_ms(self) -> int:
        return sum(f.ms for f in self.frames)


def load(name: str, directory: Path = DATA_DIR) -> Motion:
    raw = read_factory(name, directory)
    return Motion(raw["name"], [Frame(f["ms"], {int(k): v for k, v in f["pos"].items()}) for f in raw["frames"]])

