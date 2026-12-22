"""Keyframe motion library, converted from Hiwonder's .d6a files."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

REPO_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
DATA_DIR = Path(os.environ.get("TONYPI_FACTORY_MOTIONS_DIR", Path.home() / ".local/share/tonypi/factory-motions"))


def read_factory(name: str, directory: Path = DATA_DIR) -> dict:
    try:
        return json.loads((directory / f"{name}.json").read_text())
    except FileNotFoundError as exc:
        raise ValueError(f"factory motion {name!r} missing in {directory}; "
                         "import your own actions with tools/import_factory_motions.py "
                         "(see docs/FACTORY_MOTIONS.md)") from exc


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


def available(directory: Path = DATA_DIR) -> list[str]:
    return sorted(p.stem for p in directory.glob("*.json"))
