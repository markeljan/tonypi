"""Tony's hardware description, `robot.yaml`: which servos he has, their names, and what each has stored in itself."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml


@cache
def servos() -> dict[int, dict]:
    """His 16 body servos (the grippers of the bigger model are not on him)."""
    rows = yaml.safe_load(Path(__file__).with_name("robot.yaml").read_text())["bus_servos"]
    return {i: row for i, row in rows.items() if not row.get("optional")}


def eeprom() -> dict[int, dict]:
    """The settings every servo has to have stored: the offset that lines its joint up, and its whole range. All moves
    were made with these."""
    return {i: {"offset": row["deviation"], "limits": [0, 1000]} for i, row in servos().items()}
