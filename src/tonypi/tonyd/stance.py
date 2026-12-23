"""How he stands when there is nothing to do: a pose that somebody gave him with their hands.

Everything he does begins and ends with bent knees (motion/gait.stand), because from there he can walk, squat and catch
himself. Nobody stands around like that. So once he is done, and before his motors let go, he goes into his stance. It
is kept as servo counts, exactly as his joints were when somebody had put him like that and he stood there by himself,
limp: what has carried him once without any power carries him again, whatever a model of him says.

Without one he stays in the stand he acts from. No stance is ever thrown away: the file lists all of them, the newest
last, and one that is not wanted any more says so in "off".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from tonypi.core.files import keep, kept
from tonypi.tonyd.motor import IDS

HANDS = 5  # counts: a limp joint that moved so far was moved by somebody
MEANT_S = 60  # "stand like this" means the pose before his own gestures for so long


class Stance:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._read: tuple[object, dict[int, int] | None] = (None, None)

    @property
    def raw(self) -> dict[int, int] | None:
        """Servo counts as the joints read them. None: he has none."""
        try:
            stamp = (st := self.path.stat()).st_mtime_ns, st.st_size
        except OSError:
            return None
        if self._read[0] != stamp:
            row = self._newest(self._rows())
            self._read = stamp, row and _counts(row)
        return self._read[1]

    def every(self) -> list[dict[int, int]]:
        """All that he was ever shown, also those that are off."""
        return [raw for row in self._rows() if (raw := _counts(row))]

    def take(self, pose: Pose) -> None:
        """From now on this is how he stands."""
        if _counts(row := asdict(pose)) is None:
            raise ValueError("a stance is the position of all 16 servos, 0 to 1000")
        keep(self.path, [*self._rows(), row])

    def drop(self, why: str) -> bool:
        """Back to the one he had before, or to none. False when he has none now."""
        rows = self._rows()
        if (row := self._newest(rows)) is None:
            return False
        row["off"] = why
        keep(self.path, rows)
        return True

    def _rows(self) -> list[dict]:
        rows = kept(self.path, [])
        return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []

    @staticmethod
    def _newest(rows: list[dict]) -> dict | None:
        return next((r for r in reversed(rows) if "off" not in r and _counts(r)), None)


def _counts(row: dict) -> dict[int, int] | None:
    try:
        raw = {int(i): int(v) for i, v in row["raw"].items()}
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return raw if set(raw) == set(IDS) and all(0 <= v <= 1000 for v in raw.values()) else None


@dataclass(frozen=True)
class Pose:
    """How he stood: servo counts, how far from upright, and when."""

    raw: dict[int, int]
    tilt_deg: float
    t: float


class Shown:
    """The pose in which hands left him. Who says "stand like this" means that one, also when he has moved his arms while
    he answered and his legs went with them (2026-12-23)."""

    def __init__(self) -> None:
        self.pose: Pose | None = None  # before his own gestures
        self._after: dict[int, int] | None = None  # limp again after them

    def begins(self, pose: Pose | None) -> None:
        """He moves by himself: a gesture by the way, out of standing limp in this pose, or (None) what he was asked for."""
        self.pose, self._after = pose and self.meant(pose), None

    def rests(self, raw: dict[int, int]) -> None:
        self._after = self._after or dict(raw)

    def meant(self, now: Pose) -> Pose:
        was, after = self.pose, self._after or now.raw
        moved = any(abs(now.raw[i] - after[i]) > HANDS for i in IDS)
        return now if was is None or moved or now.t - was.t > MEANT_S else was
