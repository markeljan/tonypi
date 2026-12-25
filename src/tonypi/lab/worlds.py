"""Which world is Tony in? Nobody knows exactly: how slippery the rug is, how strong his servos are today, how far his
joints are off. So a move is tried in many worlds, and `Belief` learns from his real moves which of them are likely.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from tonypi.core.files import keep

from .physics import SIDS, Variant

# What stays the same from move to move: (typical, spread) before he learned anything from his own moves. How stiffly
# his servos hold (stiffness 1 = 12 N m/rad), how the carpet gives way, swings and grips: his recordings of 2026-12-24, the
# turns, the tries on one leg, the beginning of a walk and five get-ups, and Hiwonder's get-ups, all of them at once.
FIELDS = {"friction": (0.6, 0.25), "mass": (1.02, 0.04), "strength": (0.9, 0.07), "stiffness": (2.3, 0.45),
          "lean": (0.0, 1.5), "roll": (0.0, 1.0),  # degrees both ankles are off, forward and sideways
          "soft": (0.5, 0.25),  # mm he sinks in: 0 is a board. Quick swings are like on 0.4, standing on one leg on 0.6
          "ahead": (0.0, 5.0),  # mm his weight is further in front than the model's: the battery, cables, his head
          "damping": (0.2, 0.08)}  # of the floor: each half of a swing is 0.66 to 0.8 of the one before
LOW = np.array([0.35, 0.9, 0.7, 1.0, -5, -4, 0.0, -25, 0.05])
HIGH = np.array([1.6, 1.2, 1.1, 4.4, 5, 4, 1.4, 25, 1.0])
KEEPS = 0.98  # from move to move a property keeps so much of its distance from the typical one: floors change, batteries
# run down, and what his moves do not show slowly becomes a guess again
# What he would say about it once he knows better, in the unit he says it in: (unit, there is more of it, there is less)
SAYS = {"ahead": ("mm", "My weight sits {} mm further in front than I thought.", "My weight sits {} mm further back than I thought."),
        "stiffness": ("", "My joints hold more firmly than I thought.", "My joints give way more than I thought."),
        "friction": ("", "The floor here is less slippery than I thought.", "The floor here is more slippery than I thought."),
        "soft": ("mm", "The floor here is softer than I thought.", "The floor here is harder than I thought."),
        "lean": ("degrees", "I lean {} degrees further back than I thought.", "I lean {} degrees further forward than I thought.")}
JOINT_ERROR_DEG = 1.2  # each joint, different every time (play in the gears, a rough zero)
SLOPE_DEG = 1.5  # the floor under him


def _dice(n: int, rng) -> np.ndarray:
    """A normal random number for every property of n worlds. Whatever came to FIELDS after the first seven has numbers of
    its own: with it a seed still gives the worlds that it gave before."""
    return np.hstack([rng.standard_normal((n, 7)), *(r.standard_normal((n, 1)) for r in rng.spawn(len(FIELDS) - 7))])


def prior(n: int, rng) -> np.ndarray:
    """[n, len(FIELDS)] worlds as he would guess them knowing nothing."""
    typical, spread = np.array(list(FIELDS.values())).T
    return np.clip(typical + spread * _dice(n, rng), LOW, HIGH)


def _guess() -> list:
    """What he guesses knowing nothing, as a file keeps it."""
    return [[what, typical, spread] for what, (typical, spread) in FIELDS.items()]


def variant(row, rng=None) -> Variant:
    """One world. With rng also what changes from moment to moment: the slope and the error of each joint."""
    friction, mass, strength, stiffness, lean, roll, soft, ahead, damping = (float(v) for v in row)
    off = dict.fromkeys(SIDS, 0.0) if rng is None else dict(zip(SIDS, rng.normal(0, JOINT_ERROR_DEG, 16)))
    for sid in (2, 10):
        off[sid] += lean
    for sid in (1, 9):
        off[sid] += roll
    slope = (0.0, 0.0) if rng is None else tuple(rng.normal(0, SLOPE_DEG, 2))
    return Variant(friction, mass, strength, stiffness, soft, damping, slope, tuple(off[s] for s in SIDS), ahead)


def sample(n: int, seed: int = 0) -> list[Variant]:
    """n worlds to try a move in; the same seed gives the same ones."""
    rng = np.random.default_rng(seed)
    return [variant(row, rng) for row in prior(n, rng)]


TYPICAL = variant([typical for typical, _ in FIELDS.values()])  # the one that is most like his, to begin with


class Belief:
    """A few dozen candidate worlds, each as likely as his real moves make it (a particle filter).

    What he has learned counts on the simulator he compared himself with, and on FIELDS, which somebody fits anew to his
    recordings whenever that is corrected: then he begins again from the new first guess. centre: how far in front the
    model has its weight (Physics.centre_mm). `ahead` counts from there, so that alone may change."""

    def __init__(self, path: Path | None = None, n: int = 64, seed: int = 0, centre: float = 0.0) -> None:
        self.path, self.centre, self.rng = path, centre, np.random.default_rng(seed)
        self.rows, self.seen = prior(n, self.rng), 0
        self.weights = np.full(n, 1 / n)
        self.told = {k: typical for k, (typical, _) in FIELDS.items()}  # what he took himself for when he last said something
        self._read = None
        self.refresh()

    def refresh(self) -> None:
        """Take over what another process learned since."""
        try:
            now = self.path.stat().st_mtime_ns if self.path is not None else None
            if now is None or now == self._read:
                return
            got, self._read = json.loads(self.path.read_text()), now
            if got["guess"] == _guess():
                rows, told, moved = np.array(got["rows"]), dict(got["told"]), got["centre"] - self.centre
                rows[:, list(FIELDS).index("ahead")] += moved
                told["ahead"] += moved
                self.rows, self.weights = np.clip(rows, LOW, HIGH), np.array(got["weights"])
                self.seen, self.told = got["seen"], told
        except (OSError, ValueError, KeyError, TypeError):
            pass  # nothing learned yet, or a damaged file: the guess stands

    def worlds(self, n: int, seed: int | None = None, open_minded: float = 0.3) -> list[Variant]:
        """n likely worlds (with a seed the same ones every time). A share comes from the first guess, so he never
        trains for one world only."""
        rng, guess = self.rng if seed is None else np.random.default_rng(seed), int(round(n * open_minded))
        rows = np.concatenate([self.rows[self._draw(n - guess, rng)], prior(guess, rng)])
        return [variant(r, rng) for r in rows]

    def typical(self) -> Variant:
        """The world he takes for his own: the middle of what is likely."""
        return variant(self.weights @ self.rows)

    def suspects(self, n: int) -> tuple[np.ndarray, list[Variant]]:
        """n candidates to compare with a real move: their numbers (for `learn`) and the worlds."""
        idx = np.unique(self._draw(n, self.rng))
        return idx, [variant(self.rows[i]) for i in idx]

    def _draw(self, n: int, rng) -> np.ndarray:
        """Indices in proportion to the weights, spread evenly."""
        at = (rng.random() + np.arange(n)) / max(1, n)
        return np.searchsorted(np.cumsum(self.weights), at).clip(0, len(self.rows) - 1)

    def learn(self, idx: np.ndarray, error: np.ndarray) -> None:
        """error[i]: how far world idx[i] was from what really happened, in units of the usual noise."""
        likely = np.exp(-0.5 * np.minimum(np.nan_to_num(error, nan=6.0), 6.0) ** 2) + 1e-3
        self.weights[idx] *= likely / likely.mean()
        self.weights /= self.weights.sum()
        self.seen += 1
        n = len(self.rows)
        if 1 / (self.weights ** 2).sum() < n / 2:  # few are left: more of the likely ones
            self.rows, self.weights = self.rows[self._draw(n, self.rng)], np.full(n, 1 / n)
        typical, spread = np.array(list(FIELDS.values())).T
        moved = math.sqrt(1 - KEEPS ** 2) * spread * _dice(n, self.rng)
        self.rows = np.clip(typical + KEEPS * (self.rows - typical) + moved, LOW, HIGH)
        self.save()

    def save(self) -> None:
        if self.path is not None:
            keep(self.path, json.dumps({"guess": _guess(), "centre": self.centre, "seen": self.seen, "told": self.told,
                                        "rows": self.rows.round(4).tolist(), "weights": self.weights.round(7).tolist()}))
            self._read = self.path.stat().st_mtime_ns

    def news(self) -> list[dict]:
        """What he has found out about himself and his floor since he last said so: it is as far from what he thought then
        as the first guess allows for, and he is fairly sure."""
        out = []
        for what, now in self.summary().items():
            if what not in SAYS:
                continue
            (unit, more, less), before = SAYS[what], self.told[what]
            off = now["believes"] - before
            if abs(off) > max(FIELDS[what][1], 1.5 * now["give_or_take"]):
                self.told[what] = now["believes"]
                out.append({"what": what, "text": (more if off > 0 else less).format(round(abs(off))), "believes": now["believes"],
                            "give_or_take": now["give_or_take"], "before": round(before, 2), "unit": unit})
        if out:
            self.save()
        return out

    def summary(self) -> dict:
        """What he believes: per property the mean and the spread, beside the first guess."""
        mean = self.weights @ self.rows
        sd = np.sqrt(self.weights @ (self.rows - mean) ** 2)
        return {"moves_seen": self.seen, **{k: {"believes": round(float(m), 2), "give_or_take": round(float(s), 2),
                                                "first_guess": g} for (k, (g, _)), m, s in zip(FIELDS.items(), mean, sd)}}

