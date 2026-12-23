"""How far the desk camera runs behind. Video through a cloud arrives late, and nothing in it says when it was taken. But
Tony knows when his body moved, so the delay is the shift that lines up the movement in the picture with the movement of
the body. Every move he makes measures it again; no flash, clock or extra motion is needed."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STEP_S = 0.05
USUAL_S = 0.3  # until he has moved: so late a Blink Mini's sound was, compared with his own microphone (2026-12-22)


@dataclass
class Lag:
    seconds: float
    source: str = "assumed"  # assumed -> earlier (another session) -> measured
    fit: float = 0.0  # correlation of picture and body movement, 0..1
    moves: int = 0


def fit_lag(motion: list[tuple[float, float]], moves: list[tuple[float, float]], max_lag_s: float = 20.0,
            min_fit: float = 0.5) -> tuple[float, float] | None:
    """(lag, fit) from the picture's movement over time and the times the body moved, or None if they don't match
    clearly. motion: (arrival time, share of the picture that changed)."""
    if len(motion) < 20 or not moves:
        return None
    t, e = (np.array(x, float) for x in zip(*motion, strict=True))
    order = np.argsort(t)
    t, e = t[order], e[order]
    lags = np.arange(0.0, max_lag_s + STEP_S, STEP_S)
    total, used = np.zeros(len(lags)), 0
    for t0, t1 in moves:
        grid = np.arange(t0 - 2.0, t1 + max_lag_s + 2.0, STEP_S)
        inside = (grid >= t[0]) & (grid <= t[-1])
        if grid[inside].size * STEP_S < (t1 - t0) + 3.0:
            continue
        level = np.interp(grid, t, e)
        quiet = np.median(level[inside])
        top = np.percentile(level[inside], 98)
        if top - quiet < 1e-4:
            continue  # nothing moved in the picture
        level = np.clip((level - quiet) / (top - quiet), 0, 1)
        scores = np.full(len(lags), -1.0)
        for i, lag in enumerate(lags):
            if t0 + lag < t[0] or t1 + lag > t[-1]:
                continue
            near = inside & (grid >= t0 + lag - 2.0) & (grid <= t1 + lag + 2.0)
            body = ((grid >= t0 + lag) & (grid <= t1 + lag)).astype(float)
            a, b = level[near], body[near]
            if a.std() > 1e-6 and b.std() > 1e-6:
                scores[i] = np.corrcoef(a, b)[0, 1]
        total += scores
        used += 1
    if not used:
        return None
    total /= used
    best = int(total.argmax())
    rivals = np.abs(lags - lags[best]) > 1.0
    if total[best] < min_fit or (rivals.any() and total[best] - total[rivals].max() < 0.1):
        return None
    return float(lags[best]), float(total[best])


@dataclass
class LagEstimator:
    """Keeps the lag of the current session from its last few moves."""
    lag: Lag = field(default_factory=lambda: Lag(USUAL_S))
    keep: int = 6
    _moves: list[tuple[float, float]] = field(default_factory=list)

    def new_session(self) -> None:
        self._moves = []
        if self.lag.source == "measured":
            self.lag = Lag(self.lag.seconds, "earlier", self.lag.fit, 0)

    def moved(self, t0: float, t1: float, motion: list[tuple[float, float]]) -> Lag:
        """Tony's body moved from t0 to t1: measure again."""
        self._moves = [*self._moves, (t0, t1)][-self.keep:]
        got = fit_lag(motion, self._moves) or fit_lag(motion, [(t0, t1)])
        if got:
            self.lag = Lag(round(got[0], 2), "measured", round(got[1], 2), len(self._moves))
        return self.lag
