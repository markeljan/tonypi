"""Thousand-Brains cortical columns (Hawkins 2019; Clay, Leadholm & Hawkins, "The Thousand Brains Project", 2024).

Each column receives a small patch of the sensory field (a sector of the camera view) and keeps its *own* models of
whole objects as features at locations in the object's reference frame. Recognition is "sensing features at
locations while moving": every sensed feature at an allocentric location votes for (object, object-origin)
hypotheses that would put that feature there. Columns then *vote laterally*: hypotheses supported by other columns
are boosted, so the ensemble converges faster than any one column (the core TBT claim we can measure here).

Locations come from the hippocampal path integrator (grid-cell analogue), so errors in self-motion estimation
blur recognition exactly as they would in a brain: another quantity the experiments record.

Unexplained features that recur at the same place become a *new object* (unsupervised learning); that novelty is
what satisfies the curiosity drive.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

CELL_M = 0.15  # hypothesis grid for object origins


@dataclass
class Point:
    feature: str
    x: float
    y: float
    confidence: float = 1.0
    bearing_deg: float = 0.0  # gaze-relative, picks the column


@dataclass
class Recognition:
    name: str
    x: float
    y: float
    evidence: float
    agreement: float  # fraction of columns whose best hypothesis is this object
    novel: bool = False


def _cell(x: float, y: float) -> tuple[int, int]:
    return (round(x / CELL_M), round(y / CELL_M))


class CorticalColumn:
    def __init__(self, idx: int, lo_deg: float, hi_deg: float, decay: float = 0.85) -> None:
        self.idx = idx
        self.lo, self.hi = lo_deg, hi_deg
        self.decay = decay
        self.models: dict[str, list[tuple[str, float, float]]] = {}
        self.evidence: dict[tuple[str, tuple[int, int]], float] = defaultdict(float)
        self.support: dict[tuple[str, tuple[int, int]], set[str]] = defaultdict(set)  # features seen per hypothesis

    def covers(self, bearing: float) -> bool:
        return self.lo <= bearing < self.hi

    def learn(self, name: str, points: list[tuple[str, float, float]]) -> None:
        self.models[name] = list(points)

    def sense(self, points: list[Point]) -> int:
        """Accumulate evidence; returns how many points this column explained with some model."""
        for k in list(self.evidence):
            self.evidence[k] *= self.decay
            if self.evidence[k] < 0.02:
                del self.evidence[k]
                self.support.pop(k, None)
        explained = 0
        for p in points:
            hit = False
            for name, model in self.models.items():
                for feat, dx, dy in model:
                    if feat == p.feature:
                        k = (name, _cell(p.x - dx, p.y - dy))
                        self.evidence[k] += p.confidence
                        self.support[k].add(feat)
                        hit = True
            explained += hit
        return explained

    def best(self) -> tuple[str, tuple[int, int], float] | None:
        if not self.evidence:
            return None
        (name, cell), ev = max(self.evidence.items(), key=lambda kv: kv[1])
        return name, cell, ev


class ColumnEnsemble:
    def __init__(self, n_columns: int = 3, fov_deg: float = 60.0, lateral: float = 0.5,
                 min_evidence: float = 0.8, novelty_repeats: int = 2) -> None:
        width = fov_deg / n_columns
        self.columns = [CorticalColumn(i, -fov_deg / 2 + i * width, -fov_deg / 2 + (i + 1) * width)
                        for i in range(n_columns)]
        self.columns[-1].hi += 1e-6
        self.lateral = lateral
        self.min_evidence = min_evidence
        self.novelty_repeats = novelty_repeats
        self._novel: list[list] = []  # [feature, x, y, count] candidates
        self._novel_count = 0
        self.known: set[str] = set()

    def learn(self, name: str, points: list[tuple[str, float, float]]) -> None:
        """Teach every column a whole object (columns each learn complete models, TBT)."""
        for c in self.columns:
            c.learn(name, points)
        self.known.add(name)

    def sense(self, points: list[Point]) -> list[Recognition]:
        """One sensation: route points to their columns, vote, return what the ensemble recognises."""
        unexplained: list[Point] = []
        for p in points:
            col = next((c for c in self.columns if c.covers(p.bearing_deg)), None)
            if col is None:
                continue
            if col.sense([p]) == 0:
                unexplained.append(p)
        for c in self.columns:
            if not any(c.covers(p.bearing_deg) for p in points):
                c.sense([])  # decay only

        self._vote()
        out = self.consensus()
        out += self._learn_novel(unexplained)
        return out

    def _vote(self) -> None:
        """Lateral connections: each column adds a share of the other columns' evidence for the same hypothesis."""
        if self.lateral <= 0 or len(self.columns) < 2:
            return
        totals: dict = defaultdict(float)
        for c in self.columns:
            for k, v in c.evidence.items():
                totals[k] += v
        for c in self.columns:
            for k, total in totals.items():
                others = total - c.evidence.get(k, 0.0)
                if others > 0 and k[0] in c.models:
                    c.evidence[k] += self.lateral * others / (len(self.columns) - 1)

    def consensus(self) -> list[Recognition]:
        per_obj: dict[str, dict[tuple[int, int], float]] = defaultdict(lambda: defaultdict(float))
        support: dict = defaultdict(set)
        votes: dict[str, int] = defaultdict(int)
        for c in self.columns:
            for (name, cell), ev in c.evidence.items():
                per_obj[name][cell] += ev
                support[(name, cell)] |= c.support.get((name, cell), set())
            b = c.best()
            if b:
                votes[b[0]] += 1
        out = []
        for name, cells in per_obj.items():
            # An object is there only if more than half of its distinct features were sensed at consistent places
            # (four legs alone don't make a table when the table's top is missing).
            distinct = {f for f, _, _ in self.columns[0].models.get(name, [])} or {name}
            cells = {cell: ev for cell, ev in cells.items()
                     if len(distinct) == 1 or len(support[(name, cell)] & distinct) / len(distinct) > 0.5}
            if not cells:
                continue
            cell, ev = max(cells.items(), key=lambda kv: kv[1])
            if ev >= self.min_evidence:
                out.append(Recognition(name, cell[0] * CELL_M, cell[1] * CELL_M, round(ev, 3),
                                       votes[name] / len(self.columns)))
        return sorted(out, key=lambda r: -r.evidence)

    def _learn_novel(self, points: list[Point], radius_m: float = 0.3) -> list[Recognition]:
        """Unexplained features that recur near the same place become a new object model."""
        learned = []
        for p in points:
            match = next((n for n in self._novel if n[0] == p.feature and math.hypot(n[1] - p.x, n[2] - p.y) <= radius_m),
                         None)
            if match is None:
                self._novel.append([p.feature, p.x, p.y, 1])
                continue
            match[3] += 1
            match[1], match[2] = (match[1] + p.x) / 2, (match[2] + p.y) / 2
            if match[3] < self.novelty_repeats:
                continue
            self._novel.remove(match)
            self._novel_count += 1
            name = f"{p.feature}#{self._novel_count}" if p.feature in self.known else p.feature
            self.learn(name, [(p.feature, 0.0, 0.0)])
            cell = _cell(match[1], match[2])
            for c in self.columns:
                c.evidence[(name, cell)] += max(self.min_evidence, p.confidence)
            learned.append(Recognition(name, match[1], match[2], p.confidence, 1.0, novel=True))
        self._novel = self._novel[-200:]
        return learned

    def hypotheses(self) -> int:
        return sum(len(c.evidence) for c in self.columns)


def to_points(observations, x: float, y: float, heading_deg: float, head_pan: float = 0.0) -> list[Point]:
    """Egocentric observations -> allocentric points using the current self-location estimate."""
    pts = []
    for o in observations:
        ang = math.radians(heading_deg + o.bearing_deg)
        pts.append(Point(o.feature, x + o.distance_m * math.cos(ang), y + o.distance_m * math.sin(ang),
                         o.confidence, bearing_deg=o.bearing_deg - head_pan))
    return pts
