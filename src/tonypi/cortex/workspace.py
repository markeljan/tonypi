"""Messages between regions and the Global Workspace (Baars; Dehaene's global neuronal workspace).

Regions *post* content to the workspace. Each cycle the workspace runs a competition: the most salient item that
clears the ignition threshold is *broadcast* to every subscribed region and written to the stream of consciousness
(a JSONL log that is the main research output: what the robot was "aware of", when, and why). Content that loses
stays preconscious for ``decay_s`` and can still win later if its salience is raised.

Salience = base salience x (1 + surprise) x drive gain. Repetition habituates: the same ``key`` broadcast recently
loses salience (``habituation``), so a constant percept does not occupy awareness forever.
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class Content:
    """One item competing for awareness."""

    kind: str  # percept | drive | prediction_error | goal | proposal | outcome | thought | object
    source: str  # region name
    key: str  # what it is about, for habituation ("battery", "object:red_ball", "skill:turn_left")
    data: dict[str, Any] = field(default_factory=dict)
    salience: float = 0.5  # 0..1 base
    surprise: float = 0.0  # 0.. (prediction error magnitude, normalised)
    t: float = 0.0

    def score(self, gain: float = 1.0) -> float:
        return self.salience * (1.0 + self.surprise) * gain


@dataclass
class Proposal:
    """An action a region would like the motor system to take. Basal ganglia decides."""

    action: str  # motor vocabulary: move:<dir>, posture:<name>, gesture:<name>, look, get_up, scan, say, wait
    args: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    value: float = 0.5  # expected benefit 0..1 (from the proposer)
    urgency: float = 0.0  # 0..1, from drives
    reason: str = ""
    goal_id: str | None = None

    @property
    def family(self) -> str:
        return self.action.split(":", 1)[0]

    def label(self) -> str:
        if not self.args:
            return self.action
        return self.action + "(" + ",".join(f"{k}={v}" for k, v in sorted(self.args.items())) + ")"


class Workspace:
    def __init__(self, ignition: float = 0.35, habituation_s: float = 8.0, decay_s: float = 3.0,
                 log_path: Path | None = None, clock: Callable[[], float] = time.monotonic, slots: int = 1) -> None:
        self.ignition = ignition
        self.slots = slots  # capacity: how many items can ignite per cycle (H4: 3-7)
        self.habituation_s = habituation_s
        self.decay_s = decay_s
        self.clock = clock
        self.log_path = log_path
        self.pending: list[Content] = []
        self.subscribers: list[Callable[[Content], None]] = []
        self.last_broadcast: dict[str, float] = {}
        self.stream: deque[dict] = deque(maxlen=500)
        self.gains: dict[str, float] = {}  # per-kind attention gain, set by the hypothalamus / prefrontal
        self.cycles = 0
        self.ignitions = 0
        self.posts = 0  # every message any region sent (H5 counts these)

    def subscribe(self, fn: Callable[[Content], None]) -> None:
        self.subscribers.append(fn)

    def post(self, content: Content) -> None:
        content.t = content.t or self.clock()
        self.posts += 1
        self.pending.append(content)

    def _habituation(self, key: str, now: float) -> float:
        last = self.last_broadcast.get(key)
        if last is None or self.habituation_s <= 0:
            return 1.0
        age = now - last
        return min(1.0, max(0.1, age / self.habituation_s))

    def cycle(self) -> list[Content]:
        """One competition. Returns the contents that ignited (at most ``slots``), most salient first."""
        now = self.clock()
        self.cycles += 1
        self.pending = [c for c in self.pending if now - c.t <= self.decay_s]
        if not self.pending:
            return []
        scored = sorted(((c.score(self.gains.get(c.kind, 1.0)) * self._habituation(c.key, now), i, c)
                         for i, c in enumerate(self.pending)), key=lambda x: (-x[0], x[1]))
        won: list[Content] = []
        seen: set[str] = set()
        for score, _, c in scored:
            if len(won) >= self.slots or score < self.ignition:
                break
            if c.key in seen:
                continue
            seen.add(c.key)
            won.append(c)
            self.pending.remove(c)
            self.last_broadcast[c.key] = now
            self.ignitions += 1
            record = {**asdict(c), "t": round(now, 3), "score": round(score, 3), "competitors": len(scored)}
            self.stream.append(record)
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, default=str) + "\n")
        for c in won:
            for fn in self.subscribers:
                fn(c)
        return won

    def entropy(self) -> float:
        """Shannon entropy (bits) of what was broadcast: a crude 'repertoire diversity' (entropic brain)."""
        import math
        counts: dict[str, int] = {}
        for r in self.stream:
            counts[r["key"]] = counts.get(r["key"], 0) + 1
        n = sum(counts.values())
        return -sum(c / n * math.log2(c / n) for c in counts.values()) if n else 0.0

    def recent(self, n: int = 10) -> list[dict]:
        return list(self.stream)[-n:]
