"""Basal ganglia: action selection by disinhibition, tuned by dopamine-like reward prediction error.

Every proposal competes. The direct ("Go") pathway carries its value, urgency and learned action value Q; the
indirect ("NoGo") pathway carries predicted risk (the cerebellum's fall probability), recent failure and the
hypothalamus' vetoes (an infinite NoGo). The winner is released only if Go - NoGo clears a threshold, so doing
nothing is always an option. Selection is a softmax whose temperature is set by the precision controller (REBUS:
relaxed precision = higher temperature = more exploration).

After the action, reward r yields the dopamine signal delta = r - Q(context, action), which updates Q and is posted
to the workspace (big deltas are surprising and win awareness).
"""

from __future__ import annotations

import math
import random
from collections import defaultdict

from tonypi.cortex.workspace import Content, Proposal, Workspace


class BasalGanglia:
    name = "basal_ganglia"

    def __init__(self, ws: Workspace | None = None, alpha: float = 0.2, temperature: float = 0.3,
                 threshold: float = 0.05, risk_weight: float = 2.0, q_weight: float = 0.5, seed: int = 0) -> None:
        self.ws = ws
        self.alpha = alpha
        self.temperature = temperature
        self.threshold = threshold
        self.risk_weight = risk_weight
        self.q_weight = q_weight
        self.q: dict[tuple[str, str], float] = defaultdict(float)
        self.failures: dict[str, int] = defaultdict(int)
        self.rng = random.Random(seed)
        self.last: dict = {}

    def select(self, proposals: list[Proposal], context: str, vetoes: set[str],
               risk=lambda p: 0.0) -> Proposal | None:
        scored = []
        for p in proposals:
            if p.family in vetoes or p.action in vetoes:
                continue
            go = p.value * (1 + p.urgency) + self.q_weight * self.q[(context, p.action)]
            nogo = self.risk_weight * risk(p) + 0.1 * min(5, self.failures[p.action])
            net = go - nogo
            if net > self.threshold:
                scored.append((net, p))
        self.last = {"context": context, "candidates": [(round(n, 3), p.label()) for n, p in scored],
                     "vetoed": sorted({p.action for p in proposals if p.family in vetoes or p.action in vetoes})}
        if not scored:
            return None
        if self.temperature <= 1e-6:
            return max(scored, key=lambda s: s[0])[1]
        m = max(n for n, _ in scored)
        weights = [math.exp((n - m) / self.temperature) for n, _ in scored]
        r = self.rng.random() * sum(weights)
        for w, (_, p) in zip(weights, scored):
            r -= w
            if r <= 0:
                return p
        return scored[-1][1]

    def learn(self, context: str, action: str, reward: float, post: bool = True) -> float:
        key = (context, action)
        delta = reward - self.q[key]
        self.q[key] += self.alpha * delta
        if reward < 0:
            self.failures[action] += 1
        elif reward > 0:
            self.failures[action] = 0
        if post and self.ws is not None and abs(delta) > 0.3:
            self.ws.post(Content("outcome", self.name, f"dopamine:{action}",
                                 {"action": action, "reward": round(reward, 2), "delta": round(delta, 2)},
                                 salience=0.4, surprise=min(2.0, abs(delta))))
        return delta
