"""Preset-vs-scenario experiments in simulation: the data-gathering side of the cortex.

Each scenario is a small world plus a request. Every (preset, scenario, seed) run records the brain's summary and
the simulator's ground truth, so hypotheses H1-H5 (docs/CORTEX.md) can be compared on the same seeds. Results go to
JSONL (one line per run) and a markdown table of means.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from tonypi.cortex.body import SimBody, SimObject
from tonypi.cortex.brain import PRESETS, Brain, BrainConfig

CHAIR = [("leg", -0.12, -0.12), ("leg", 0.12, -0.12), ("leg", -0.12, 0.12), ("leg", 0.12, 0.12), ("seat", 0.0, 0.0)]
TABLE = [("leg", -0.3, -0.2), ("leg", 0.3, -0.2), ("leg", -0.3, 0.2), ("leg", 0.3, 0.2), ("top", 0.0, 0.0)]


@dataclass
class Scenario:
    name: str
    request: str
    target: str
    objects: Callable[[], list[SimObject]]
    known: dict[str, list] = field(default_factory=dict)  # object models taught before the run
    body_kw: dict = field(default_factory=dict)
    max_seconds: float = 900.0


SCENARIOS: dict[str, Scenario] = {
    # The ball is behind-right; turn_right is weak (~2 deg/step): the cerebellum must learn to go round the left.
    "fetch_behind": Scenario("fetch_behind", "go to the red ball", "red_ball",
                             lambda: [SimObject("red_ball", -1.0, -0.6)]),
    # Far ahead: visual odometry has to correct the stride prior (0.040 m believed vs 0.045 m true).
    "long_walk": Scenario("long_walk", "go to the red ball", "red_ball",
                          lambda: [SimObject("red_ball", 2.6, 0.3)]),
    # Multi-feature objects sharing features: only object models + voting tell a chair from a table.
    "cluttered": Scenario("cluttered", "go to the chair", "chair",
                          lambda: [SimObject("table", 1.2, 0.8, TABLE), SimObject("chair", 1.4, -0.7, CHAIR),
                                   SimObject("red_ball", 0.6, 0.2)],
                          known={"chair": CHAIR, "table": TABLE}),
    # Same, with a corrupted sensor patch hallucinating features (H1 robustness claim).
    "cluttered_noisy": Scenario("cluttered_noisy", "go to the chair", "chair",
                                lambda: [SimObject("table", 1.2, 0.8, TABLE), SimObject("chair", 1.4, -0.7, CHAIR),
                                         SimObject("red_ball", 0.6, 0.2)],
                                known={"chair": CHAIR, "table": TABLE}, body_kw={"hallucination_rate": 0.5}),
}


def run_one(config: BrainConfig, scenario: Scenario, seed: int, log_dir: Path | None = None) -> dict:
    body = SimBody(scenario.objects(), seed=seed, **scenario.body_kw)
    cfg = config.with_(log_dir=str(log_dir / f"{config.name}-{scenario.name}-{seed}")) if log_dir else config
    brain = Brain(body, cfg, seed=seed)
    for name, model in scenario.known.items():
        brain.columns.learn(name, model)
    brain.request(scenario.request)
    s = brain.run(max_seconds=scenario.max_seconds)
    try:
        s["true_distance_m"] = round(body.distance_to(scenario.target), 3)
    except StopIteration:
        s["true_distance_m"] = None
    s["reached"] = s["true_distance_m"] is not None and s["true_distance_m"] <= 0.45
    s.update(scenario=scenario.name, seed=seed)
    return s


def run(presets: list[str], scenarios: list[str], seeds: list[int], out: Path | None = None,
        log_streams: bool = False) -> list[dict]:
    rows = []
    for p in presets:
        for sc in scenarios:
            for seed in seeds:
                r = run_one(PRESETS[p], SCENARIOS[sc], seed, out / "runs" if (out and log_streams) else None)
                rows.append(r)
    if out:
        out.mkdir(parents=True, exist_ok=True)
        with (out / "results.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        (out / "results.md").write_text(table(rows))
    return rows


def table(rows: list[dict]) -> str:
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.fmean(xs), 2) if xs else None

    lines = ["| scenario | preset | n | reached | sim s | jobs | falls | messages | broadcasts | entropy | "
             "yaw err last | impasses |", "|" + "---|" * 12]
    keys = sorted({(r["scenario"], r["preset"]) for r in rows})
    for sc, p in keys:
        rs = [r for r in rows if r["scenario"] == sc and r["preset"] == p]
        lines.append(f"| {sc} | {p} | {len(rs)} | {sum(r['reached'] for r in rs)}/{len(rs)} | "
                     f"{mean([r['seconds'] for r in rs])} | {mean([r['jobs'] for r in rs])} | "
                     f"{mean([r['falls'] for r in rs])} | {mean([r['messages'] for r in rs])} | "
                     f"{mean([r['broadcasts'] for r in rs])} | {mean([r['workspace_entropy'] for r in rs])} | "
                     f"{mean([r['yaw_err_last'] for r in rs])} | {mean([r['impasses'] for r in rs])} |")
    return "\n".join(lines) + "\n"
