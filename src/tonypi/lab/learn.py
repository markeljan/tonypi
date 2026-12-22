"""Learning moves in simulation: a cross-entropy search over a move's keyframe angles (and optionally timing) that
maximises an objective while the gate still passes. The LLM writes the first draft and the objective; this does the
fine numeric tuning it is bad at. Nothing here touches the body.

Objectives (all measured in the simulator, metres/degrees):
  {"type": "stability"}                                  keep the torso still and the CoM well inside the feet
  {"type": "reach", "body": "l_gripper", "target": [x, y, z]}   end a body part near a point (start-CoM frame,
                                                          +x = Tony's left, -y = forward, z up from the floor)
  {"type": "height", "body": "r_gripper"}                maximise a body part's final height
  {"type": "travel", "direction": "forward"|"backward"|"left"|"right"}   move the body (locomotion)
  {"type": "turn", "deg": 30}                            end turned by this yaw (+ = left)
"""

from __future__ import annotations

import copy
import math
import threading

import numpy as np

from .gate import checks, verdict
from .joints import resolve
from .moves import MoveError, compile_move, validate

DIRS = {"forward": (0, -1), "backward": (0, 1), "left": (1, 0), "right": (-1, 0)}


def score(objective: dict, physics: dict, passed: bool) -> float:
    kind = objective.get("type", "stability")
    margin = physics.get("min_support_margin_mm") or 0.0
    s = -0.2 * physics["max_tilt_deg"] + 0.02 * min(margin, 40)
    bodies = physics.get("end_bodies_m", {})
    if kind == "reach":
        target = np.array(objective["target"], dtype=float)
        s += -100 * float(np.linalg.norm(np.array(bodies[objective["body"]]) - target))
    elif kind == "height":
        s += 100 * bodies[objective["body"]][2]
    elif kind == "travel":
        dx, dy = DIRS[objective.get("direction", "forward")]
        torso = bodies["torso"]
        s += 300 * (torso[0] * dx + torso[1] * dy) - 0.5 * abs(physics["yaw_deg"])
    elif kind == "turn":
        s += -0.5 * abs(physics["yaw_deg"] - float(objective.get("deg", 0)))
    elif kind != "stability":
        raise MoveError(f"unknown objective {kind!r}")
    if not physics["finite"]:
        return -1e6
    return s if passed else s - 50 - 2 * physics["max_tilt_deg"]


class Refiner:
    def __init__(self, lab, move: dict, objective: dict, iterations: int = 12, population: int = 12,
                 sigma_deg: float = 8.0, start="stand", tune_timing: bool = False, on_progress=None, seed: int = 0):
        self.lab, self.objective = lab, objective
        self.move = validate(move)
        self.iterations, self.population, self.sigma0 = int(iterations), int(population), float(sigma_deg)
        self.start, self.up, _ = lab.start_pose(start, self.move)
        self.tune_timing = tune_timing
        self.on_progress = on_progress or (lambda p: None)
        self.rng = np.random.default_rng(seed)
        self.cancelled = threading.Event()
        # Parameters: every (keyframe, joint) angle the draft names, plus keyframe durations if asked.
        self.slots = [(i, j) for i, k in enumerate(self.move["keyframes"]) for j in k["pose"]]
        self.history: list[dict] = []

    def _apply(self, x: np.ndarray) -> dict:
        m = copy.deepcopy(self.move)
        for (i, j), v in zip(self.slots, x[:len(self.slots)]):
            lo, hi = self.lab.cal.limits_deg(resolve(j).sid)
            m["keyframes"][i]["pose"][j] = round(float(np.clip(v, lo, hi)), 1)
        if self.tune_timing:
            for i, v in enumerate(x[len(self.slots):]):
                m["keyframes"][i]["ms"] = int(np.clip(v, 150, 5000))
        return m

    def _judge(self, moves: list[dict]) -> list[tuple[float, dict]]:
        """Score and reasons of each move. All of them are played at once."""
        world, compiled = self.lab.world, [compile_move(m, self.lab.cal, self.start) for m in moves]
        out = [(-1e5, {"errors": c["errors"]}) for c in compiled]
        possible = [i for i, c in enumerate(compiled) if not c["errors"]]
        if possible:
            trace = world.run([compiled[i] for i in possible], ups=[self.up] * len(possible), settle_s=1.0)
            for i, physics, bodies in zip(possible, world.judged(trace), world.bodies(trace)):
                v, physics["end_bodies_m"] = verdict(checks(compiled[i], physics)), bodies
                out[i] = (score(self.objective, physics, v["passed"]),
                          {"passed": v["passed"], "verdict": v["summary"]}
                          | {k: physics[k] for k in ("max_tilt_deg", "end_bodies_m", "yaw_deg")})
        return out

    def run(self) -> dict:
        mean = np.array([self.move["keyframes"][i]["pose"][j] for i, j in self.slots]
                        + ([k["ms"] for k in self.move["keyframes"]] if self.tune_timing else []), dtype=float)
        sigma = np.array([self.sigma0] * len(self.slots) + [self.sigma0 * 15] * (len(mean) - len(self.slots)))
        best_x, (best_s, best_info) = mean.copy(), self._judge([self._apply(mean)])[0]
        first = best_s
        elites_n = max(2, self.population // 4)
        for it in range(self.iterations):
            if self.cancelled.is_set():
                break
            xs = mean + sigma * self.rng.standard_normal((self.population, len(mean)))
            results = list(zip(self._judge([self._apply(x) for x in xs]), xs))
            results.sort(key=lambda r: r[0][0], reverse=True)
            if results[0][0][0] > best_s:
                (best_s, best_info), best_x = results[0][0], results[0][1].copy()
            elite = np.array([x for _, x in results[:elites_n]])
            mean = 0.7 * elite.mean(axis=0) + 0.3 * best_x
            sigma = np.maximum(0.6 * sigma + 0.4 * elite.std(axis=0), 0.5)
            row = {"iteration": it + 1, "best_score": round(best_s, 3), "best": best_info,
                   "population_best": round(results[0][0][0], 3)}
            self.history.append(row)
            self.on_progress(row)
        best = self._apply(best_x)
        return {"move": best, "score_before": round(first, 3), "score_after": round(best_s, 3), "result": best_info,
                "iterations": len(self.history), "evaluations": 1 + len(self.history) * self.population,
                "objective": self.objective}
