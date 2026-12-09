"""Cerebellum: forward models of every library skill, learned from prediction error.

The real cerebellum predicts the sensory consequences of a motor command (efference copy) and learns from the
mismatch (climbing-fibre error signal), which is how motor skills become accurate without conscious effort. Tony
cannot (and must not, in everyday mode) invent joint angles, so this cerebellum works one level up: per library
skill it predicts yaw per step, peak tilt, fall probability, duration and displacement, learns them online with a
delta rule, and uses the learned models to *choose* skills and step counts (e.g. "turn 90 deg right" when
turn_right only yields ~2 deg/step: it is cheaper to turn left 270 deg, or to mix). Prediction errors are posted to
the workspace as surprise; large ones win awareness.

Priors can be seeded from tonyd's ``jobs.jsonl`` so the real robot starts with what it already measured.
Displacement is never measured by tonyd; it is learned only from visual landmarks (``learn_displacement``).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from tonypi.cortex.workspace import Content, Workspace

GAITS = ("walk_forward", "walk_backward", "turn_left", "turn_right", "step_left", "step_right")


@dataclass
class SkillModel:
    yaw_per_step: float = 0.0
    yaw_var: float = 16.0
    tilt: float = 5.0
    forward_m: float = 0.0
    lateral_m: float = 0.0
    seconds_per_step: float = 2.0
    falls: float = 0.5  # Beta(alpha=falls, beta=ok) posterior
    ok: float = 20.0
    n: int = 0

    @property
    def fall_p(self) -> float:
        return self.falls / (self.falls + self.ok)


# Priors: what an un-tuned robot "believes". Deliberately symmetric for turns: the asymmetry must be learned.
PRIORS: dict[str, SkillModel] = {
    "walk_forward": SkillModel(forward_m=0.04, seconds_per_step=1.6),
    "walk_backward": SkillModel(forward_m=-0.03, seconds_per_step=1.8),
    "turn_left": SkillModel(yaw_per_step=6.0, seconds_per_step=1.5),
    "turn_right": SkillModel(yaw_per_step=-6.0, seconds_per_step=1.5),
    "step_left": SkillModel(lateral_m=0.03, seconds_per_step=1.4),
    "step_right": SkillModel(lateral_m=-0.03, seconds_per_step=1.4),
}


@dataclass
class Prediction:
    skill: str
    count: int
    yaw_deg: float
    tilt_deg: float
    fall_p: float
    seconds: float
    forward_m: float
    lateral_m: float


class Cerebellum:
    name = "cerebellum"

    def __init__(self, ws: Workspace | None = None, lr: float = 0.3, learning: bool = True) -> None:
        self.ws = ws
        self.lr = lr
        self.learning = learning
        self.models: dict[str, SkillModel] = {k: SkillModel(**asdict(v)) for k, v in PRIORS.items()}
        self.errors: list[float] = []  # |yaw error| per gait job, the learning curve

    def model(self, skill: str) -> SkillModel:
        if skill not in self.models:
            self.models[skill] = SkillModel(seconds_per_step=2.5)
        return self.models[skill]

    def predict(self, skill: str, count: int = 1) -> Prediction:
        m = self.model(skill)
        return Prediction(skill, count, m.yaw_per_step * count, m.tilt, 1 - (1 - m.fall_p) ** count,
                          m.seconds_per_step * count, m.forward_m * count, m.lateral_m * count)

    def update(self, job: dict) -> float:
        """Learn from a finished job; returns normalised surprise (0 = as predicted)."""
        skill, count = job.get("skill", ""), max(1, int(job.get("count") or 1))
        m = self.model(skill)
        pred = self.predict(skill, count)
        fell = "fell" in (job.get("said") or []) or (job.get("lying_after") and skill not in ("lie_down",))
        surprise = 0.0
        if job.get("yaw_deg") is not None and not fell and job.get("state") == "done":
            err = float(job["yaw_deg"]) - pred.yaw_deg
            per_step = err / count
            surprise = min(3.0, abs(per_step) / math.sqrt(m.yaw_var + 1e-6))
            if skill in GAITS:
                self.errors.append(abs(per_step))
            if self.learning:
                m.yaw_per_step += self.lr * per_step
                m.yaw_var = 0.8 * m.yaw_var + 0.2 * per_step * per_step + 0.1
        if job.get("max_tilt_deg") is not None and self.learning and not fell:
            m.tilt += self.lr * (float(job["max_tilt_deg"]) - m.tilt)
        if job.get("duration_s") and self.learning:
            m.seconds_per_step += self.lr * (float(job["duration_s"]) / count - m.seconds_per_step)
        if self.learning and job.get("state") in ("done", "failed"):
            if fell:
                m.falls += 1
            else:
                m.ok += count
        if fell:
            surprise = max(surprise, 1.0 - pred.fall_p)
        m.n += 1
        if self.ws is not None and surprise > 0.3:
            self.ws.post(Content("prediction_error", self.name, f"skill:{skill}",
                                 {"skill": skill, "count": count, "predicted_yaw": round(pred.yaw_deg, 1),
                                  "actual_yaw": job.get("yaw_deg"), "fell": bool(fell)},
                                 salience=0.5, surprise=surprise))
        return surprise

    def learn_displacement(self, skill: str, count: int, measured_m: float) -> None:
        """Visual odometry: a landmark got ``measured_m`` closer over ``count`` steps of ``skill``."""
        if not self.learning or count <= 0:
            return
        m = self.model(skill)
        per = max(-0.08, min(0.08, measured_m / count))  # one noisy look must not teach a giant stride
        if skill in ("walk_forward", "walk_backward"):
            m.forward_m += 0.5 * self.lr * (per - m.forward_m)

    # ---- motor planning with the forward models -------------------------------------------------------------
    def plan_turn(self, target_deg: float, available: set[str] | None = None,
                  max_count: int = 5) -> tuple[str, int, float] | None:
        """Next job toward a heading change: (skill, count, predicted residual), or None when already close.

        Chooses the direction by the *whole* predicted turn (steps x seconds + fall risk), so a weak turn_right can
        lose to the long way round with turn_left: a decision that only exists once the asymmetry is learned."""
        target = _wrap(target_deg)
        best = None
        for skill in ("turn_left", "turn_right"):
            if available is not None and skill not in available:
                continue
            m = self.model(skill)
            if abs(m.yaw_per_step) < 0.3:
                continue
            angle = target % 360.0 if m.yaw_per_step > 0 else (-target) % 360.0  # the way this skill turns
            steps_total = angle / abs(m.yaw_per_step)
            if steps_total < 0.5:
                continue
            cost = steps_total * m.seconds_per_step + 60 * (1 - (1 - m.fall_p) ** max(1.0, steps_total))
            if best is None or cost < best[2]:
                count = max(1, min(max_count, round(steps_total)))
                best = (skill, count, cost, _wrap(target - m.yaw_per_step * count))
        if best is None:
            return None
        return best[0], best[1], best[3]

    def steps_for(self, distance_m: float, max_count: int = 5) -> int:
        fwd = self.model("walk_forward").forward_m
        if fwd <= 0.005:
            return 1
        return max(1, min(max_count, math.ceil(distance_m / fwd)))

    # ---- persistence and priors -------------------------------------------------------------------------------
    def to_json(self) -> dict:
        return {k: asdict(v) for k, v in self.models.items()}

    def load(self, path: Path) -> None:
        if path.exists():
            for k, v in json.loads(path.read_text()).items():
                self.models[k] = SkillModel(**v)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1))

    def seed_from_jobs(self, path: Path, limit: int = 2000) -> int:
        """Replay tonyd's measured job log into the forward models (no workspace posts)."""
        if not path.exists():
            return 0
        ws, self.ws = self.ws, None
        n = 0
        try:
            for line in path.read_text().splitlines()[-limit:]:
                try:
                    job = json.loads(line)
                except ValueError:
                    continue
                if job.get("skill"):
                    self.update(job)
                    n += 1
        finally:
            self.ws = ws
        self.errors.clear()
        return n


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0
