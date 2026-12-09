"""The brain: wires the regions into one sense -> feel -> attend -> decide -> act -> learn cycle.

One ``step()`` is one cognitive cycle (~200 ms of wall time on the robot; free-running in simulation):

  1. brainstem      reads body state                               -> interoception, change percepts
  2. columns        sense features at locations, vote               -> recognised objects -> hippocampal map
  3. hypothalamus   drives, affect, vetoes, attention gains
  4. workspace      competition; winners broadcast to every region  -> stream of consciousness log
  5. prefrontal     goal policies -> proposals; brainstem reflexes add their own
  6. basal ganglia  Go/NoGo selection under vetoes and predicted risk
  7. motor          the one body call (everyday library action) or a wait
  8. cerebellum     prediction error from the job; hippocampus path-integrates; dopamine RPE updates Q
  9. precision      REBUS-style controller: impasses relax precision for a few cycles, then consolidate

``BrainConfig`` presets are *hypotheses* to compare (``tonypi-cortex experiment``), not tuned answers.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable

from tonypi.cortex.basal_ganglia import BasalGanglia
from tonypi.cortex.body import GESTURES, MOVE_SKILLS, POSTURE_SKILLS, BodyPort, MotionRefused
from tonypi.cortex.brainstem import Brainstem, Hypothalamus
from tonypi.cortex.cerebellum import Cerebellum
from tonypi.cortex.columns import ColumnEnsemble, to_points
from tonypi.cortex.hippocampus import Episode, Hippocampus
from tonypi.cortex.prefrontal import Deliberator, Goal, Prefrontal
from tonypi.cortex.workspace import Content, Proposal, Workspace


@dataclass
class BrainConfig:
    name: str = "balanced"
    tick_s: float = 0.2  # idle cycle length (H4: ~200 ms)
    # workspace (H4)
    slots: int = 3
    ignition: float = 0.35
    habituation_s: float = 8.0
    # columns (H1)
    use_columns: bool = True
    n_columns: int = 3
    lateral: float = 0.5
    # prediction-error-only messaging (H5)
    pe_only: bool = True
    pe_threshold_m: float = 0.15
    # cerebellum
    cerebellum_learning: bool = True
    cerebellum_lr: float = 0.3
    use_imu_heading: bool = True
    visual_odometry: bool = True
    # basal ganglia
    temperature: float = 0.3
    risk_weight: float = 2.0
    # precision dial (H2): "fixed" | "relax_then_consolidate" | "relaxed"
    precision: str = "relax_then_consolidate"
    pi_consolidated: float = 0.9
    pi_relaxed: float = 0.2
    temp_relaxed: float = 1.1
    relaxed_cycles: int = 5
    # prefrontal
    impasse_cycles: int = 12
    explore_when_idle: bool = False
    # hippocampus
    replay_every_goals: int = 0  # 0 = never; else consolidate after every N finished goals ("sleep")
    # policy
    auto_get_up: bool = True  # library get_up after a fall (never through a stop latch)
    log_dir: str | None = None

    def with_(self, **kw) -> "BrainConfig":
        return replace(self, **kw)


PRESETS: dict[str, BrainConfig] = {
    # Baseline habit machine: no columns, no learning, single-slot awareness, greedy selection.
    "reflexive": BrainConfig(name="reflexive", slots=1, use_columns=False, pe_only=False, cerebellum_learning=False,
                             visual_odometry=False, temperature=0.0, precision="fixed"),
    "balanced": BrainConfig(name="balanced"),
    # H1: many columns with lateral voting...
    "thousand_brains": BrainConfig(name="thousand_brains", n_columns=8, lateral=0.5, slots=5),
    # ...and the same without voting (ablation).
    "no_voting": BrainConfig(name="no_voting", n_columns=8, lateral=0.0, slots=5),
    # H2: permanently relaxed precision (the REBUS model of the psychedelic state).
    "rebus": BrainConfig(name="rebus", precision="relaxed", slots=7, ignition=0.2),
    # H5 ablation: every recognition is broadcast, not only prediction errors.
    "chatty": BrainConfig(name="chatty", pe_only=False),
    # Offline consolidation: replay after every goal.
    "sleepy": BrainConfig(name="sleepy", replay_every_goals=1),
}


class Precision:
    """H2: a dial over 'how much to trust priors'. Relaxed = hotter selection, lower ignition, faster learning,
    weaker lateral (top-down) consensus; consolidated = the reverse."""

    def __init__(self, brain: "Brain") -> None:
        self.brain = brain
        c = brain.config
        self.mode = c.precision
        self.base = {"ignition": c.ignition, "lr": c.cerebellum_lr, "lateral": c.lateral, "temp": c.temperature,
                     "risk": c.risk_weight}
        self.relaxed_left = 0
        self.relaxations = 0
        self.pi = c.pi_relaxed if self.mode == "relaxed" else c.pi_consolidated
        self.apply()

    def relax(self) -> None:
        if self.mode == "relax_then_consolidate":
            self.relaxed_left = self.brain.config.relaxed_cycles
            self.relaxations += 1
            self.pi = self.brain.config.pi_relaxed
            self.apply()

    def tick(self) -> None:
        if self.relaxed_left > 0:
            self.relaxed_left -= 1
            if self.relaxed_left == 0:
                self.pi = self.brain.config.pi_consolidated
                self.apply()

    def apply(self) -> None:
        b, c, pi = self.brain, self.brain.config, self.pi
        if self.mode == "fixed":
            return
        relaxed = pi < 0.5
        b.ws.ignition = self.base["ignition"] * (0.5 + 0.5 * pi)
        b.cerebellum.lr = min(0.9, self.base["lr"] * (2.0 - pi))
        b.columns.lateral = self.base["lateral"] * pi
        b.basal_ganglia.temperature = c.temp_relaxed if relaxed else self.base["temp"]
        b.basal_ganglia.risk_weight = self.base["risk"] * pi  # relaxed priors include the fear of falling


class Brain:
    def __init__(self, body: BodyPort, config: BrainConfig | None = None, deliberator: Deliberator | None = None,
                 speak: Callable[[str], None] | None = None, seed: int = 0) -> None:
        self.body = body
        self.config = c = config or BrainConfig()
        self.speak = speak
        log = Path(c.log_dir) if c.log_dir else None
        self.ws = Workspace(ignition=c.ignition, habituation_s=c.habituation_s, slots=c.slots, clock=body.clock,
                            log_path=log / "stream.jsonl" if log else None)
        self.brainstem = Brainstem(self.ws)
        self.hypothalamus = Hypothalamus(self.ws, auto_get_up=c.auto_get_up)
        self.columns = ColumnEnsemble(n_columns=max(1, c.n_columns), lateral=c.lateral)
        self.cerebellum = Cerebellum(self.ws, lr=c.cerebellum_lr, learning=c.cerebellum_learning)
        self.basal_ganglia = BasalGanglia(self.ws, temperature=c.temperature, risk_weight=c.risk_weight, seed=seed)
        self.hippocampus = Hippocampus(log_path=log / "episodes.jsonl" if log else None)
        self.prefrontal = Prefrontal(self.ws, deliberator, impasse_cycles=c.impasse_cycles,
                                     explore_when_idle=c.explore_when_idle)
        self.visible: dict[str, tuple[float, float, float]] = {}  # name -> (bearing, distance, t) seen just now
        self.precision = Precision(self)
        self.available: set[str] = set(body.available())
        self.ws.subscribe(self._on_broadcast)
        self.cycles = 0
        self.jobs = 0
        self.falls = 0
        self.impasses = 0
        self.said: list[str] = []
        self.awareness: list[Content] = []
        self._last_t: float | None = None
        self._last_reward: float | None = None
        self._last_obs: dict[str, tuple[float, float]] = {}  # feature -> (bearing, distance) at last look
        self._goals_done = 0
        self._imu_ready = False

    # ---- requests ----------------------------------------------------------------------------------------------
    def clock(self) -> float:
        return self.body.clock()

    def request(self, text: str) -> list[Goal]:
        return self.prefrontal.request(text, self.situation)

    def situation(self) -> dict[str, Any]:
        hc = self.hippocampus
        return {"pose": {"x": round(hc.x, 2), "y": round(hc.y, 2), "heading": round(hc.heading, 1)},
                "map": {k: {"x": round(p.x, 2), "y": round(p.y, 2), "conf": round(p.confidence, 2)}
                        for k, p in hc.places.items()},
                "drives": self.hypothalamus.drives.as_dict(),
                "goals": [{"id": g.id, "goal": g.label(), "state": g.state} for g in self.prefrontal.goals[-6:]],
                "aware_of": [{"kind": r["kind"], "key": r["key"], "data": r["data"]} for r in self.ws.recent(8)],
                "skills": sorted(self.available)}

    # ---- regions' reactions to broadcasts -----------------------------------------------------------------------
    def _on_broadcast(self, c: Content) -> None:
        self.awareness.append(c)
        if c.kind == "goal" and c.data.get("event") in ("done", "failed"):
            self._goals_done += 1
            n = self.config.replay_every_goals
            if n and self._goals_done % n == 0:
                self.hippocampus.replay(self.cerebellum, self.basal_ganglia)

    def on_impasse(self, g: Goal) -> None:
        self.impasses += 1
        self.precision.relax()
        self.ws.post(Content("thought", "prefrontal", f"impasse:{g.id}", {"goal": g.label(), "event": "impasse"},
                             salience=0.7, surprise=0.5))

    # ---- perception ----------------------------------------------------------------------------------------------
    def perceive(self) -> float:
        """Look once. Returns novelty in 0..1 (new objects, or known ones somewhere unexpected)."""
        try:
            obs = self.body.observe()
        except Exception:  # a missing camera is a percept, not a crash
            return 0.0
        hc, c, now = self.hippocampus, self.config, self.clock()
        pan = self.brainstem.intero.head_pan
        self._last_obs = {}
        for o in obs:
            prev = self._last_obs.get(o.feature)
            if prev is None or o.distance_m < prev[1]:
                self._last_obs[o.feature] = (o.bearing_deg, o.distance_m)
        points = to_points(obs, hc.x, hc.y, hc.heading, pan)
        novelty = 0.0
        if c.use_columns:
            recs = [(r.name, r.x, r.y, max(0.1, r.agreement) * min(1.0, r.evidence), r.novel)
                    for r in self.columns.sense(points)]
        else:
            recs = [(p.feature, p.x, p.y, p.confidence, p.feature not in hc.places) for p in points]
        for name, x, y, conf, novel in recs:
            # What I see right now: the raw sensed points that belong to this object, not the voted (smoothed) map.
            feats = {f for f, _, _ in self.columns.columns[0].models.get(name, [])} or {name}
            near = [p for p in points if p.feature in feats and math.hypot(p.x - x, p.y - y) <= 0.6]
            if near:
                mx, my = sum(p.x for p in near) / len(near) - hc.x, sum(p.y for p in near) / len(near) - hc.y
                self.visible[name] = (_wrap(math.degrees(math.atan2(my, mx)) - hc.heading), math.hypot(mx, my), now)
            moved = hc.remember_place(name, x, y, now, conf)
            surprise = 1.0 if math.isinf(moved) else min(2.0, moved / max(1e-3, c.pe_threshold_m) - 1)
            if math.isinf(moved):
                novelty += 0.5
            if c.pe_only and not math.isinf(moved) and moved < c.pe_threshold_m:
                continue  # as predicted: nothing to say (H5)
            self.ws.post(Content("object", "columns", f"object:{name}",
                                 {"name": name, "x": round(x, 2), "y": round(y, 2), "novel": bool(novel)},
                                 salience=0.5, surprise=max(0.0, surprise)))
        return min(1.0, novelty)

    def egocentric(self, name: str, fresh_s: float = 3.0) -> tuple[float, float] | None:
        """(bearing, distance) to an object: what I see right now if I see it (visual servoing), else the map."""
        v = self.visible.get(name)
        if v is not None and self.clock() - v[2] <= fresh_s:
            return v[0], v[1]
        return self.hippocampus.egocentric(name)

    # ---- one cognitive cycle -------------------------------------------------------------------------------------
    def step(self) -> Proposal | None:
        now = self.clock()
        dt = 0.0 if self._last_t is None else now - self._last_t
        self._last_t = now
        self.cycles += 1
        st = self.body.state()
        intero = self.brainstem.sense(st)
        if not self._imu_ready and self.config.use_imu_heading:
            self.hippocampus.calibrate_imu(intero.heading_deg)
            self._imu_ready = True
        novelty = self.perceive()
        drives = self.hypothalamus.update(intero, dt, novelty, self._last_reward)
        self._last_reward = None
        self.hippocampus.fade(dt)
        self.ws.cycle()

        proposals = self.prefrontal.propose(self) + self._reflexes(intero, drives)
        goal = self.prefrontal.active()
        context = f"{'lying' if intero.lying else 'up'}/{goal.kind if goal else 'idle'}"
        chosen = self.basal_ganglia.select(proposals, context, drives.vetoes, self._risk)
        if chosen is None:
            self.body.advance(self.config.tick_s)
        else:
            self._act(chosen, context)
        self.precision.tick()
        return chosen

    def _reflexes(self, intero, drives) -> list[Proposal]:
        out = []
        if intero.lying and not intero.latched:
            out.append(Proposal("get_up", {}, "brainstem", value=0.9, urgency=1.0, reason="I am on the floor"))
        if drives.heat >= 0.8:
            out.append(Proposal("wait", {"seconds": 20}, "hypothalamus", value=0.6, urgency=drives.heat,
                                reason="servos hot: cool down"))
        if drives.energy >= 0.8 and not intero.lying:
            out.append(Proposal("posture:rest", {}, "hypothalamus", value=0.5, urgency=drives.energy,
                                reason="battery low"))
        return out

    def _risk(self, p: Proposal) -> float:
        skill = _skill(p)
        if skill is None:
            return 0.0
        return self.cerebellum.predict(skill, int(p.args.get("steps", 1))).fall_p

    def _act(self, p: Proposal, context: str) -> None:
        hc, pf = self.hippocampus, self.prefrontal
        goal = next((g for g in pf.goals if g.id == p.goal_id), None)
        before = pf.progress(goal, self) if goal else 0.0
        job: dict | None = None
        surprise = 0.0
        if p.action == "scan":
            p.args["_heading"] = hc.heading
            for pan in p.args.get("pans", [-45, 0, 45]):
                self.body.head(pan, 0)
                self.brainstem.intero.head_pan = pan
                self.perceive()
            self.body.head(0, 0)
            self.brainstem.intero.head_pan = 0.0
        elif p.action == "look":
            self.body.head(float(p.args.get("pan", 0)), float(p.args.get("tilt", 0)))
        elif p.action == "wait":
            self.body.advance(float(p.args.get("seconds", 5)))
        elif p.action == "say":
            text = str(p.args.get("text", ""))
            self.said.append(text)
            if self.speak:
                self.speak(text)
        else:
            skill = _skill(p)
            count = max(1, min(5, int(p.args.get("steps", 1))))
            if skill is None or (self.available and skill not in self.available):
                job = {"skill": skill or p.action, "count": count, "state": "failed", "said": ["not available"]}
            else:
                pred = self.cerebellum.predict(skill, count)
                seen_before = dict(self._last_obs)
                try:
                    job = self.body.execute(skill, count)
                except (MotionRefused, OSError, RuntimeError) as e:
                    job = {"skill": skill, "count": count, "state": "failed", "said": [str(e)]}
                self.jobs += 1
                surprise = self.cerebellum.update(job)
                fell = "fell" in (job.get("said") or [])
                self.falls += fell
                done_frac = 0.5 if fell else (1.0 if job.get("state") == "done" else 0.0)
                yaw = job.get("yaw_deg")
                imu = self.body.state().get("heading_deg") if self.config.use_imu_heading else None
                hc.integrate(pred.yaw_deg * done_frac if yaw is None else float(yaw),
                             pred.forward_m * done_frac, pred.lateral_m * done_frac, imu)
                self.perceive()
                if self.config.visual_odometry and skill == "walk_forward" and done_frac == 1.0:
                    for feat, (b0, d0) in seen_before.items():
                        b1, d1 = self._last_obs.get(feat, (999.0, 999.0))
                        if abs(b0) < 25 and abs(b1) < 25 and d0 < 1.5 and d1 < 1.5:
                            self.cerebellum.learn_displacement(skill, count, d0 - d1)
                            break
        after = pf.progress(goal, self) if goal else 0.0
        pf.on_outcome(p, job)
        reward = max(-1.0, min(1.0, after - before))
        if goal is not None and goal.state == "done":
            reward += 1.0
        if job is not None:
            if "fell" in (job.get("said") or []):
                reward -= 1.0
            elif job.get("state") != "done":
                reward -= 0.3
        self.basal_ganglia.learn(context, p.action, reward)
        self._last_reward = reward
        hc.record(Episode(self.clock(), context, p.action, job or {}, round(reward, 3), round(surprise, 3),
                          (round(hc.x, 3), round(hc.y, 3), round(hc.heading, 1))))

    # ---- running -----------------------------------------------------------------------------------------------
    def run(self, max_seconds: float = 300.0, max_cycles: int = 2000, until_idle: bool = True) -> dict:
        start = self.clock()
        while self.cycles < max_cycles and self.clock() - start < max_seconds:
            self.step()
            if until_idle and self.prefrontal.active() is None:
                break
        return self.summary(self.clock() - start)

    def summary(self, elapsed: float | None = None) -> dict:
        goals = self.prefrontal.goals
        top = [g for g in goals if g.parent is None]
        errs = self.cerebellum.errors
        out = {
            "preset": self.config.name, "cycles": self.cycles, "seconds": round(elapsed or 0.0, 1), "jobs": self.jobs,
            "falls": self.falls, "goals": {g.label(): g.state for g in top},
            "success": bool(top) and all(g.state == "done" for g in top),
            "broadcasts": self.ws.ignitions, "messages": self.ws.posts, "workspace_entropy": round(self.ws.entropy(), 3),
            "impasses": self.impasses, "relaxations": self.precision.relaxations,
            "deliberations": self.prefrontal.deliberations, "places": sorted(self.hippocampus.places),
            "yaw_err_first": round(sum(errs[:5]) / len(errs[:5]), 2) if errs else None,
            "yaw_err_last": round(sum(errs[-5:]) / len(errs[-5:]), 2) if errs else None,
            "learned_turn_deg_per_step": {k: round(self.cerebellum.model(k).yaw_per_step, 2)
                                          for k in ("turn_left", "turn_right")},
            "pose_estimate": [round(self.hippocampus.x, 2), round(self.hippocampus.y, 2),
                              round(self.hippocampus.heading, 1)],
        }
        if self.config.log_dir:
            self.cerebellum.save(Path(self.config.log_dir) / "cerebellum.json")
        return out

    def config_dict(self) -> dict:
        return asdict(self.config)


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _skill(p: Proposal) -> str | None:
    fam, _, rest = p.action.partition(":")
    if fam == "move":
        return MOVE_SKILLS.get(rest, rest if rest in MOVE_SKILLS.values() else None)
    if fam == "posture":
        return POSTURE_SKILLS.get(rest)
    if fam == "gesture":
        return rest if rest in GESTURES else None
    if fam == "get_up":
        return "get_up"
    return None


__all__ = ["Brain", "BrainConfig", "PRESETS"]
