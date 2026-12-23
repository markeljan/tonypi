"""Prefrontal cortex: goals, plans and deliberation.

System 1 (fast, every cycle): rule-based goal policies turn the top goal into proposals using what the other regions
know: the hippocampal map ("where is the ball?"), the cerebellum's forward models ("how many turn_left steps make 70
degrees?") and the drives. System 2 (slow, optional): an LLM ``Deliberator`` is consulted only when System 1 cannot
parse a request or hits an impasse (no progress for a while), the way effortful thought is recruited only when
habits fail. Its output is new goals in the same small vocabulary, never joint commands.

Goal kinds: find, approach, face, turn, gesture, explore, rest, say.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from tonypi.cortex.body import GESTURES
from tonypi.cortex.workspace import Content, Proposal, Workspace

GOAL_KINDS = ("find", "approach", "face", "turn", "gesture", "explore", "rest", "say")


@dataclass
class Goal:
    id: str
    kind: str
    target: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    priority: int = 3
    state: str = "active"  # active | done | failed
    attempts: int = 0
    stalled: int = 0  # cycles without progress
    best: float = float("-inf")  # best progress seen
    data: dict[str, Any] = field(default_factory=dict)  # policy scratch (scan bookkeeping, turn target...)
    parent: str | None = None

    def label(self) -> str:
        return f"{self.kind}:{self.target}" if self.target else self.kind


def parse_goal(text: str) -> dict | None:
    """Plain-language request -> goal spec. None = System 1 doesn't know (ask System 2)."""
    t = text.lower().strip().rstrip(".!?")
    t = re.sub(r"^(hey |ok |hi )?tony[, ]*", "", t)
    t = re.sub(r"\b(please|the|a|an)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if m := re.match(r"(find|look for|search for|where is|where's) (.+)", t):
        return {"kind": "find", "target": m.group(2).strip().replace(" ", "_")}
    if m := re.match(r"(go to|walk to|approach|come to|get to|fetch|go get) (.+)", t):
        return {"kind": "approach", "target": m.group(2).strip().replace(" ", "_")}
    if m := re.match(r"(greet|say hi to|say hello to) (.+)", t):
        return {"kind": "approach", "target": m.group(2).strip().replace(" ", "_"), "args": {"then": "wave"}}
    if m := re.match(r"(face|turn to|turn towards|look at) (.+)", t):
        return {"kind": "face", "target": m.group(2).strip().replace(" ", "_")}
    if t in ("turn around", "about face"):
        return {"kind": "turn", "args": {"deg": 180}}
    if m := re.match(r"turn (left|right)(?: (\d+)(?: degrees?)?)?", t):
        deg = float(m.group(2) or 90)
        return {"kind": "turn", "args": {"deg": deg if m.group(1) == "left" else -deg}}
    for g in GESTURES:
        if t == g.replace("_", " ") or t == g or t.startswith(g.replace("_", " ") + " "):
            return {"kind": "gesture", "target": g}
    if t in ("wave hello", "say hello", "hello", "hi"):
        return {"kind": "gesture", "target": "wave"}
    if t in ("explore", "wander", "look around", "go explore", "explore room"):
        return {"kind": "explore", "args": {"seconds": 60}}
    if t in ("rest", "lie down", "go to sleep", "take a break"):
        return {"kind": "rest"}
    return None


class Deliberator(Protocol):
    def __call__(self, situation: dict) -> dict: ...  # {"thought": str, "goals": [goal spec, ...]}


class Prefrontal:
    name = "prefrontal"

    def __init__(self, ws: Workspace, deliberator: Deliberator | None = None, reach_m: float = 0.3,
                 face_tol_deg: float = 15.0, impasse_cycles: int = 12, explore_when_idle: bool = False) -> None:
        self.ws = ws
        self.deliberator = deliberator
        self.reach_m = reach_m
        self.face_tol_deg = face_tol_deg
        self.impasse_cycles = impasse_cycles
        self.explore_when_idle = explore_when_idle
        self.goals: list[Goal] = []
        self._ids = 0
        self.deliberations = 0
        self.thoughts: list[str] = []

    # ---- goals -----------------------------------------------------------------------------------------------
    def add(self, spec: dict, parent: str | None = None) -> Goal:
        if spec.get("kind") not in GOAL_KINDS:
            raise ValueError(f"unknown goal kind {spec.get('kind')!r}")
        self._ids += 1
        g = Goal(f"g{self._ids}", spec["kind"], spec.get("target", ""), dict(spec.get("args") or {}),
                 int(spec.get("priority", 3)), parent=parent)
        self.goals.append(g)
        self.ws.post(Content("goal", self.name, f"goal:{g.id}", {"goal": g.label(), "event": "adopted"},
                             salience=0.7))
        return g

    def request(self, text: str, situation: Callable[[], dict] | None = None) -> list[Goal]:
        spec = parse_goal(text)
        if spec is not None:
            return [self.add(spec)]
        return self.deliberate({"request": text, **(situation() if situation else {})})

    def deliberate(self, situation: dict) -> list[Goal]:
        if self.deliberator is None:
            self.think(f"I don't know how to do: {situation.get('request') or situation.get('impasse')}")
            return []
        self.deliberations += 1
        try:
            plan = self.deliberator(situation)
        except Exception as e:  # System 2 failing must never break System 1
            self.think(f"deliberation failed: {e}")
            return []
        if plan.get("thought"):
            self.think(str(plan["thought"]))
        out = []
        for spec in plan.get("goals") or []:
            try:
                out.append(self.add(spec))
            except (ValueError, TypeError):
                continue
        return out

    def think(self, text: str) -> None:
        self.thoughts.append(text)
        self.ws.post(Content("thought", self.name, f"thought:{text[:40]}", {"text": text}, salience=0.5))

    def active(self) -> Goal | None:
        live = [g for g in self.goals if g.state == "active"]
        if not live:
            return None
        # children before parents, then priority, then age
        children = {g.parent for g in live if g.parent}
        live = [g for g in live if g.id not in children] or live
        return min(live, key=lambda g: (g.priority, int(g.id[1:])))

    def finish(self, g: Goal, ok: bool, why: str = "") -> None:
        g.state = "done" if ok else "failed"
        self.ws.post(Content("goal", self.name, f"goal:{g.id}",
                             {"goal": g.label(), "event": g.state, "why": why}, salience=0.9))
        if g.parent:
            parent = next((p for p in self.goals if p.id == g.parent), None)
            if parent and not ok:
                self.finish(parent, False, f"subgoal {g.label()} failed")

    # ---- System 1 policies -------------------------------------------------------------------------------------
    def progress(self, g: Goal, brain) -> float:
        hc = brain.hippocampus
        if g.kind in ("approach", "face"):
            ego = brain.egocentric(g.target)
            if ego is None:
                return -10.0
            bearing, dist = ego
            return -(dist + abs(bearing) / 90.0) if g.kind == "approach" else -abs(bearing) / 90.0
        if g.kind == "find":
            return 1.0 if g.target in hc.places else -1.0 + 0.1 * len(g.data.get("scanned", []))
        if g.kind == "turn":
            return -abs(_wrap(g.data.get("heading", hc.heading) - hc.heading)) / 90.0
        return 0.0

    def propose(self, brain) -> list[Proposal]:
        g = self.active()
        if g is None:
            if self.explore_when_idle and brain.hypothalamus.drives.curiosity > 0.7:
                self.add({"kind": "explore", "args": {"seconds": 30}, "priority": 5})
                g = self.active()
            else:
                return []
        p = self.progress(g, brain)
        if p > g.best + 1e-3:
            g.best, g.stalled = p, 0
        else:
            g.stalled += 1
        if g.stalled >= self.impasse_cycles:
            g.stalled = 0
            brain.on_impasse(g)
            if self.deliberator is not None and g.data.get("deliberated", 0) < 2:
                g.data["deliberated"] = g.data.get("deliberated", 0) + 1
                self.deliberate({"impasse": g.label(), **brain.situation()})
        fn = getattr(self, f"_policy_{g.kind}")
        return fn(g, brain)

    def _policy_find(self, g: Goal, brain) -> list[Proposal]:
        hc = brain.hippocampus
        if g.target in hc.places and hc.places[g.target].confidence > 0.3:
            self.finish(g, True, "seen")
            return []
        scanned: list = g.data.setdefault("scanned", [])
        if all(abs(_wrap(hc.heading - h)) > 60 for h in scanned):
            return [Proposal("scan", {"pans": [-45, 0, 45]}, self.name, value=0.7, reason=f"look for {g.target}",
                             goal_id=g.id)]
        turned = g.data.get("turned", 0.0)
        if turned >= 360:
            if g.data.get("walked", 0) >= 3:
                self.finish(g, False, f"{g.target} not found after a full turn and a walk")
                return []
            g.data["walked"] = g.data.get("walked", 0) + 1
            g.data["turned"] = 0.0
            scanned.clear()
            return [Proposal("move:forward", {"steps": 4}, self.name, value=0.5, reason="search elsewhere",
                             goal_id=g.id)]
        # Turn to an unscanned view. The cerebellum knows which way is cheaper (deg per second); the other way stays
        # on offer at a lower value so the basal ganglia can still explore it.
        options = []
        for skill in ("turn_left", "turn_right"):
            if brain.available and skill not in brain.available:
                continue
            m = brain.cerebellum.model(skill)
            options.append((abs(m.yaw_per_step) / max(0.1, m.seconds_per_step), skill))
        options.sort(reverse=True)
        out = []
        for rank, (_, skill) in enumerate(options):
            count = brain.cerebellum.plan_turn(75.0 if skill == "turn_left" else -75.0, {skill})
            out.append(Proposal(f"move:{skill}", {"steps": count[1] if count else 5}, self.name,
                                value=0.6 if rank == 0 else 0.35, reason=f"turn to scan for {g.target}",
                                goal_id=g.id))
        return out

    def _turn_or_walk(self, g: Goal, brain, bearing: float, dist: float | None) -> list[Proposal]:
        if abs(bearing) > self.face_tol_deg:
            plan = brain.cerebellum.plan_turn(bearing, brain.available)
            if plan:
                skill, count, _ = plan
                return [Proposal(f"move:{skill}", {"steps": count}, self.name, value=0.7,
                                 reason=f"turn {bearing:+.0f} deg toward {g.target}", goal_id=g.id)]
        if dist is not None:
            steps = min(4, brain.cerebellum.steps_for(dist - self.reach_m))
            return [Proposal("move:forward", {"steps": steps}, self.name, value=0.7,
                             reason=f"{dist:.2f} m to {g.target}", goal_id=g.id)]
        return []

    def _policy_approach(self, g: Goal, brain) -> list[Proposal]:
        ego = brain.egocentric(g.target)
        if ego is None:
            if not any(c.parent == g.id and c.state == "active" for c in self.goals):
                self.add({"kind": "find", "target": g.target, "priority": g.priority}, parent=g.id)
            return []
        bearing, dist = ego
        if dist <= self.reach_m:
            self.finish(g, True, f"reached {g.target}")
            then = g.args.get("then")
            if then in GESTURES:
                self.add({"kind": "gesture", "target": then, "priority": g.priority})
            return []
        return self._turn_or_walk(g, brain, bearing, dist)

    def _policy_face(self, g: Goal, brain) -> list[Proposal]:
        ego = brain.egocentric(g.target)
        if ego is None:
            if not any(c.parent == g.id and c.state == "active" for c in self.goals):
                self.add({"kind": "find", "target": g.target, "priority": g.priority}, parent=g.id)
            return []
        if abs(ego[0]) <= self.face_tol_deg:
            self.finish(g, True, f"facing {g.target}")
            return []
        return self._turn_or_walk(g, brain, ego[0], None)

    def _policy_turn(self, g: Goal, brain) -> list[Proposal]:
        hc = brain.hippocampus
        if "heading" not in g.data:
            g.data["heading"] = _wrap(hc.heading + float(g.args.get("deg", 90)))
        remaining = _wrap(g.data["heading"] - hc.heading)
        if abs(remaining) <= self.face_tol_deg:
            self.finish(g, True, "turned")
            return []
        plan = brain.cerebellum.plan_turn(remaining, brain.available)
        if not plan:
            self.finish(g, False, "no turn skill available")
            return []
        return [Proposal(f"move:{plan[0]}", {"steps": plan[1]}, self.name, value=0.7,
                         reason=f"{remaining:+.0f} deg left to turn", goal_id=g.id)]

    def _policy_gesture(self, g: Goal, brain) -> list[Proposal]:
        if g.data.get("done"):
            self.finish(g, True)
            return []
        return [Proposal(f"gesture:{g.target}", {}, self.name, value=0.8, goal_id=g.id)]

    def _policy_rest(self, g: Goal, brain) -> list[Proposal]:
        if brain.brainstem.intero.lying or g.data.get("done"):
            self.finish(g, True, "resting")
            return []
        return [Proposal("posture:rest", {}, self.name, value=0.8, goal_id=g.id)]

    def _policy_say(self, g: Goal, brain) -> list[Proposal]:
        if g.data.get("done"):
            self.finish(g, True)
            return []
        return [Proposal("say", {"text": g.args.get("text", g.target)}, self.name, value=0.8, goal_id=g.id)]

    def _policy_explore(self, g: Goal, brain) -> list[Proposal]:
        start = g.data.setdefault("start", brain.clock())
        if brain.clock() - start >= float(g.args.get("seconds", 60)):
            self.finish(g, True, "explored")
            return []
        cur = brain.hypothalamus.drives.curiosity
        out = [Proposal("scan", {"pans": [-45, 0, 45]}, self.name, value=0.3 + 0.4 * cur, goal_id=g.id,
                        reason="what is around me?")]
        for skill in ("turn_left", "turn_right"):
            out.append(Proposal(f"move:{skill}", {"steps": 3}, self.name, value=0.35, goal_id=g.id,
                                reason="new view"))
        out.append(Proposal("move:forward", {"steps": 3}, self.name, value=0.3, goal_id=g.id, reason="go somewhere"))
        return out

    def on_outcome(self, proposal: Proposal, job: dict | None) -> None:
        g = next((x for x in self.goals if x.id == proposal.goal_id), None)
        if g is None:
            return
        g.attempts += 1
        ok = job is None or job.get("state") == "done"
        if g.kind in ("gesture", "rest", "say") and ok:
            g.data["done"] = True
        if g.kind == "find":
            if proposal.action == "scan":
                g.data.setdefault("scanned", []).append(float(proposal.args.get("_heading", 0.0)))
            elif proposal.action.startswith("move:turn") and job:
                g.data["turned"] = g.data.get("turned", 0.0) + abs(float(job.get("yaw_deg") or 0.0))
        if g.attempts > 60:
            self.finish(g, False, "too many attempts")


SYSTEM2_PROMPT = (
    "You are the prefrontal cortex of Tony, a 35 cm humanoid robot. Fast habits already handle simple requests; you "
    "are consulted only for requests they could not parse or when a goal has stalled (an impasse). You get the "
    "situation as JSON: pose, the object map, drives, current goals, what recently reached awareness, and the "
    "available library skills. Reply with one short thought and at most 3 goals. Goal kinds: "
    + ", ".join(GOAL_KINDS) + ". Targets are object names from the map (snake_case). args may carry deg (turn, + = "
    "left), then (a gesture after approach), seconds (explore) or text (say); use null for the others. Tony can only "
    "run library skills: never describe joint movements. If the request is unsafe or impossible, return no goals and "
    "say why in the thought.")

SYSTEM2_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "goals": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": list(GOAL_KINDS)},
                "target": {"type": "string"},
                "args": {"type": "object", "properties": {
                    "deg": {"type": ["number", "null"]}, "then": {"type": ["string", "null"]},
                    "seconds": {"type": ["number", "null"]}, "text": {"type": ["string", "null"]}},
                    "required": ["deg", "then", "seconds", "text"], "additionalProperties": False}},
            "required": ["kind", "target", "args"], "additionalProperties": False}}},
    "required": ["thought", "goals"],
    "additionalProperties": False,
}

# Owner's model policy (2026-12-09): the flagship for most work, the most capable model only when needed.
CLAUDE_DEFAULT_MODEL = "claude-opus-5-6"
CLAUDE_ESCALATION_MODEL = "claude-fable-5-2"


def claude_deliberator(model: str = CLAUDE_DEFAULT_MODEL, effort: str = "medium", client=None) -> Deliberator:
    """System 2 on Claude (default Opus 5.6; pass CLAUDE_ESCALATION_MODEL for Fable 5.2). Structured output keeps
    the reply in the goal vocabulary; server-side fallbacks answer a policy refusal with another model."""
    if client is None:
        import anthropic

        client = anthropic.Anthropic()

    def deliberate(situation: dict) -> dict:
        response = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEM2_PROMPT,
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": SYSTEM2_SCHEMA}},
            messages=[{"role": "user", "content": json.dumps(situation, default=str)}],
        )
        if response.stop_reason == "refusal":
            return {"thought": "I won't plan that.", "goals": []}
        if response.stop_reason != "end_turn":  # cut off, or it never fitted the schema: half a plan is no plan
            return {"thought": f"No plan ({response.stop_reason}).", "goals": []}
        text = next((b.text for b in response.content if b.type == "text"), "")
        plan = json.loads(text) if text else {"thought": "", "goals": []}
        for g in plan.get("goals") or []:  # drop the nulls the strict schema needs
            g["args"] = {k: v for k, v in (g.get("args") or {}).items() if v is not None}
            if not g.get("target"):
                g.pop("target", None)
        return plan

    return deliberate


def gemini_deliberator(model: str | None = None) -> Deliberator:
    """System 2 on Gemini (the repo's brain model). Returns goals in the cortex vocabulary only."""
    from tonypi.agent.gemini_brain import GeminiBrain

    brain = GeminiBrain(model=model, thinking_level="low")
    schema = {"type": "object", "properties": {
        "thought": {"type": "string"},
        "goals": {"type": "array", "items": {"type": "object", "properties": {
            "kind": {"type": "string", "enum": list(GOAL_KINDS)},
            "target": {"type": "string"},
            "args": {"type": "object"}}, "required": ["kind"]}}},
        "required": ["thought", "goals"]}
    system = ("You are the prefrontal cortex of Tony, a small humanoid robot. Fast habits already handle simple "
              "requests; you are consulted only for unparsed requests or impasses. Reply with one short thought and "
              "at most 3 goals using kinds " + ", ".join(GOAL_KINDS) + ". Targets are object names from the map. "
              "Never invent joint movements. If the request is unsafe or impossible, return no goals and say why.")

    def deliberate(situation: dict) -> dict:
        raw = brain.plan_raw(json.dumps(situation, default=str)[:6000], system_prompt=system, actions_schema=schema)
        return json.loads(raw)

    return deliberate


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0
