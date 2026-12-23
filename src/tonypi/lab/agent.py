"""Claude in the lab: a chat (text, images, voice transcripts) whose tools author, simulate, refine, save and -
when the owner has armed the body - run moves on Tony. The tools run in this process, so every body call goes through
the Lab's gate and the dashboard's "body armed" switch, never around them.

Two ways to Claude: the owner's Claude plan through Claude Code, which comes with the Agent SDK and has to be signed in
once (docs/MOTION_LAB.md), and an API key. The plan goes first."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import threading
import time
from importlib.util import find_spec
from pathlib import Path

from .joints import JOINTS, MEANING
from .moves import standing

MODELS = ("claude-opus-5-6", "claude-fable-5-2")  # for most work, and for what is too hard for it
MODEL = os.environ.get("TONYPI_LAB_MODEL_ID", MODELS[0])
MAX_TOOL_ROUNDS = 40

SYSTEM = """You are Tony's motor cortex in the Motion Lab: you design, simulate, refine and run movements for Tony,
a Hiwonder TonyPi humanoid (16 bus servos, ~37 cm tall, 1.5 kg) that lives on the floor of his owner's home. The owner
talks to you from the lab dashboard by text, voice transcript or images.

How bodies move here
- A move is JSON: {"name", "description", "keyframes": [{"ms", "pose": {joint: degrees}, "ease": "smooth"|"linear",
  "hold_ms"}], "relative", "symmetric", "return_to_start", "return_ms", "balance": "left"|"right", "limits":
  {"max_tilt_deg", "allow_ground_contact", "locomotion"}, "tags"}. Angles are simulator degrees, 0 = straight home pose
  (legs straight, arms hanging). Unnamed joints keep their previous targets. Every frame drives all 16 joints.
- He stands with bent knees, and every move begins there: {stand}
- Joint directions (verified on the model):
{meaning}
- Joint limits come from Tony's calibration (list_joints). Never exceed them; compile errors tell you exactly what
  is out of range or too fast.
- Balance: Tony's feet are small. Keep the centre of mass over the feet: shift weight with hip_roll/ankle_roll
  before lifting a leg, move slowly (>= 600 ms for large swings), prefer smooth easing, and return to start.
- On one leg: his carpet gives way, and he tips over with it. "balance" names the leg that carries him, and its ankle
  answers his balance sensor while the move runs. Always set it when a foot leaves the floor.

The rule that keeps Tony safe
1. simulate_move first, always. The MuJoCo gate checks tilt, support margin, ground and self contact, servo torque,
   speed, final pose and travel. Read the failed checks and fix the move; iterate until it passes.
2. Only a passed simulation can run on the body (run_simulation, or try_move with execute=true, which simulates
   from Tony's measured pose and runs only on a pass). If the body is not armed, say so and stop at the simulation:
   the owner arms the body from the dashboard. Never claim a move ran if it did not.
3. stop is always available and always wins. You never clear a stop latch.
4. Save moves that work (save_move simulates again, standing; mirror_move makes the other side). Use refine_move to
   tune a draft numerically toward an objective (reach, height, stability, travel, turn), and dream to let him look
   for something himself: he varies moves in many simulated worlds and saves what holds up.

Be concise. When you show results, give the verdict and the one or two numbers that matter. The owner may describe a
move loosely ("wave with the left hand", "do a little dance"); design it, simulate it, fix it, and report.
"""

TOOLS = [
    {"name": "lab_status", "description": "Robot connection, posture, battery, temperatures, stop latch, measured "
     "joint angles, calibration completeness, whether the body is armed.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "list_joints", "description": "The 16 joints: names, sides, mirror rules, directions and calibrated "
     "limits in degrees.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "list_moves", "description": "Saved moves in the lab library with their sim status and body trials.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_move", "description": "A saved move's JSON.", "input_schema": {
        "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "simulate_move", "description": "Run a move in MuJoCo and judge it with the gate. Give `move` (JSON) or "
     "`name` (saved). start: auto (measured body pose if connected, else stand) | stand | current | home (all joints at 0) | a saved pose. "
     "render=true returns pictures of the simulation. The dashboard replays it in 3D.",
     "input_schema": {"type": "object", "properties": {
         "move": {"type": "object"}, "name": {"type": "string"}, "start": {"type": "string"},
         "render": {"type": "boolean"}}}},
    {"name": "run_simulation", "description": "Run a PASSED simulation report on Tony's body (needs the body armed; "
     "re-checks pose drift, battery, temperature, stop latch first). Returns the body result and sim-to-real gaps.",
     "input_schema": {"type": "object", "properties": {"report_id": {"type": "string"}}, "required": ["report_id"]}},
    {"name": "try_move", "description": "Temporary move: simulate from Tony's current pose and, if execute=true, the "
     "body is armed and the simulation passes, run it immediately. Not saved.",
     "input_schema": {"type": "object", "properties": {"move": {"type": "object"}, "name": {"type": "string"},
                                                       "execute": {"type": "boolean"}}}},
    {"name": "save_move", "description": "Save a move to the library (it must pass the simulation, standing).",
     "input_schema": {"type": "object", "properties": {"move": {"type": "object"}, "note": {"type": "string"}},
                      "required": ["move"]}},
    {"name": "mirror_move", "description": "Save the left/right mirror of a saved move under a new name.",
     "input_schema": {"type": "object", "properties": {"name": {"type": "string"}, "new_name": {"type": "string"}},
                      "required": ["name", "new_name"]}},
    {"name": "refine_move", "description": "Numerically tune a move's keyframe angles in simulation toward an "
     "objective (cross-entropy search, ~100-200 simulations). objective: {type: stability} | {type: reach, body: "
     "l_gripper|r_gripper|head_tilt|l_ankle_roll|r_ankle_roll, target: [x,y,z] metres, +x left, -y forward, z up} | "
     "{type: height, body} | {type: travel, direction: forward|backward|left|right} | {type: turn, deg}. Returns the "
     "improved move (not saved).", "input_schema": {"type": "object", "properties": {
         "move": {"type": "object"}, "objective": {"type": "object"}, "iterations": {"type": "integer"},
         "tune_timing": {"type": "boolean"}}, "required": ["move", "objective"]}},
    {"name": "dream", "description": "Let Tony search in the background: thousands of variations of what he knows, in "
     "random worlds; what does something new and holds up is saved as a move. about: one of the kinds in list_dreams.",
     "input_schema": {"type": "object", "properties": {"about": {"type": "string"}, "seconds": {"type": "integer"}}}},
    {"name": "list_dreams", "description": "What he is dreaming about, what he found, and what he can dream about.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "look", "description": "A photo from Tony's head camera.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "say", "description": "Speak through Tony's speaker.", "input_schema": {
        "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "run_skill", "description": "Run one of Tony's verified library skills through tonyd (stand, wave, bow, "
     "walk_forward, get_up, ...; needs the body armed).", "input_schema": {"type": "object", "properties": {
         "skill": {"type": "string"}, "count": {"type": "integer"}}, "required": ["skill"]}},
    {"name": "stop", "description": "Stop Tony now (latched until the owner clears it).",
     "input_schema": {"type": "object", "properties": {}}},
]


def on_plan() -> bool:
    """Can the chat run on the owner's Claude plan: is Claude Code here, and signed in? Looks at the disk only."""
    return find_spec("claude_agent_sdk") is not None and bool(
        os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or (Path.home() / ".claude/.credentials.json").exists()
        or sys.platform == "darwin")  # a Mac keeps the sign-in in its keychain


class LabAgent:
    def __init__(self, lab, model: str = MODEL, effort: str = "medium", client=None) -> None:
        self.lab, self.model, self.effort = lab, model, effort
        self._client = client  # an API client to use whatever is signed in (tests)
        self.body_armed = False
        self.busy = threading.Lock()
        self.reset()

    def reset(self) -> None:
        """A new conversation. Its instructions and history are only ever added to: Claude checks that."""
        self.session: str | None = None  # Claude Code's name for the conversation, on the plan
        self.messages: list = []  # the conversation itself, on an API key
        meaning = "\n".join(f"  - {part}: {text}" for part, text in MEANING.items())
        stand = ", ".join(f"{JOINTS[s].name} {deg:.0f}" for s, deg in standing().items() if JOINTS[s].side == "left")
        self.system = SYSTEM.replace("{meaning}", meaning).replace("{stand}", stand + " (the right side mirrored)")

    @property
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    # ---- tools ------------------------------------------------------------------------------------------------------

    def _need_armed(self) -> None:
        if not self.body_armed:
            raise PermissionError("the body is not armed; the owner arms it from the dashboard (simulation still works)")

    def call_tool(self, name: str, args: dict) -> list:
        lab = self.lab
        if name == "lab_status":
            return _text(lab.status() | {"body_armed": self.body_armed})
        if name == "list_joints":
            return _text(lab.joints())
        if name == "list_moves":
            return _text(lab.library.list())
        if name == "get_move":
            return _text(lab.library.get(args["name"]))
        if name == "simulate_move":
            out = lab.simulate(args.get("move"), args.get("name"), start=args.get("start", "auto"),
                               render=bool(args.get("render")))
            images = out.pop("images_b64", [])
            return _text(out) + [_image(i) for i in images]
        if name == "run_simulation":
            self._need_armed()
            return _text(lab.run_report(args["report_id"]))
        if name == "try_move":
            execute = bool(args.get("execute"))
            if execute:
                self._need_armed()
            return _text(lab.try_move(args.get("move"), args.get("name"), execute=execute))
        if name == "save_move":
            return _text(lab.save_move(args["move"], note=args.get("note", "")))
        if name == "mirror_move":
            return _text(lab.mirror(args["name"], args["new_name"]))
        if name == "refine_move":
            from .learn import Refiner

            r = Refiner(lab, args["move"], args["objective"], iterations=min(20, int(args.get("iterations", 10))),
                        tune_timing=bool(args.get("tune_timing")),
                        on_progress=lambda p: lab.emit("learn", **p))
            result = r.run()
            sim = lab.simulate(result["move"], start="stand")  # replay the winner in the viewer
            return _text(result | {"final_simulation": sim})
        if name == "dream":
            return _text(lab.dream(args.get("about"), args.get("seconds", 60)))
        if name == "list_dreams":
            return _text(lab.dreams())
        if name == "look":
            self._need_robot()
            shot = lab.robot.snapshot()
            return [_image(base64.b64encode(Path(shot["path"]).read_bytes()).decode()),
                    {"type": "text", "text": json.dumps({k: shot.get(k) for k in ("head_deg", "utc") if k in shot})}]
        if name == "say":
            self._need_robot()
            lab.robot.say(args["text"])
            return _text({"said": args["text"]})
        if name == "run_skill":
            self._need_armed()
            return _text(lab.robot.run_skill(args["skill"], int(args.get("count", 1))))
        if name == "stop":
            return _text(lab.stop())
        raise ValueError(f"unknown tool {name}")

    def _need_robot(self) -> None:
        if not self.lab.robot.available:
            raise RuntimeError("no robot connected (simulator-only mode)")

    def _use(self, name: str, args: dict, emit) -> tuple[list, bool]:
        """Run a tool where the dashboard can see it: what it answered, and whether it worked."""
        emit({"event": "tool", "name": name, "input": args})
        t0 = time.monotonic()
        try:
            out = self.call_tool(name, args)
        except Exception as e:
            emit({"event": "tool_result", "name": name, "ok": False, "error": str(e)})
            return [{"type": "text", "text": f"{type(e).__name__}: {e}"}], False
        emit({"event": "tool_result", "name": name, "ok": True, "seconds": round(time.monotonic() - t0, 1),
              "preview": _preview(out)})
        return out, True

    # ---- chat -------------------------------------------------------------------------------------------------------

    def chat(self, text: str, images: list[tuple[str, str]] | None = None, on_event=None) -> str:
        """One user turn. images: [(media_type, base64)]. Emits events while it works; returns the final text."""
        emit = on_event or (lambda e: None)
        if not self.busy.acquire(blocking=False):
            raise RuntimeError("Claude is still working on the last message")
        try:
            content = [*(_image(data, mt) for mt, data in images or []), {"type": "text", "text": text or "(see image)"}]
            if self._client is None and on_plan():
                try:
                    return asyncio.run(self._chat_on_plan(content, emit))
                except PlanUnavailable as e:
                    if not os.environ.get("ANTHROPIC_API_KEY"):
                        raise
                    emit({"event": "chat", "role": "note", "text": f"The Claude plan is not available ({e}), so this "
                          "goes through the API key, without what we said before."})
            return self._chat_on_key(content, emit)
        finally:
            self.busy.release()

    async def _chat_on_plan(self, content: list, emit) -> str:
        """Claude Code runs the conversation, with none of its own tools and all of these. It is started for each
        message and picks the conversation up again: it takes a few hundred MB, which the robot has better uses for."""
        from claude_agent_sdk import (
            AssistantMessage,
            ClaudeAgentOptions,
            ClaudeSDKClient,
            ClaudeSDKError,
            ResultMessage,
            SdkMcpTool,
            create_sdk_mcp_server,
        )

        used = []

        def tool(t: dict) -> SdkMcpTool:
            async def run(args: dict) -> dict:
                used.append(t["name"])
                out, worked = await asyncio.to_thread(self._use, t["name"], args, emit)
                return {"content": [c if c["type"] == "text" else {"type": "image", "data": c["source"]["data"],
                                                                   "mimeType": c["source"]["media_type"]} for c in out],
                        "is_error": not worked}
            return SdkMcpTool(t["name"], t["description"], t["input_schema"], run)

        async def message():
            yield {"type": "user", "message": {"role": "user", "content": content}}

        options = ClaudeAgentOptions(
            model=self.model, effort=self.effort, system_prompt=self.system, resume=self.session,
            tools=[], mcp_servers={"lab": create_sdk_mcp_server("lab", tools=[tool(t) for t in TOOLS])},
            allowed_tools=["mcp__lab"], strict_mcp_config=True, setting_sources=[], max_turns=MAX_TOOL_ROUNDS,
            cwd=self.lab.library.root, env={"ANTHROPIC_API_KEY": "", "ANTHROPIC_AUTH_TOKEN": "",  # or it would bill those
                                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"})
        final, problem = "", ""
        try:
            async with ClaudeSDKClient(options) as claude:
                await claude.query(message())
                async for m in claude.receive_response():
                    if isinstance(m, AssistantMessage) and not m.error:
                        final = _show(m.content, emit) or final
                    elif isinstance(m, AssistantMessage):
                        problem = _show(m.content, lambda e: None) or m.error
                    elif isinstance(m, ResultMessage):
                        self.session = self.session if m.is_error else m.session_id
                        if m.subtype == "error_max_turns":
                            final += "\n(stopped after too many tool rounds)"
                        elif m.is_error:
                            problem = problem or m.result or "; ".join(m.errors or []) or m.subtype
        except ClaudeSDKError as e:
            problem = str(e)
        if problem and used:  # half done: starting over on another way in could do things twice
            raise RuntimeError(problem)
        if problem:
            raise PlanUnavailable(problem)
        return final

    def _chat_on_key(self, content: list, emit) -> str:
        before, final = len(self.messages), ""
        self.messages.append({"role": "user", "content": content})
        for _ in range(MAX_TOOL_ROUNDS):
            response = self.client.beta.messages.create(
                model=self.model, max_tokens=16000, system=self.system, tools=TOOLS, messages=self.messages,
                cache_control={"type": "ephemeral"}, output_config={"effort": self.effort}, fallbacks="default",
                thinking={"type": "adaptive", "display": "updates"},  # what it says between two tool calls
                betas=["server-side-fallback-2026-07-01", "thinking-display-updates-2026-08-18"])
            if response.stop_reason == "refusal":
                del self.messages[before:]  # or it would stand in the way of everything after it
                emit({"event": "chat", "role": "assistant", "text": "(the model declined this request)"})
                return "(declined)"
            self.messages.append({"role": "assistant", "content": response.content})
            final = _show(response.content, emit) or final
            uses = [b for b in response.content if b.type == "tool_use"]
            if not uses:
                return final
            results = []
            for use in uses:
                out, worked = self._use(use.name, dict(use.input or {}), emit) if response.stop_reason == "tool_use" \
                    else ([{"type": "text", "text": "Not run: your reply was cut off here. Send this call again."}], False)
                results.append({"type": "tool_result", "tool_use_id": use.id, "content": out, "is_error": not worked})
            self.messages.append({"role": "user", "content": results})
        return final + "\n(stopped after too many tool rounds)"


class PlanUnavailable(RuntimeError):
    """Claude Code did not get to work: signed out, over the plan's limit, not reachable."""


def _show(content: list, emit) -> str:
    """Put what Claude said on the dashboard: its answer, and its notes between tool calls. Returns the last text."""
    text = ""
    for block in content:
        said, note = getattr(block, "text", ""), getattr(block, "thinking", "")
        if said and said.strip():
            text = said
            emit({"event": "chat", "role": "assistant", "text": said})
        elif note and note.strip():
            emit({"event": "chat", "role": "note", "text": note})
    return text


def _text(value) -> list:
    return [{"type": "text", "text": json.dumps(value, default=str)[:60000]}]


def _image(b64: str, media_type: str = "image/jpeg") -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}}


def _preview(content: list) -> str:
    texts = [c["text"] for c in content if c.get("type") == "text"]
    images = sum(c.get("type") == "image" for c in content)
    return (texts[0][:400] if texts else "") + (f" [+{images} image(s)]" if images else "")
