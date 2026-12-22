"""Claude in the lab: a chat (text, images, voice transcripts) whose tools author, simulate, refine, save and -
when the owner has armed the body - run moves on Tony. Messages API with a manual tool loop, so every body call goes
through the Lab's gate and the dashboard's "body armed" switch, never around them."""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from pathlib import Path

from .joints import JOINTS, MEANING
from .moves import standing

MODEL = os.environ.get("TONYPI_LAB_MODEL_ID", "claude-opus-5-5")  # Mark's default; fable-5-2 if necessary
MAX_TOOL_ROUNDS = 40

SYSTEM = """You are Tony's motor cortex in the Motion Lab: you design, simulate, refine and run movements for Tony,
a Hiwonder TonyPi humanoid (16 bus servos, ~37 cm tall, 1.5 kg) that lives on the floor of Mark's home. Mark talks
to you from the lab dashboard by text, voice transcript or images.

How bodies move here
- A move is JSON: {"name", "description", "keyframes": [{"ms", "pose": {joint: degrees}, "ease": "smooth"|"linear",
  "hold_ms"}], "relative", "symmetric", "return_to_start", "return_ms", "limits": {"max_tilt_deg",
  "allow_ground_contact", "locomotion"}, "tags"}. Angles are simulator degrees, 0 = straight home pose (legs straight,
  arms hanging). Unnamed joints keep their previous targets. Every frame drives all 16 joints.
- He stands with bent knees, and every move begins there: {stand}
- Joint directions (verified on the model):
{meaning}
- Joint limits come from Tony's calibration (list_joints). Never exceed them; compile errors tell you exactly what
  is out of range or too fast.
- Balance: Tony's feet are small. Keep the centre of mass over the feet: shift weight with hip_roll/ankle_roll
  before lifting a leg, move slowly (>= 600 ms for large swings), prefer smooth easing, and return to start.

The rule that keeps Tony safe
1. simulate_move first, always. The MuJoCo gate checks tilt, support margin, ground and self contact, servo torque,
   speed, final pose and travel. Read the failed checks and fix the move; iterate until it passes.
2. Only a passed simulation can run on the body (run_simulation, or try_move with execute=true, which simulates
   from Tony's measured pose and runs only on a pass). If the body is not armed, say so and stop at the simulation:
   Mark arms the body from the dashboard. Never claim a move ran if it did not.
3. stop is always available and always wins. You never clear a stop latch.
4. Save moves that work (save_move simulates again, standing; mirror_move makes the other side). Use refine_move to
   tune a draft numerically toward an objective (reach, height, stability, travel, turn), and dream to let him look
   for something himself: he varies moves in many simulated worlds and saves what holds up.

Be concise. When you show results, give the verdict and the one or two numbers that matter. Mark may describe a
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
    {"name": "stop", "description": "Stop Tony now (latched until Mark clears it).",
     "input_schema": {"type": "object", "properties": {}}},
]


class LabAgent:
    def __init__(self, lab, model: str = MODEL, effort: str = "medium", client=None) -> None:
        self.lab, self.model, self.effort = lab, model, effort
        self._client = client
        self.messages: list = []
        self.body_armed = False
        self.busy = threading.Lock()
        self.refine_cancel = None

    @property
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def reset(self) -> None:
        self.messages = []

    def system(self) -> str:
        meaning = "\n".join(f"  - {part}: {text}" for part, text in MEANING.items())
        stand = ", ".join(f"{JOINTS[s].name} {deg:.0f}" for s, deg in standing().items() if JOINTS[s].side == "left")
        return SYSTEM.replace("{meaning}", meaning).replace("{stand}", stand + " (the right side mirrored)")

    # ---- tools ------------------------------------------------------------------------------------------------------

    def _need_armed(self) -> None:
        if not self.body_armed:
            raise PermissionError("the body is not armed; Mark arms it from the dashboard (simulation still works)")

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
            self.refine_cancel = r.cancelled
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

    # ---- chat -------------------------------------------------------------------------------------------------------

    def chat(self, text: str, images: list[tuple[str, str]] | None = None, on_event=None) -> str:
        """One user turn. images: [(media_type, base64)]. Emits events while it works; returns the final text."""
        emit = on_event or (lambda e: None)
        if not self.busy.acquire(blocking=False):
            raise RuntimeError("Claude is still working on the last message")
        try:
            content = [{"type": "image", "source": {"type": "base64", "media_type": mt, "data": data}}
                       for mt, data in (images or [])]
            content.append({"type": "text", "text": text or "(see image)"})
            self.messages.append({"role": "user", "content": content})
            final = ""
            for _ in range(MAX_TOOL_ROUNDS):
                response = self.client.beta.messages.create(
                    model=self.model, max_tokens=16000, system=self.system(), tools=TOOLS,
                    messages=self.messages, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                    output_config={"effort": self.effort})
                self.messages.append({"role": "assistant", "content": response.content})
                if response.stop_reason == "refusal":
                    emit({"event": "chat", "role": "assistant", "text": "(the model declined this request)"})
                    return "(declined)"
                for block in response.content:
                    if block.type == "text" and block.text.strip():
                        final = block.text
                        emit({"event": "chat", "role": "assistant", "text": block.text})
                uses = [b for b in response.content if b.type == "tool_use"]
                if response.stop_reason != "tool_use" or not uses:
                    return final
                results = []
                for use in uses:
                    emit({"event": "tool", "name": use.name, "input": use.input})
                    t0 = time.monotonic()
                    try:
                        out = self.call_tool(use.name, dict(use.input or {}))
                        results.append({"type": "tool_result", "tool_use_id": use.id, "content": out})
                        emit({"event": "tool_result", "name": use.name, "ok": True,
                              "seconds": round(time.monotonic() - t0, 1), "preview": _preview(out)})
                    except Exception as e:
                        results.append({"type": "tool_result", "tool_use_id": use.id, "is_error": True,
                                        "content": f"{type(e).__name__}: {e}"})
                        emit({"event": "tool_result", "name": use.name, "ok": False, "error": str(e)})
                self.messages.append({"role": "user", "content": results})
            return final + "\n(stopped after too many tool rounds)"
        finally:
            self.busy.release()


def _text(value) -> list:
    return [{"type": "text", "text": json.dumps(value, default=str)[:60000]}]


def _image(b64: str, media_type: str = "image/jpeg") -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}}


def _preview(content: list) -> str:
    texts = [c["text"] for c in content if c.get("type") == "text"]
    images = sum(c.get("type") == "image" for c in content)
    return (texts[0][:400] if texts else "") + (f" [+{images} image(s)]" if images else "")
