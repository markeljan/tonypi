"""tonypi-mcp: the robot as an MCP server (Streamable HTTP), for Tony's Codex brain, Claude Code, or any MCP client.

A layer over tonyd's socket (body, camera) and the voice's (speech). It retains bounded camera history
but never touches the hardware, so it can restart freely. Everyday tools: http://127.0.0.1:8765/mcp. The learning tools
(TONYPI_MCP_PROFILE=learning) have a server of their own, :8768 or stdio, that runs only when the owner asks for it.
"""

from __future__ import annotations

import argparse
import json
import math
import logging
import os
import re
import socket
from typing import Annotated, Literal, get_args

from pydantic import Field, StrictBool
from contextlib import asynccontextmanager, contextmanager

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.utilities.types import Image

from tonypi.core import version
from tonypi.core.client import BodyClient
from tonypi.core.paths import run_dir
from tonypi.home import tools as home_tools
from tonypi.mind import pictures
from tonypi.mind import tools as mind_tools
from tonypi.tonyd.client import TonydClient, TonydError
from tonypi.video_context import FrameHistory

context_camera = TonydClient()
frame_history = FrameHistory(lambda: context_camera.call("snapshot", timeout=2))


@asynccontextmanager
async def _lifespan(server):
    frame_history.start()
    try:
        yield {}
    finally:
        frame_history.stop()
        context_camera.close()


mcp = MCPServer(
    "tonypi",
    lifespan=_lifespan,
    instructions=(
        "Tony's everyday interface uses a curated motion library. Use status for available names, move for bounded "
        "steps, turn for degrees or to face somebody, go to come to somebody or go back, posture, get_up, gesture or "
        "run_skill for library composites. Moves the library lacks (one arm up, "
        "a new gesture) are designed as Motion Lab moves: lab_try simulates a joint-space move in MuJoCo from the "
        "measured pose and runs it on the body only if the simulation gate passes; lab_save keeps it; lab_run runs "
        "a saved one (simulated again first). Never send joint angles any other way. "
        "tonyd owns guarded fall recovery; stop never waits for a model. "
        "see_myself shows Tony from outside, through the camera on the desk; the home_ tools find, set up, read and "
        "switch the home's devices. recall, remember and forget are his long-term memory. "
        "Learning tools require a separately launched owner-requested learning profile. Model validation is not "
        "hardware validation. Walking distance has no measured calibration; inspect after short moves."
    ),
)
body = BodyClient()
tonyd, lab = body.tonyd, body.lab

PROFILE = os.environ.get("TONYPI_MCP_PROFILE", "everyday")
if PROFILE not in ("everyday", "learning"):
    raise ValueError("TONYPI_MCP_PROFILE must be everyday or learning")
StepCount = Annotated[int, Field(strict=True, ge=1, le=5)]
EVERYDAY_TOOLS = {"move", "turn", "go", "posture", "get_up", "gesture", "look", "look_around", "perceive", "say", "stop",
                  "status", "run_skill", "update_myself",
                  # Motion Lab (owner, 2026-12-10): Tony designs his own moves; MuJoCo gates every body run.
                  "lab_moves", "lab_run", "lab_try", "lab_save", "lab_dream", "lab_practise"}
# The desk camera and the home's devices (owner, 2026-12-22; docs/HOME.md): they ask tonypi-home, none moves the body.
HOME_TOOLS = set(home_tools.register(mcp))
MIND_TOOLS = set(mind_tools.register(mcp))  # his memory (docs/MIND.md)


def _tool():
    def register(fn):
        if PROFILE == "learning" or fn.__name__ in EVERYDAY_TOOLS:
            mcp.tool()(fn)
        return fn
    return register


def _execute(skill: str, count: int, wait: bool) -> dict:
    if type(count) is not int or not 1 <= count <= 5:
        raise ToolError("steps/count must be an integer from 1 to 5")
    if type(wait) is not bool:
        raise ToolError("wait must be boolean")
    with _robot():
        return tonyd.call("execute", timeout=185 if wait else 10, skill=skill, count=count,
                          wait=wait, wait_s=180)["job"]


@_tool()
def move(direction: Literal["forward", "backward", "turn_left", "turn_right", "side_left", "side_right"], steps: StepCount = 1, wait: StrictBool = True) -> dict:
    """Move in 1..5 open-loop steps. direction: forward, backward, turn_left, turn_right, side_left, side_right.
    No distance conversion until measured on hardware; use status and perceive after a short leg."""
    names = {"forward": "walk_forward", "backward": "walk_backward", "turn_left": "turn_left",
             "turn_right": "turn_right", "side_left": "step_left", "side_right": "step_right"}
    if direction not in names:
        raise ToolError("unknown direction; use " + ", ".join(names))
    return _execute(names[direction], steps, wait)


@_tool()
def turn(to: Literal["left", "right", "somebody"], degrees: Annotated[float, Field(ge=10, le=360)] = 90) -> dict:
    """Turn on the spot by so many degrees, as his gyro counts them, right to about 9: 180 is "turn around", and what
    look_around showed at "30 left" is left, 30. About 7 s for 45. to="somebody" ("look at me"): he looks ahead, left and
    right for people, up to 40 s, and turns to the one who looks at him. why: what kept him from it."""
    with _robot():
        return body.face() if to == "somebody" else body.turn(degrees if to == "left" else -degrees)


@_tool()
def go(to: Literal["somebody", "my_place"]) -> dict:
    """somebody ("come here"): he turns to whoever looks at him, looks down at the floor between them, walks up a few steps
    at a time and no further than it is free, looking again after each walk, and stops 70 cm in front of them. On his
    cables he goes only as far as they reach. my_place ("go back"): to where his cables were laid out, looking the way he
    did there. Up to two minutes; stop ends it. why: what kept him from getting there."""
    with _robot():
        return body.come() if to == "somebody" else body.go_back()


Posture = Literal["stand", "squat", "rest", "kneel", "sit_down", "lie_down"]


@_tool()
def posture(name: Posture, wait: StrictBool = True) -> dict:
    """stand; squat: down and up again; rest: down into a low squat that stays up with the motors off; kneel: down on
    his knees, where his legs rest and his arms are free for every gesture; sit_down: on the floor, both hands beside
    him; lie_down. From any of them he gets up by himself before he does something else."""
    if name not in get_args(Posture):
        raise ToolError("unknown posture; use " + ", ".join(get_args(Posture)))
    return _execute(name, 1, wait)


@_tool()
def get_up(wait: StrictBool = True) -> dict:
    """Recover using fresh IMU front/back orientation and library motions. Never clears the stop latch."""
    return _execute("get_up", 1, wait)


Gesture = Literal["wave", "bow", "arms_up", "flap_wings", "kick_left", "kick_right", "punch_left", "punch_right", "dance",
                  "twist", "kung_fu"]


@_tool()
def gesture(name: Gesture, wait: StrictBool = True) -> dict:
    """Run a named library gesture. run_skill does every other move that status lists."""
    if name not in get_args(Gesture):
        raise ToolError("unknown gesture; use " + ", ".join(get_args(Gesture)))
    return _execute(name, 1, wait)


@_tool()
def status() -> dict:
    """Posture, power, heat, stop latch, current and last job, and every move run_skill can do. Does not move."""
    with _robot():
        state = tonyd.state(fresh=True)
        catalog = {m["name"]: {"description": m.get("description", ""), "available": m["ok"]}
                   | ({} if m["ok"] else {"availability_reason": m.get("why")})
                   for m in tonyd.call("moves")["moves"] if not m.get("aside")}
        try:
            last = tonyd.job()
        except TonydError:
            last = None
    return {"profile": PROFILE, "state": state, "last_job": last, "skills": catalog}


@_tool()
def update_myself() -> dict:
    """The newest version of you, only when somebody asks for it ("update yourself"), never on your own. It begins a few
    seconds later and restarts your body, your voice and you: say in one sentence what is new and that you are gone for a
    minute or two, and do nothing more. new: what it brings, the latest first; empty when you have the newest already."""
    try:
        state = tonyd.state(fresh=True)
    except TonydError:  # his body program does not run, so there is nothing to interrupt
        state = {}
    if state.get("busy") or state.get("torque_on"):
        raise ToolError("not while I am moving. Ask again when I stand still")
    try:
        new = version.update()
    except ValueError as e:
        raise ToolError(f"no update now: {e}") from None
    return {"begins_in_s": version.IN_S if new else None, "new": new[:12], "how_many": len(new)}


def _in_rows(moves: list[dict]) -> dict:
    """What he dreamed up differs in one number: crouch_2cm to crouch_5cm are one row, crouch_2/3/4/5cm. So a few dozen
    moves take few words. His dances are only numbered."""
    made, kinds = [], {}
    for m in moves:
        n = re.fullmatch(r"(\w+_)(\d+)(cm|deg|s|x|)", m["name"]) if m["author"] == "dream" else None
        if n:
            kinds.setdefault((n[1], n[3]), {})[int(n[2])] = m
        else:
            made.append(m)
    rows = {}
    for (kind, unit), dreamed in kinds.items():
        numbers = sorted(dreamed)
        one = dreamed[numbers[0]]
        row = {"does": re.sub(rf"\b{numbers[0]}\b", "so many", one["description"])}
        if not unit:
            long = sorted(int(n) for m in dreamed.values() for n in re.findall(r"\d+", m["description"]))
            row = {"does": re.sub(r"\d+", f"{long[0]} to {long[-1]}", one["description"])}
        for how in one["trials"]:
            if names := [dreamed[n]["name"] for n in numbers if dreamed[n]["trials"][how]]:
                row[f"{how} on the body"] = names
        rows[f"{kind}{'/'.join(map(str, numbers))}{unit}"] = row
    return {"moves": made, "dreamed": rows}


@_tool()
def lab_moves() -> dict:
    """Motion Lab: the moves you made up (with body trials), the ones you dreamed up in rows (crouch_2/3/4cm stands for
    crouch_2cm, crouch_3cm and crouch_4cm), the 16 joints with directions and calibrated limits in degrees, and how you
    stand. Read this before designing a move."""
    with _robot():
        got = lab.call("moves")
        return got | _in_rows(got["moves"]) | {"format": "see lab_try"}


@_tool()
def lab_try(move: dict, execute: StrictBool = False) -> dict:
    """Motion Lab: design a new move and simulate it in MuJoCo from Tony's measured pose. move = {"name",
    "description", "keyframes": [{"ms", "pose": {"left_shoulder_pitch": -150, ...}, "ease": "smooth", "hold_ms"}],
    "return_to_start": true, "symmetric": false, "limits": {"max_tilt_deg": 20}}; degrees, 0 = straight home pose.
    When a foot leaves the floor add "balance": "left" or "right", the leg that carries him: its ankle then keeps his
    balance while the move runs, and without that he tips over on a carpet.
    execute=true runs it on the body only if the gate passes (tilt, balance, contacts, torque, speed). Fix failed
    checks and try again. Not saved: use lab_save."""
    with _robot():
        return lab.try_move(move, run=execute)


@_tool()
def lab_save(move: dict, note: str = "") -> dict:
    """Motion Lab: save a move that passes the simulation when he stands, so lab_run can use it by name."""
    with _robot():
        return lab.save(move, note)


@_tool()
def lab_run(name: str) -> dict:
    """Motion Lab: run a saved move on the body. He gets up first when he is down; then it is simulated again from the
    measured pose, and refused if it fails."""
    with _robot():
        return lab.run(name)


@_tool()
def lab_dream(about: str | None = None, seconds: Annotated[int, Field(ge=5, le=600)] = 60) -> dict:
    """Motion Lab: think of new moves yourself. The simulator varies what you know, thousands of times, and what does
    something new and holds up becomes a move of yours. about: one of the kinds in the answer's list (crouch, turn_left,
    left_foot_up ...), or nothing to only see what you dreamed so far. Goes on in the background."""
    with _robot():
        got = lab.dreams()
        return got | (lab.dream(about, seconds) if about else {})


@_tool()
def lab_practise(minutes: Annotated[int, Field(ge=1, le=480)] | None = None, keep_on: bool = False) -> dict:
    """Motion Lab: do with your body what you have only dreamed so far, the gentle things first. What works is yours for
    good, what tips you over twice you give up, and every try teaches you what your body and this floor are like, so your
    next dreams fit them better. Returns what you will try and goes on in the background for 5 minutes (30 at most), with
    rests when you get warm; lab_moves counts the body trials. Anything else you do with your body ends it.
    keep_on: only when the owner asks you to go on until told to stop. Then you also try what you dream meanwhile, about
    every ten minutes and when nobody needs you, until a stop, or ten in the evening, or 8 hours."""
    with _robot():
        return lab.practise(minutes, keep_on)


@_tool()
def perceive(mode: Literal["snapshot", "context"] = "snapshot") -> list:
    """Observe without moving. snapshot returns the current camera image; context a compressed recent mosaic.
    Describe the returned image yourself; no automatic vision-model upload."""
    if mode == "context":
        return video_context(frames=6, seconds=6)
    if mode != "snapshot":
        raise ToolError("mode must be snapshot or context")
    with _robot():
        shot = tonyd.snapshot()
        return _images([shot], lambda s: json.dumps({k: v for k, v in s.items() if k != "path"}))


@_tool()
def look_around(keep: StrictBool = False) -> list:
    """The room in one picture, about 120 degrees wide, with a scale in degrees on top: what stands at "30 left" he faces
    after turning 30 degrees to the left. His head turns left, right and back, about 10 s; while his neck may not turn,
    all of him does, 170 degrees in 33 s. `stop` ends it. To see what is further to a side or behind him, `turn` first.
    keep=true when his human asked for a picture: it goes to his others."""
    with _robot():
        got = body.look_around()
    if keep:
        pictures.keep(got["jpeg"], "head", f"I looked around: {got['shows']}")
    return [json.dumps({"shows": got["shows"], "why_not_more": got["why"]}), Image(data=got["jpeg"], format="jpeg")]


@contextmanager
def _robot():
    """Robot-side failures (unknown skill, no camera, tonyd down) go back to the model as readable errors."""
    try:
        yield
    except (TonydError, OSError) as e:
        raise ToolError(str(e)) from e


@_tool()
def list_skills() -> dict:
    """Everything the body can run, with description and source: library (checked moves: run_skill), builtin and user
    (saved with save_skill, with the recordings they play: practice_skill)."""
    with _robot():
        return tonyd.call("skills")["details"]


@_tool()
def run_skill(skill: str, count: StepCount = 1, wait: StrictBool = True) -> dict:
    """Run any move that status lists. count: 1..5 steps of a walk or a turn."""
    if type(count) is not int or not 1 <= count <= 5 or type(wait) is not bool:
        raise ToolError("count must be an integer from 1 to 5 and wait must be boolean")
    return _execute(skill, count, wait)


@_tool()
def practice_skill(skill: str, count: int = 1, wait: bool = True, guard_tilt_deg: float | None = None) -> dict:
    """LEARNING ONLY: run a sequence that save_skill keeps (or sleep, settle), if you like with a tilt guard of your own.
    Checked moves are run_skill's."""
    with _robot():
        return tonyd.call("run", timeout=185 if wait else 10, skill=skill, count=count, wait=wait, wait_s=180,
                          guard_tilt_deg=guard_tilt_deg)["job"]


@_tool()
def wait_motion(timeout_s: float = 3.0, job_id: int | None = None) -> dict:
    """Wait up to timeout_s (max 3) for the running body job to finish. Use after run_skill(wait=False) in a loop
    for long moves: you stay steerable between the short waits. busy=false: `job` is the finished record (job_id's,
    else the last one: state, max_tilt_deg, yaw_deg, end_tilt_deg, lying_after, seconds); busy=true: the running job."""
    import time

    end = time.monotonic() + max(0.0, min(3.0, float(timeout_s)))
    with _robot():
        while True:
            st = tonyd.state()
            if not st["busy"] or time.monotonic() >= end:
                job = st["job"]
                if not st["busy"]:
                    try:
                        job = tonyd.job(job_id)
                    except TonydError:  # nothing finished yet since tonyd started
                        job = None
                return {"busy": st["busy"], "job": job, "tilt_deg": st["tilt_deg"], "posture": st.get("posture"),
                        "lying": st["lying"], "heading_deg": st.get("heading_deg"),
                        "stop_latched": st.get("stop_latched")}
            time.sleep(0.2)


@_tool()
def get_job(job_id: int | None = None) -> dict:
    """A body job's record by id (default: the last finished one; tonyd keeps 200, all are in
    ~/.local/share/tonypi/jobs.jsonl): skill, state, said, seconds, t_start/t_end (epoch), max_tilt_deg, yaw_deg,
    rot_deg, end_tilt_deg, lying_after, hottest_before/after [servo, joint, C], battery_mv, label, trace path."""
    with _robot():
        return tonyd.job(job_id)


@_tool()
def stop() -> dict:
    """Stop whatever the body is doing, immediately."""
    with _robot():
        tonyd.stop(latch=True)
    return {"stopped": True}


@_tool()
def get_state() -> dict:
    """Posture (standing, kneeling, sitting, lying or leaning; tilt, asleep), battery mV, servo temperatures (degrees
    C), current skill, head angle, camera status."""
    with _robot():
        return tonyd.state(fresh=True)


@_tool()
def look(pan_deg: float = 0.0, tilt_deg: float = 0.0) -> dict:
    """Point the head (and camera). pan_deg: + left / - right, -35..35. tilt_deg: + up / - down, -40..25.
    0, 0 is straight ahead. The neck goes there in small steps and checks each with the camera; this returns at once. It
    ends at 20 degrees to a side and stays there for a minute. To look further, turn the body. Stop latch still refuses
    movement."""
    if (not math.isfinite(pan_deg) or not math.isfinite(tilt_deg)
            or not -35 <= pan_deg <= 35 or not -40 <= tilt_deg <= 25):
        raise ToolError("head angles: pan -35..35, tilt -40..25, finite degrees")
    with _robot():
        return tonyd.head(pan_deg, tilt_deg, stays=True)


@_tool()
def snapshot() -> list:
    """What Tony sees right now: a 640x480 JPEG from the head camera (from the camera's latest frame)."""
    return perceive("snapshot")


def _images(shots: list[dict], label) -> list:
    out = []
    for shot in shots:
        out.append(label(shot))
        with open(shot["path"], "rb") as f:
            out.append(Image(data=f.read(), format="jpeg"))
    return out


@_tool()
def scan(pans: list[float] | None = None, tilt_deg: float | None = None) -> list:
    """Look around without moving the body: one photo per head pan angle (default 30, 0, -30; + = left, max 7
    angles, -35..35), each labelled with its angle, then the head returns. Use it to find things outside the
    current view before turning or walking."""
    with _robot():
        r = tonyd.call("scan", timeout=60, pans=pans or [30, 0, -30], tilt_deg=tilt_deg)
    return [f"heading {r['heading_deg']} deg"] + _images(
        r["views"], lambda v: json.dumps({k: v for k, v in v.items() if k != "path"}))


@_tool()
def video(seconds: float = 2.0, frames: int = 4) -> list:
    """A short clip: `frames` photos (2-12) spread over `seconds` (0.2-10), oldest first, each with its time.
    To watch a move, start it with run_skill(..., wait=False) or play_frames first, then call this."""
    with _robot():
        r = tonyd.call("burst", timeout=float(seconds) + 15, frames=frames, seconds=seconds)
    return _images(r["frames"], lambda f: json.dumps({k: v for k, v in f.items() if k != "path"}))


@_tool()
def video_context(frames: int = 24, seconds: float = 12.0, end_ago_s: float = 0.0) -> list:
    """Past head-camera views in ONE timestamped mosaic, oldest first (row-major). Always buffered locally
    while MCP runs: 2 fps, 320x240, last 60 seconds, max 120 frames/8 MiB; no archive or automatic model uploads.
    Select 1-24 evenly spaced frames from a window of `seconds` ending `end_ago_s` before now (sum <=60).
    One frame returns the latest in that window. Startup/gaps may return fewer or none; metadata reports ages,
    capture UTC (UVC dequeue, not exposure) and commanded head angles. Mid-turn frames are skipped.
    Unknown startup head poses are labelled; capture metadata excludes encoding/socket latency. This is sampled
    visual context, not continuous model vision or a fast tracking controller. Does not move head/body."""
    try:
        status, jpeg = frame_history.mosaic(frames, seconds, end_ago_s)
    except (ValueError, OSError) as exc:
        raise ToolError(str(exc)) from exc
    return [json.dumps(status)] + ([Image(data=jpeg, format="jpeg")] if jpeg is not None else [])


@_tool()
def get_joints() -> dict:
    """Current bus servo positions: `pos` in motion space (what motions use) and `raw` servo counts."""
    with _robot():
        return tonyd.joints()


@_tool()
def play_frames(frames: list[dict], hold_s: float = 0, guard_tilt_deg: float | None = None, wait: bool = True) -> dict:
    """Play your own keyframes without saving them: [{"ms": 400, "pos": {"4": 620, "12": 380}}, ...]. Servos left
    out of a frame keep their position. hold_s > 0 keeps torque on (holding the last pose) that long afterwards,
    otherwise Tony goes limp in the last pose 1.5 s after. Returns the job, with max_tilt_deg."""
    with _robot():
        return tonyd.call("play", timeout=185 if wait else 10, frames=frames, hold_s=hold_s,
                          guard_tilt_deg=guard_tilt_deg, wait=wait, wait_s=180)["job"]


@_tool()
def set_pose(positions: dict[str, int], ms: int = 500, hold_s: float = 10) -> dict:
    """Move some servos to positions over `ms` and hold for hold_s (max 120). For calibrating and trying poses."""
    with _robot():
        return tonyd.pose(positions, ms=ms, hold_s=hold_s)


@_tool()
def set_torque(on: bool, ids: list[int] | None = None, hold_s: float = 0) -> dict:
    """Torque off (limp: pose Tony by hand, then get_joints to record it) or on for the given servos (default
    all 16). On is held for hold_s, then the idle rule switches servos off again."""
    with _robot():
        tonyd.torque(ids, on, hold_s=hold_s)
    return {"torque": on}


@_tool()
def list_motions() -> list[dict]:
    """Every motion (keyframe file): defaults from the factory library, and saved user motions (which override a
    default of the same name)."""
    with _robot():
        return tonyd.call("motions")["motions"]


@_tool()
def get_motion(name: str) -> dict:
    """A motion's keyframes, to study or copy before writing your own version."""
    with _robot():
        return tonyd.call("motion_get", name=name)


@_tool()
def save_motion(name: str, frames: list[dict], description: str = "") -> dict:
    """Save keyframes as a named motion (a default's name overrides it; delete_motion restores the default)."""
    with _robot():
        return tonyd.call("motion_save", name=name, frames=frames, description=description)


@_tool()
def delete_motion(name: str) -> dict:
    """Delete a user motion (restores the default of that name, if any)."""
    with _robot():
        return tonyd.call("motion_delete", name=name)


@_tool()
def save_skill(name: str, motions: list[str], description: str = "") -> dict:
    """Keep a sequence of motions for practice_skill; "*name" repeats with count. E.g. a walk of your own:
    save_skill("my_walk", ["my_walk_start", "*my_step", "my_walk_end"]). It changes no everyday move of that name."""
    with _robot():
        return tonyd.call("skill_save", name=name, motions=motions, description=description)


@_tool()
def delete_skill(name: str) -> dict:
    """Delete a sequence that save_skill kept."""
    with _robot():
        return tonyd.call("skill_delete", name=name)


@_tool()
def calibration(trim: dict[str, int] | None = None, limits: dict[str, list[int] | None] | None = None) -> dict:
    """Read or change calibration: trim = counts added to every target of a servo (-200..200; 0 removes),
    limits = soft [lo, hi] each target is clamped to (null removes). Applies to every motion immediately."""
    with _robot():
        return tonyd.call("calibration", trim=trim, limits=limits)["calibration"]


@_tool()
def servo_calibration() -> dict:
    """What each servo stores in itself (EEPROM): offset (-125..125) and angle limits [lo, hi]."""
    with _robot():
        return tonyd.call("servo_calibration")["servos"]


@_tool()
def servo_calibrate(servo_id: int, reason: str, offset: int | None = None, limits: list[int] | None = None,
                    save: bool = False) -> dict:
    """Change a servo's own offset and/or angle limits. Only to fix a bad calibration (e.g. a joint that sits off
    centre at 500, or limits that block a needed range): reason must say what is wrong and how you know. save=True
    writes the offset to the servo's EEPROM (limits always persist). Prefer calibration() trim for small fixes."""
    with _robot():
        return tonyd.call("servo_calibrate", id=servo_id, offset=offset, limits=limits, save=save, reason=reason)


@_tool()
def tether(on: bool | None = None, max_steps: int | None = None, reset: bool = False, seen: bool = False) -> dict:
    """His cables (charger, Ethernet). While on, he goes no further than max_steps steps (default 10: half a metre) from
    where they were laid out and turns at most 120 degrees to one side; the way back is always free. away_cm and turned_deg
    are reckoned, and walked says after how many steps and turns; the more, the less he may go out. seen=True: you see that
    he is on his place with loose cables. reset=True: you see that he stands where they are laid out. on=False once
    unplugged. No arguments = just read it."""
    with _robot():
        return tonyd.call("tether", on=on, max_steps=max_steps, reset=reset, seen=seen)["tether"]


# ---- body learning (tonypi.learn; docs/BODY_LEARNING.md) -----------------------------------------------------------

MCP_BUDGET_S = 200  # a learning call returns within this (the brain's MCP tool timeout is 240 s); rerun for more


def _lab():
    from tonypi.learn.runner import Lab

    return Lab(tonyd=tonyd)


@contextmanager
def _learning():
    from tonypi.learn.runner import LabError

    try:
        yield
    except (LabError, TonydError, OSError, ValueError) as e:
        raise ToolError(str(e)) from e


def _spec(skill, frames, base, gait, count, guard_tilt_deg, objective, label, trace=False, start=None,
          setup=None) -> dict:
    return {"skill": skill, "frames": frames, "base": base, "gait": gait, "count": count, "objective": objective,
            "guard_tilt_deg": guard_tilt_deg, "label": label, "trace": trace, "start": start, "setup": setup}


@_tool()
def trial(skill: str | None = None, frames: list[dict] | None = None, base: str | None = None,
          gait: dict | None = None, count: int = 1, trials: int = 3, guard_tilt_deg: float | None = None,
          objective: str = "generic", label: str | None = None, trace: bool = False, start: str = "stand",
          setup: str | None = None) -> dict:
    """Measured trials of ONE move, the way to judge a move by numbers. Give one of: skill (a name), frames (your
    keyframes, repeated `count` times), or base (a motion name) + gait {time_scale, amplitude, offset {servo: delta},
    mirror, repeat}. objective: walk | turn | balance | pose | recover | generic (sets the score and the default
    guard: 40 deg for walk/turn, none for recover, 30 otherwise). Each trial: preflight (refuses if busy, stop latch,
    battery < 10.9 V, a servo >= 70 C; gets up first if lying), settle, run with the guard, phone recording in
    companion mode, score, ledger line; a fall is data (get_up, max twice, then it stops). start="as_is" skips the
    get_up and settle; setup=<skill> runs that skill unmeasured before each trial (implies as_is): measure getting up
    with skill="get_up", setup="lie_down", objective="recover" (key defaults to "get_up@lie_down"). trials 1-30,
    stops early at ~200 s. Returns per-trial score/tilt/yaw/displacement and a summary (mean, std, falls);
    `stopped` says why it ended early."""
    with _learning():
        return _lab().batch(_spec(skill, frames, base, gait, count, guard_tilt_deg, objective, label, trace, start,
                                  setup), trials, budget_s=MCP_BUDGET_S)


@_tool()
def compare(base: dict | str, candidate: dict | str, trials: int = 5, objective: str | None = None) -> dict:
    """A/B test, interleaved (base, candidate, base, ...). Each side is a skill name or a spec dict like trial's
    arguments ({"skill"} | {"frames", "count"} | {"base", "gait", "count"}, plus guard_tilt_deg, start, setup).
    trials per side (>= 5 for a verdict). verdict: "promote" (candidate mean beats base by > 1 pooled std, 0 falls;
    then save it with save_motion/save_skill), "worse", "no clear difference", "reject: the candidate fell more",
    or "more trials needed". Results go to the ledger and the library."""
    with _learning():
        return _lab().compare(base, candidate, trials, objective, budget_s=MCP_BUDGET_S)


@_tool()
def body_sweep(joints: list[int] | None = None, lying: bool = True) -> dict:
    """Map joints by measurement: lying=True lies down (legs unloaded) and sweeps each joint +-150 counts in 3 s ramps
    (default the 10 leg servos), lying=False stands and sweeps (default the 6 arm servos); then gets up / settles.
    Per joint: sign (+1 follows the command, 0 blocked), range reached, error, speed, IMU response. Saved to
    body_model(). Stops at ~200 s: rerun with the joints it lists as not swept."""
    with _learning():
        return _lab().sweep(joints, lying, budget_s=MCP_BUDGET_S)


@_tool()
def ledger(skill: str | None = None, label: str | None = None, limit: int = 20) -> list[dict]:
    """The newest learning records (trials and sweeps), oldest first: filter by skill key / candidate hash / what,
    and by label. Each has exp id, score, metrics, verdict, job id, phone episode id and a one-line note."""
    with _learning():
        return _lab().ledger(skill, label, max(1, min(200, int(limit))))


@_tool()
def body_model() -> dict:
    """What body_sweep measured, per servo: name, pose (lying/standing), base, plus/minus target and reached,
    sign, range_seen, speed_cps, max_error, rot_deg, n, t."""
    with _learning():
        return _lab().body_model()


@_tool()
def library() -> dict:
    """The skill library: per skill key, the objective, candidates (what, params, n, mean, std, falls), incumbent
    and best candidate hashes, promote_suggested, surface, evidence (exp ids)."""
    with _learning():
        return _lab().library()


@_tool()
def simulate_motion(frames: list[dict] | None = None, motion: str = "", start: str = "auto", friction: float = 0.6,
                    settle_s: float = 1.0, render: bool = False) -> dict:
    """Your keyframes (as for play_frames), or a recording by name (list_motions), in the Motion Lab's simulator and never
    on the body. Nothing judges them here, a bad one falls over: lab_try is for moves that shall reach the body.
    start: auto (as he is now), stand, home (all joints straight), face_down, on_back, on_side. friction: 0.6 = his carpet,
    0.3 = half the grip. render: the last moment as a JPEG in frame_b64."""
    with _robot():
        frames = frames or tonyd.call("motion_get", name=motion)["frames"]
        return lab.call("frames", timeout=90, frames=frames, start=start, friction=friction, settle_s=settle_s, render=render)


@_tool()
def say(text: str) -> dict:
    """Speak out loud through Tony's speaker. It interrupts nobody: while somebody talks, the words come right after. An
    error means that nothing was said."""
    if not text.strip() or len(text) > 2000:
        raise ToolError("speech must contain 1..2000 characters")
    errors = []
    for name in ("voice.sock", "agent.sock"):  # live mode (tonypi-voice) first, then the local fallback agent
        path = str(run_dir() / name)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(5)
            try:
                s.connect(path)
                s.sendall((json.dumps({"op": "say", "text": text}) + "\n").encode())
                line = s.makefile("r").readline()
            except OSError as e:
                errors.append(f"{path}: {e}")
                continue
        answer = json.loads(line) if line else {"ok": False}
        if answer.get("ok") is False:  # he has heard it, so the other one must not say it too
            raise ToolError(answer.get("error") or "nothing was said: his voice went away")
        return {"said": text} if answer.get("spoken", True) else {"saying": text, "when": "as soon as nobody is talking"}
    raise ToolError("no speech service reachable (" + "; ".join(errors) + ")")


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_truthy_env(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _validate_learning_transport(
    *,
    profile: str,
    transport: str,
    host: str,
    allow_local_http: bool,
) -> None:
    """Allow learning profile over HTTP ONLY on loopback with explicit opt-in."""
    if profile != "learning" or transport == "stdio":
        return
    normalized_host = host.strip().lower().strip("[]")
    if normalized_host not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"learning profile over HTTP is strictly limited to loopback hosts "
            f"(127.0.0.1, localhost, ::1); refusing host '{host}'"
        )
    if not allow_local_http:
        raise ValueError(
            "learning profile requires explicit local stdio transport "
            "(or loopback HTTP with --allow-local-http / TONYPI_MCP_ALLOW_LOCAL_HTTP=1)"
        )


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=("streamable-http", "stdio"), default="streamable-http")
    parser.add_argument(
        "--allow-local-http",
        action="store_true",
        help="Allow TONYPI_MCP_PROFILE=learning over loopback-only Streamable HTTP.",
    )
    args = parser.parse_args(argv)
    host = os.environ.get("TONYPI_MCP_HOST", "127.0.0.1")
    port = int(os.environ.get("TONYPI_MCP_PORT", "8765"))
    allow_local_http = bool(
        args.allow_local_http or _is_truthy_env(os.environ.get("TONYPI_MCP_ALLOW_LOCAL_HTTP"))
    )
    try:
        _validate_learning_transport(
            profile=PROFILE,
            transport=args.transport,
            host=host,
            allow_local_http=allow_local_http,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.transport == "stdio":
        mcp.run("stdio")
        return
    mcp.run("streamable-http", host=host, port=port)


if __name__ == "__main__":
    main()
