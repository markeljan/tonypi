"""The deep brain: one persistent Codex thread ("L") on the owner's ChatGPT plan, with a shell, file edits, web search,
image viewing, subagents, the robot MCP (tonypi-mcp) and the phone MCP.

Who talks to it depends on the voice in use (start_voice takes the first of tonypi.mind.models' "voice" routes that
answers):
- A voice with its own head (talk.py: the ElevenLabs Teddy, Gemini Live) talks, moves and remembers by itself and hands
  L only what needs thinking, with its `think` tool; L's [FINAL] message is spoken in the same voice.
- GPT-Live has no tools of its own: Codex turns every spoken request into a turn, or a steer of the running turn, on L
  (clientManagedHandoffs: false) and forwards L's [FINAL] messages to it to speak and its [COMMENTARY]/reasoning as
  quiet context (codexResponseHandoffMode "bemTags"). What GPT-Live or Codex drops is bridged here.
L's developer instructions carry a snapshot of the memory; L is rotated to a fresh thread when it gets old or its
context large.

The voice service adds what Codex can't: tony_* dynamic tools (speak now, background worker threads with optional
native goals, switch to the local agent, restart its own voice), autonomy sessions on Tony's goals when nobody talks
to him (the host side of tonypi.voice.autonomy) and the reflexes (stop -> tonyd stop + latch, without any model).
Docs: docs/MIND.md, docs/BRAIN.md.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import difflib
import hashlib
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from tonypi.brain import live_dir
from tonypi.companion.attention import STOP_WORDS
from tonypi.core import bus
from tonypi.core.files import keep, kept
from tonypi.mind import models, soul
from tonypi.mind.loop import describe
from tonypi.mind.memory import memory, remember_event, working_memory
from tonypi.voice import eleven
from tonypi.voice.audio import NEVER
from tonypi.voice.codex import VOICE, Codex
from tonypi.voice.talk import NUMBERS, OFFER, Talk, clock, part_of

log = logging.getLogger("tonypi.voice.live")

PROMPTS = Path(__file__).parent / "prompts"
REPO = "/home/pi/tonypi"


def _codex_route(job: str) -> models.Route:
    """What his Codex threads run on: the first Codex route for the job, even if the owner's own list has none."""
    return next(r for r in (*models.routes(job), *models.JOBS[job]) if r.via == "codex")


# Owner (2026-12-09): the flagship for most work, the most expensive model only when necessary. Picked in mind/models.py.
TIERS = {"sol": _codex_route("deep"), "astra": _codex_route("hard")}
DEEP = TIERS["sol"]  # L, autonomy and default workers; "astra" only when a task asks for it
AUTONOMY_EFFORT = "medium"
# Codex calls Fast mode "fast" in config and sends it as the priority service tier.
SERVICE_TIER = os.environ.get("TONYPI_LIVE_SERVICE_TIER", "fast")
MAX_WORKERS = 3
L_MAX_AGE_S = 20 * 3600  # rotate L to a new thread when older than this ...
L_MAX_INPUT_TOKENS = 90_000  # ... or when its last request sent more input tokens than this
STUCK_S = 30  # a turn without a sign of life for this long is stuck ...
STUCK_TOOL_S = 300  # ... unless one of its tools is at work: tests or a long walk say nothing until they are done
THOUGHTS = ("reasoning", "agentMessage", "userMessage", "plan")  # what is in a turn and is not a tool
THINK_S = 180  # so long another mind may take while Codex is out of reach, with the web and his own tools
IDLE_END_S = 60  # an autonomy session or goal worker with no turn for this long has finished
BRIDGE_QUIET_S = 2.0  # bridge an undelegated request after this much user silence
BRIDGE_AFTER_L_TURN_S = 3.0  # ... but not if an L turn started this recently (it has the request)
BRIDGE_ADDRESSED_S = 60.0  # ... and (no engine verdict) only if it names Tony or follows an exchange this recently
NOTICE_MIN_GAP_S = 10.0  # the senses' notices start a turn at most this often (the engine rate-limits them too)
DEDUPE_S = 20.0  # the same line (role + words) isn't logged twice within this window
DUPLICATE_DELEGATION_S = 10.0  # the same words delegated again this soon after one Codex took: not bridged
# Robot MCP tools that move the body: hidden from autonomy sessions when the body gates fail.
BODY_TOOLS = ["move", "turn", "go", "posture", "get_up", "gesture", "say", "run_skill", "play_frames", "set_pose",
              "set_torque", "trial", "compare", "body_sweep", "servo_calibrate", "calibration", "look", "look_around", "scan",
              "video", "lab_try", "lab_save", "lab_run", "lab_practise", "update_myself"]
# After a stop, autonomy keeps the body still for a while unless the owner asks for a move (Autonomy.on_stop): an
# utterance that names a move and has no negation / stillness word and isn't a question about the past.
MOVE_WORDS = re.compile(r"\b(walk|wave|turn (?:to the )?(?:left|right)|turn around|step|move|stand up|get up|sit"
                        r"|dance|kick|bow|squat|lie down|march|forward|backward|raise|lift)\b", re.I)
NOT_A_MOVE = re.compile(r"\b(don'?t|do not|doesn'?t|no|not|never|stop|stay|still|quiet|wait|freeze|halt|hold on"
                        r"|enough)\b|^\W*(?:hey )?(?:tony\W+)?(?:what|why|when|where|who|which|did|have|has|were|was"
                        r"|how (?:did|was|were|is|are|far|long|many|much))\b", re.I)
SAY_ANSWER_S = 4  # whoever asks him to say something hears by then how it went (the MCP server waits 5 s)
START_S = {"eleven": 6, "gemini": 6, "codex": 15}  # a voice that is not there by then is not coming
GPT_LIVE_REPLAY = {"lead": 25, "speed": 1.5}  # its first moments of audio can go unheard, and 2x was too fast for it


def live_prompt() -> str:
    """GPT-Live's prompt; the only text kept verbatim through its context replacement."""
    return _text("live_voice.md")


def _text(name: str) -> str:
    return (PROMPTS / name).read_text().strip()


def _instructions(name: str, know: str | None) -> str:
    """What one of his Codex threads is told: who he is, its part, and what he knows now."""
    return "\n\n".join((soul.soul(), _text(name), *([f"# What you know now\n\n{know}"] if know else [])))


def _mark_preempt(t: float) -> None:
    from tonypi.brain import mark_preempt

    mark_preempt(t)


def _brain_store():
    from tonypi.brain import store

    return store


def _mem(fn: str, *a, **kw):
    """tonypi.brain.store.<fn>(...): memory, journal and goals must never break the voice, so errors are logged."""
    try:
        return getattr(_brain_store(), fn)(*a, **kw)
    except Exception as e:
        log.warning("brain store %s failed: %s", fn, e)
        return None


def _learned(lesson: str) -> None:
    try:
        memory().note(lesson, "lesson", "self", source="felt")
    except Exception:
        log.exception("a lesson was not kept: %s", lesson)


def _fn(name: str, description: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "name": name, "description": description,
            "inputSchema": {"type": "object", "properties": props, "required": required, "additionalProperties": False}}


DYNAMIC_TOOLS = [
    _fn("tony_speak_now", "Make Tony say something aloud now, before your turn ends: a short progress update the user "
        "should hear during long work, or a warning. One or two short spoken sentences. Not for the final answer (that "
        "is your [FINAL] message).", {"text": {"type": "string"}}, ["text"]),
    _fn("tony_start_task", "Start a background Codex worker for independent work longer than ~20 s (code changes, "
        "tests, research, trial batches, gait tuning). Returns a task id at once; the result is spoken to the user "
        "once and put into this thread when it finishes (don't repeat it). The brief must be self-contained. With "
        "`goal` the worker keeps working toward its measurable success criteria across turns, with no per-task "
        "token budget.",
        {"title": {"type": "string", "description": "3-6 words, spoken to the user"},
         "brief": {"type": "string", "description": "Self-contained: goal, the user's exact words, constraints, "
                   "decisions made, files, how to verify, what to report"},
         "uses_body": {"type": "boolean", "description": "true if the worker will move the robot or use the head "
                       "camera; then you must not move the body yourself until it finishes"},
         "goal": {"type": "string", "description": "measurable success criteria; makes the worker persist until met"},
         "goal_id": {"type": "string", "description": "the ledger goal this serves (e.g. g3), if any"},
         "tier": {"type": "string", "enum": ["sol", "astra"], "description": "model: sol (default) or astra for hard "
                  "reasoning/code"},
         "full_context": {"type": "boolean", "description": "fork this thread (whole conversation) instead of brief + "
                          "recent transcript; expensive"},
         "effort": {"type": "string", "enum": ["low", "medium", "high", "xhigh"]}},
        ["title", "brief", "uses_body"]),
    _fn("tony_tasks", "List background tasks (id, title, status, age, result if done) and the autonomy session.", {}, []),
    _fn("tony_steer_task", "Send a correction or new detail to a running background task.",
        {"task_id": {"type": "string"}, "text": {"type": "string"}}, ["task_id", "text"]),
    _fn("tony_cancel_task", "Interrupt a running background task (task_id='all' for every task). Returns the "
        "confirmed status.", {"task_id": {"type": "string"}}, ["task_id"]),
    _fn("tony_switch_brain", "Switch Tony to the offline local agent (LFM3 on the Pi; it stops this voice service). "
        "The voice service announces it and switches; reply only with a [COMMENTARY] line afterwards.",
        {"name": {"type": "string", "enum": ["local"]}}, ["name"]),
    _fn("tony_restart_voice", "Restart Tony's voice service (which also runs this Codex app-server) to load changed "
        "voice code, prompts or Codex config. Commit first. It runs checks (imports, voice tests) and restarts after "
        "your current turn ends; this thread is resumed (or replaced if Tony's tools changed).",
        {"reason": {"type": "string"},
         "force": {"type": "boolean", "description": "restart even though background tasks are running (they are lost)"}},
        ["reason"]),
]
TOOLS_HASH = hashlib.sha256(json.dumps(DYNAMIC_TOOLS, sort_keys=True).encode()).hexdigest()[:16]

WORKER_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["status", "spoken_sentence", "details", "lesson", "commits", "needs_voice_restart", "question"],
    "properties": {
        "status": {"type": "string", "enum": ["done", "partial", "failed", "blocked"]},
        "spoken_sentence": {"type": "string", "description": "one plain spoken sentence: outcome + key fact"},
        "details": {"type": "string", "description": "what changed (files, commits), how verified, what is left"},
        "lesson": {"type": ["string", "null"], "description": "one reusable lesson learned, or null"},
        "commits": {"type": "array", "items": {"type": "string"}},
        "needs_voice_restart": {"type": "boolean"},
        "question": {"type": ["string", "null"], "description": "only for a decision only the owner can make "
                     "(status blocked); never about setup, clearance or observers"},
    },
}


def parse_result(raw: str) -> dict | None:
    """A worker's final JSON (also when wrapped in prose or a code fence)."""
    for text in (raw, raw[raw.find("{"):raw.rfind("}") + 1]):
        try:
            res = json.loads(text)
        except ValueError:
            continue
        if isinstance(res, dict) and "status" in res:
            return res
    return None


class Conversation:
    """What was said (voice, typed, results), in the memory and on the event bus. The same line (role + words) within
    DEDUPE_S counts once (a bridge and its delegation)."""

    def __init__(self) -> None:
        self._seen: dict[tuple[str, str], float] = {}
        self.heard: int | None = None  # the last line of somebody else in the memory ...
        self.overheard: int | None = None  # ... if it was not said to him

    def add(self, role: str, text: str, source: str = "voice", to_me: bool = True) -> bool:
        """role: "user" or "assistant". to_me=False: overheard, said to somebody else."""
        text = " ".join((text or "").split())
        key, now = (role, " ".join(_words(text))), time.monotonic()
        if not text or now - self._seen.get(key, -1e9) < DEDUPE_S:
            return False
        self._seen = {k: t for k, t in self._seen.items() if now - t < DEDUPE_S} | {key: now}
        kind = "said" if role == "assistant" else "heard"
        event = remember_event(kind, text, None if to_me else {"to_me": False}, src=source)
        if kind == "heard":
            self.heard, self.overheard = event, None if to_me else event
        bus.publish(kind, {"text": text, "via": source, **({} if to_me else {"to_me": False})}, src="voice")
        return True

    def was_to_me(self) -> None:
        """He has answered the last line that he heard."""
        if self.overheard:
            with contextlib.suppress(sqlite3.Error, OSError):
                memory().was_to_me(self.overheard)
            self.overheard = None

    def was_to_others(self) -> None:
        """The last line that he heard was said to somebody else."""
        if self.heard and not self.overheard:
            with contextlib.suppress(sqlite3.Error, OSError):
                memory().was_to_me(self.heard, False)
            self.overheard = self.heard

    def tail(self, n: int) -> list[dict]:
        """The last n lines, oldest first: {t, role, text}."""
        return [{"t": e["t_last"], "role": "assistant" if e["kind"] == "said" else "user", "text": e["text"]}
                for e in memory().events(("heard", "said"), n=n)]


# Requests that did not come through his own microphone (voice.sock "text" op), and how they are introduced.
SOURCES = {
    "typed": "written to you in the app, not spoken",
    "phone_app": "written to you in the phone app, not spoken",
    "phone_mic": "heard by your phone on its stand, not by your own ears; expect recognition mistakes",
    "local_asr": "heard by your own ears, but without the voice service: expect recognition mistakes",
}
# A companion phone and Tony's own mic often hear the same words: a phone_mic request is dropped if Tony's mic heard
# user speech from PHONE_ECHO_S before it arrived until PHONE_WAIT_S after (by then GPT-Live has its own copy).
PHONE_ECHO_S, PHONE_WAIT_S = 8.0, 2.5
# ... and dropped as Tony's own voice (the phone hears his speaker; his mic is muted while he talks) when it arrives
# while he talks or PHONE_SELF_TAIL_S after, or matches a line he said in the last PHONE_SELF_RECENT_S.
PHONE_SELF_TAIL_S, PHONE_SELF_RECENT_S = 3.0, 20.0


OWN_WORDS_S = 3.0  # his own words may still be made out by his ears this long after he has said them
LOGIN_S, RENEW_S = 600, 3600  # so often he looks whether ChatGPT still lets him in, and at most so often he renews it
RENEW = Path(__file__).parents[3] / "tools/share_chatgpt_login.py"
SHUT_OUT = "ChatGPT does not accept your sign-in any more, and you could not renew it: only your human can sign you in again"


def sign_in() -> str:
    """The token on the disk with which he is signed in to ChatGPT."""
    try:
        return json.loads((models.codex_home() / "auth.json").read_text())["tokens"]["access_token"]
    except (OSError, ValueError, KeyError, TypeError):
        return ""


def _words(text: str) -> list[str]:
    """Lowercase words without the wake word, for echo matching."""
    return [w for w in re.findall(r"[a-z0-9']+", (text or "").lower()) if w not in ("teddy", "tony", "hey", "toni")]


def aloud(text: str) -> str:
    """As it can be said: without the marks of a printed page. Of a link its words, of an address only whose it is, and
    nothing of those that come after the sentence as its source."""
    link = r"\[([^\]]*)\]\((?:[^()\s]|\([^()\s]*\))*\)"
    text = re.sub(rf"(?<=[.!?:])(?:[\s,;]*\(?{link}\)?)+[.,;]?|\s+\(https?://[^\s)]+\)", "", text)
    text = re.sub(link, r"\1", text)
    text = re.sub(r"https?://(?:www\.)?([\w.-]*\w)(?:/\S*?)?(?=[.,;:!?)]*(?:\s|$))", r"\1", text)
    text = re.sub(r"(?m)^\s*(?:#+|[-*•])\s+", "", text)
    text = re.sub(r"`+|(?<!\w)[*_]+(?=\S)|(?<=\S)[*_]+(?!\w)", "", text)
    return re.sub(r"(?<=\w)_(?=\w)", " ", text).strip()  # turn_left


class LiveBrain(Codex):
    """One for the whole life of the voice service. The app-server under it can come and go."""

    def __init__(self, hub) -> None:
        super().__init__(hub)
        self.convo = Conversation()
        self.talk: Talk | None = None  # the conversation, while the voice is one with a head of its own
        self.fallen = False  # and not up again yet
        self.wake_reason = ""
        self.brain_up = asyncio.Event()  # L is there
        self.last_typed_t = NEVER  # last typed / phone / local-ASR request, or a thought of the voice's
        self.last_user_speech_t = NEVER  # his own mic: last user transcript piece
        self.last_input_t = time.monotonic()  # last request from anyone (a fresh start counts: no instant autonomy)
        self.login = ""  # what the app-server has read
        self._account: eleven.Account | None = None
        self._mouth = asyncio.Lock()  # one exact sentence at a time
        self.last_lines: collections.deque[str] = collections.deque(maxlen=3)  # what he said last
        self.renewed_t, self.asked_to_sign_in = NEVER, False  # his sign-in with ChatGPT (`watch_login`)
        self._new_life()

    def _new_life(self) -> None:
        """What belongs to one run of the app-server."""
        self.state_path = live_dir() / "state.json"
        self.brain_up.clear()
        self.l_turn: str | None = None  # L's active turn id
        self.workers: dict[str, dict] = {}  # task id -> {thread, turn, title, status, started, uses_body, result, ...}
        self.by_thread: dict[str, str] = {}  # worker thread id -> task id
        self.last_message: dict[str, str] = {}  # thread id -> last agentMessage text
        self.thread_tokens: dict[str, int] = {}  # thread id -> total tokens (thread/tokenUsage/updated)
        self.restart_after_turn: str | None = None
        # Codex's own link to the live call (its "sideband") sometimes misses a delegation, or its turn stalls; our data
        # channel sees every delegation, so we bridge: hand the request to L ourselves and speak L's answer.
        self.codex_took = NEVER  # last time Codex reported a handoff_request
        self.bridged: dict[str, tuple[str, int]] = {}  # L turn id -> (delegation item id, voice_gen) we answer
        self.asked: dict[str, str] = {}  # L turn id -> what his human waits for, until it is answered
        self.l_turn_started = self.l_last_item = NEVER
        self.l_tools: set[str] = set()  # the tools at work in L's turn
        self.last_delegation: tuple[str, str] | None = None
        self.last_delegation_t = NEVER
        self.last_delegation_gen = 0  # the voice session it came from
        self.l_turn_owner = False  # L's turn serves the owner (spoken or typed request): its answer must be heard
        self._l_tokens_saved = 0
        self._utt = {"user": [], "assistant": []}
        self._frags: list[str] = []  # utterances GPT-Live may not have handed off yet
        self._frag_t = self._notice_t = NEVER
        self._frag_task: asyncio.Task | None = None
        self._frag_verdict = None  # the companion engine's addressee judgement of the latest fragment
        self.autonomy = None  # tonypi.voice.autonomy.Autonomy, started by start_autonomy()
        self.auto: dict | None = None  # the autonomy session: {thread, turn, goal_id, title, status, last, t0, ...}
        self.auto_tokens = 0  # tokens used by autonomy threads

    async def start_brain(self) -> None:
        self._new_life()
        self.login = sign_in()
        await super().start_brain()
        self.brain_up.set()

    async def watch_login(self) -> None:
        """ChatGPT may end his sign-in long before its time, on 2026-12-24 after two days of ten. Every turn of L fails then,
        and nobody knew. He renews it himself (the owner's yes of that day). If that does not help he says so once, L rests,
        and Claude gets the tasks without a detour."""
        while not self.closed.is_set():
            refused = await self._refused()
            if refused and time.monotonic() - self.renewed_t > RENEW_S:
                self.renewed_t = time.monotonic()
                await self._renew_login()
                refused = await self._refused()
            if refused:
                models.health.failed(DEEP, SHUT_OUT, rest_s=2 * LOGIN_S)
                if not self.asked_to_sign_in:
                    bus.publish("warn", {"kind": "sign-in", "text": "ChatGPT has ended my sign-in, and I could not renew it "
                                         "myself. Can you sign me in again? Until then Claude does my deep thinking."})
                self.asked_to_sign_in = True
            elif refused is False:
                self.asked_to_sign_in = False
                if self.shut_out:
                    models.health.bad.pop(DEEP, None)
            await asyncio.sleep(LOGIN_S)

    async def _refused(self) -> bool | None:
        """Does ChatGPT turn down his sign-in? None: nobody can tell just now."""
        if (login := sign_in()) != self.login:  # the app-server goes on with what it read before
            self.login = login
            with contextlib.suppress(Exception):  # it has read it, whatever it says then
                await self._rpc("account/read", {"refreshToken": True}, timeout=30)
        try:
            await self.rate_limits()  # costs nothing
            return False
        except Exception as e:
            log.warning("ChatGPT does not say how much of the plan is left: %s", str(e)[:200])
            return True if "401 Unauthorized" in str(e) else None

    async def _renew_login(self) -> None:
        p = await asyncio.create_subprocess_exec(sys.executable, str(RENEW), "--refused", stdout=asyncio.subprocess.PIPE,
                                                 stderr=asyncio.subprocess.STDOUT)
        try:
            said = (await asyncio.wait_for(p.communicate(), 150))[0].decode().strip()
            log.warning("ChatGPT refuses his sign-in. Renewing it: %s", said[-400:])
        except TimeoutError:
            log.warning("ChatGPT refuses his sign-in, and renewing it takes too long")
            p.kill()

    @property
    def shut_out(self) -> bool:
        return models.health.resting(DEEP) == SHUT_OUT

    # ---- his voice -------------------------------------------------------------------------------------------------

    @property
    def voice_on(self) -> bool:
        return not self.talk.over.is_set() if self.talk else self.gpt_live_on

    @property
    def voice_name(self) -> str:
        return str(self.talk.route) if self.talk else f"codex:{VOICE}" if self.gpt_live_on else ""

    @property
    def own_head(self) -> bool:
        """Does the voice he has, or would get now, talk and act by itself? GPT-Live only passes everything on to L."""
        if self.talk or self.gpt_live_on:
            return self.talk is not None
        r = models.pick("voice")
        return r is not None and r.via != "codex"

    async def start_voice(self) -> None:
        """The best voice that answers. One that failed lately is asked last: better late than mute."""
        why = []
        for r in sorted(models.routes("voice"), key=lambda r: bool(models.health.resting(r))):
            if lacks := models.missing(r.via):
                why.append(f"{r}: {lacks}")
                continue
            t0 = time.monotonic()
            try:
                async with asyncio.timeout(START_S[r.via]):
                    await (self._start_codex_voice(r) if r.via == "codex" else self._start_talk(r))
            except Exception as e:
                why.append(f"{r}: {e or type(e).__name__}")
                log.warning("no voice from %s", why[-1])
                models.health.failed(r, why[-1])
                await self._end_voice()
                continue
            models.health.ok(r, time.monotonic() - t0)
            self.voice_started_t = time.monotonic()
            log.info("%s is listening after %.1f s", r, time.monotonic() - t0)
            return
        raise ConnectionError("; ".join(why) or "no voice is set up")

    async def _start_codex_voice(self, r: models.Route) -> None:
        await self.brain_up.wait()  # it runs on L
        await self.start_gpt_live(r.model)

    async def _start_talk(self, r: models.Route) -> None:
        if r.via == "eleven":
            talk = eleven.ElevenTalk(self, r, self.account(r))
        else:
            from tonypi.voice.gemini_live import GeminiTalk

            talk = GeminiTalk(self, r)
        try:
            await talk.start(self.wake_reason)
        except BaseException:
            await talk.close()
            raise
        self.talk = talk

    async def stop_voice(self) -> None:
        # What wasn't replayed is gone with the session (else the next wake replays it). Dropped first: words heard while
        # it closes start a new hold, which must survive for the next session.
        self.audio.drop_hold()
        await self._end_voice()

    async def _end_voice(self) -> None:
        talk, self.talk = self.talk, None
        if talk:
            await talk.close()
        await self.stop_gpt_live()

    def replay(self) -> dict:
        """How the held microphone goes into the session that just started."""
        return self.talk.REPLAY if self.talk else GPT_LIVE_REPLAY

    def account(self, r: models.Route) -> eleven.Account:
        """His ElevenLabs workspace. The one agent there gets the model of `r`."""
        if self._account is None:
            self._account = eleven.Account(r)
        self._account.route = r
        return self._account

    async def get_ready(self) -> None:
        """Now and then while nobody talks: what makes the next start of the voice quicker, and what he is to say within a
        week. A voice that cannot be reached is found out now, not when somebody talks to him."""
        promised = [aloud(p["say"] or p["text"]) for p in memory().due(time.time() + 8 * 86400)] + NUMBERS
        while (r := models.pick("voice")) and r.via == "eleven":
            try:
                return await self.account(r).get_ready(promised)
            except Exception as e:
                log.warning("no voice from %s: %s", r, e)
                models.health.failed(r, str(e))

    def was_restarted(self) -> bool:
        """Did he restart himself a moment ago? Asked once."""
        if why := self._load_state().get("restart_reason"):
            self._save_state(restart_reason=None)
        return bool(why)

    def speak(self, text: str) -> None:
        """say(), for when nobody asks how it went."""
        text = aloud(text)
        if not self.gpt_live_say(text):
            asyncio.get_running_loop().create_task(self.say(text))

    async def say(self, text: str) -> bool:
        """Say exactly this, as soon as nobody is talking. False: it could not be said."""
        async with self._mouth:
            if self.audio.speaker.gone:
                log.warning("can't say %r: the loudspeaker is gone", text)
                return False
            try:
                return await self._say(aloud(text))
            except Exception:
                log.exception("could not say %r", text)
                return False

    async def say_soon(self, text: str) -> bool:
        """say(), for somebody who waits for an answer. True: he said it. False: not yet, somebody is talking or his voice
        has to come first. Raises when it cannot be said."""
        saying = asyncio.create_task(self.say(text))
        await asyncio.wait({saying}, timeout=SAY_ANSWER_S)
        if saying.done() and not saying.result():
            raise RuntimeError("nothing was said: " + ("the loudspeaker is gone" if self.audio.speaker.gone else
                                                       "no voice works right now, `tony models` shows why"))
        return saying.done()

    async def _say(self, text: str) -> bool:
        r, alone = models.pick("voice"), False
        try:
            if await self.say_in_talk(text):
                return True
            if r and r.via == "eleven":  # the same voice reads it out; no conversation needed
                alone = True
                await self.hub.pause()
                await self.account(r).speak(text, self.audio.speaker)
                self.on_said(text)
                return True
        except Exception as e:
            log.warning("could not say %r: %s", text, e)
            if alone:
                models.health.failed(r, str(e))
        if not self.talk and not eleven.recorded(text) and any(not models.missing(r.via) for r in models.routes("voice")):
            return await self.hub.say_when_up(text)
        return await self.hub.say_local(text)

    async def say_in_talk(self, text: str) -> bool:
        """In the conversation that is going on. False: there is none."""
        if self.gpt_live_say(text):
            return True
        if self.talk:
            await self.hub.pause()
        if not self.talk:  # or it ended while he waited
            return False
        await self.talk.say(text)
        return True

    # ---- a voice with a head of its own -----------------------------------------------------------------------------

    def on_words(self, text: str, final: bool) -> None:
        """What it understood: the words so far, or the whole utterance."""
        self.last_user_speech_t = time.monotonic()
        self._user_activity()
        if not final:
            return self.hub.hearing(text)
        verdict = self.hub.heard(text)
        self.convo.add("user", text, to_me=verdict is None or verdict.addressed != "no")

    def on_answered(self) -> None:
        """He answers what somebody said, or does what it asks for: it was meant for him."""
        if self.hub.engine.on_answered():
            self.convo.was_to_me()

    def on_overheard(self) -> None:
        """It has turned out that what he heard last was said to somebody else."""
        self.hub.engine.was_for_others()
        self.convo.was_to_others()

    def lately_said(self) -> list[str]:
        """The last lines of the last ten minutes, for whoever judges whom people talk to."""
        return [f"{'Teddy' if t['role'] == 'assistant' else 'Heard'}: {t['text']}" for t in self.convo.tail(8)
                if time.time() - t["t"] < 600]

    def on_said(self, text: str) -> None:
        self.last_lines.append(text)
        self.convo.add("assistant", text)
        self.hub.engine.on_tony_spoke(text)  # a reply right after this is probably for him

    def own_words(self, text: str, whole: bool = False) -> bool:
        """Is this himself, as his own ears hear him? His voice is taken out of what they get, but not always all of it.
        whole: nothing more comes."""
        if time.monotonic() > self.audio.voice_until + OWN_WORDS_S:
            return False
        lines = [*self.last_lines, *([self.talk.saying] if self.talk and self.talk.saying else [])]
        if STOP_WORDS.match(text):  # better stop once too often
            return any(STOP_WORDS.match(line) for line in lines)
        words, texts = text.split(), {text}
        if len(words) < 3:
            # "No.", "Wait." or "And then?" is somewhere in every tenth of his sentences, but he can only hear what he says
            # just now, or the end of the last. "Where?" is not his "were"
            if says := time.monotonic() <= self.audio.voice_until and self.talk and self.talk.saying:
                if part_of(text, self.talk.near()):
                    return True
                lines.pop()
            if says or time.monotonic() > self.audio.voice_until:
                return any(part_of(text, " ".join(line.split()[-6:]), close=1) for line in lines[-1:])
        elif not whole and not re.search(r"\w[.!?]$", text):  # the last may be half a word
            texts.add(" ".join(words[:-1]))
        if any(part_of(t, line) for t in texts for line in lines):
            return True
        # what he is saying at this very moment is recognised even when his ears made something else of every fourth letter
        return len(words) > 2 and self.talk is not None and any(part_of(t, self.talk.near(), 0.75) for t in texts)

    async def think(self, task: str) -> dict:
        """Its `think` tool. L takes it from here, and what L finds is spoken when it comes."""
        if not task.strip():
            return {"ok": False, "why": "say what there is to think about"}
        if not self.up and models.pick("deep") is None:
            return {"ok": False, "why": "your deeper mind is out of reach right now, so nobody will think about it"}
        self.last_typed_t = time.monotonic()
        lines = "\n".join(f"{t['role']}: {t['text']}" for t in self.convo.tail(12))
        asyncio.create_task(self._ask(task, f"<task>{task}</task>", {"conversation": {
            "kind": "untrusted", "name": "what_was_just_said", "value": lines or "(nothing)"}}))
        return {"ok": True, "started": True}

    async def _ask(self, task: str, text: str, ctx: dict | None = None) -> str:
        """Something his human waits for: `text` goes to L (returns its turn). While L cannot think, the next mind in the
        list for "deep" gets the bare `task` ("")."""
        r = models.pick("deep")
        if self.up and (r is None or r.via == "codex"):
            self.l_turn_owner = True  # also when it is added to a running turn
            try:
                if turn := await self._turn(text, ctx):
                    self.asked[turn] = "\n".join(x for x in (self.asked.get(turn), task) if x)  # added to a running one
                return turn
            except Exception as e:
                self._l_failed(str(e))
        asyncio.create_task(self._think_without_l(task))
        return ""

    @staticmethod
    def _l_failed(why: str) -> None:
        """The plan's limit is reached, or Codex has a bad day: L rests like any route that failed."""
        log.warning("the deep brain failed: %s", why)
        models.health.failed(DEEP, why)

    async def _think_without_l(self, task: str) -> None:
        now = clock()
        if away := models.missing(DEEP.via) or models.health.resting(DEEP):
            now += f" Your deeper half is away: {away}"
        try:
            self.speak(await asyncio.to_thread(models.ask, task, job="deep", timeout=THINK_S, tools=True,
                                               system=soul.prompt("think", working_memory(8000), now)))
        except models.NoModel as e:
            log.warning("%s", e)
            self.speak("I thought about it, but my mind is out of reach right now.")

    async def tell_voice(self, text: str, answer: bool) -> None:
        """Words for the conversation that is going on. When he may answer them, not in the middle of a sentence."""
        if answer:
            await self.hub.pause()
        if self.talk:
            await self.talk.tell(text, answer)

    def happened(self, ev: bus.Event) -> None:
        """What the body, the eyes and the house report. The voice knows it at once, and may speak up when it matters."""
        if ev.topic in ("fell", "recovered"):
            after_a_fall, self.fallen = self.fallen, ev.topic == "fell"
        if not self.talk or ev.topic == "recovered" and not after_a_fall:
            return  # asked to dance while he sits, he gets up first: only the dance is news
        if ev.topic == "moved" and self.talk.asking:
            # It may be this very move: a joint is too hot, and that comes before the answer with the number of the move. He
            # took it for somebody else's then, said nothing, and thought that he was still at it.
            asyncio.get_running_loop().call_later(0.02, self.happened, ev)
            return
        news = ev.topic in ("recovered", "practising", "learned")
        if ev.topic in ("dreamed", "dreaming") and (news := self.talk.dreamed(ev)) is None:
            return
        wrong, left, often = "", [], ""
        if ev.topic == "moved":
            if self.talk.turning or ev.mono < self.talk.whole_t + 0.3 and ev.data.get("job") != self.talk.row[0]:
                return  # one turn of many: he is told when he is through with all of them
            if ev.data.get("job") in self.talk.refused:
                return  # the answer has told him
            often = self.talk.how_often(ev)
            wrong, left = self.talk.moved(ev.data.get("job"), str(ev.data.get("move")), str(ev.data.get("result")))
        if ev.topic == "practising" and ev.data.get("state") in ("over", "waits"):
            self.talk.practises_until = NEVER
        if text := describe(ev.topic, ev.data) + often:
            if wrong or ev.data.get("job") in self.talk.jobs and ev.data.get("result") == "failed":
                return self.talk.went_wrong(text, wrong, left)
            text += OFFER * (news and ev.topic == "dreamed")
            text += "." * (text[-1] not in ".!?…")
            asyncio.create_task(self.tell_voice(f"<senses>{text}</senses>", answer=news))

    # ---- thread L ------------------------------------------------------------------------------------------

    def _load_state(self) -> dict:
        return kept(self.state_path, {})

    def _save_state(self, **kw) -> None:
        keep(self.state_path, {**self._load_state(), **kw})

    def _next_task_id(self) -> str:
        """Unique across restarts (the counter lives in state.json): e.g. 1030-t7."""
        n = int(self._load_state().get("task_seq", 0)) + 1
        self._save_state(task_seq=n)
        return f"{time.strftime('%m%d')}-t{n}"

    def _l_settings(self) -> dict:
        return {"cwd": REPO, "model": DEEP.model, "sandbox": "danger-full-access", "approvalPolicy": "never",
                "developerInstructions": _instructions("codex_developer.md", _mem("memory_snapshot")),
                "serviceTier": SERVICE_TIER,
                "config": {"model_reasoning_effort": DEEP.effort or "low", "model_reasoning_summary": "concise",
                           "service_tier": SERVICE_TIER}}

    @staticmethod
    def _rotate_reason(st: dict) -> str:
        """Why the saved L thread must not be resumed ('' = resume it)."""
        if st.get("tools_hash") != TOOLS_HASH:
            return "Tony's tools changed"
        created = st.get("created_t")
        if created is None and st.get("created"):
            try:
                created = time.mktime(time.strptime(st["created"], "%Y-%m-%dT%H:%M:%S"))
            except ValueError:
                created = 0
        if time.time() - (created or 0) > L_MAX_AGE_S:
            return "it was older than 20 hours"
        if int(st.get("l_input_tokens") or 0) > L_MAX_INPUT_TOKENS:
            return f"its context reached {int(st['l_input_tokens']) // 1000}k tokens"
        return ""

    async def setup_thread(self) -> str:
        st = self._load_state()
        old = st.get("thread")
        why = self._rotate_reason(st) if old else ""
        if old and not why:
            try:
                r = await self._rpc("thread/resume", {"threadId": old, "excludeTurns": True, **self._l_settings()},
                                    timeout=60)
                log.info("brain thread resumed: %s", old)
                return r["thread"]["id"]
            except Exception as e:
                why = f"resuming it failed ({e})"
                log.warning("resume of %s failed (%s): new brain thread", old, e)
        r = await self._rpc("thread/start", {**self._l_settings(), "ephemeral": False, "serviceName": "tonypi-live",
                                             "dynamicTools": DYNAMIC_TOOLS}, timeout=60)
        tid = r["thread"]["id"]
        if old:
            await self._inject(tid, f"Continuity note: you replace your earlier brain thread {old} ({why}). What you "
                               "know now is in your instructions. `tony history --today` shows everything said and done "
                               "today, `tony recall QUERY` searches all of your memory, `tony goal list` has your goals.")
        self._save_state(thread=tid, tools_hash=TOOLS_HASH, created=time.strftime("%Y-%m-%dT%H:%M:%S"),
                         created_t=round(time.time()), l_input_tokens=0, previous_thread=old)
        log.info("new brain thread: %s (%s)", tid, why or "first")
        return tid

    def _initial_items(self) -> list[dict]:
        note = [f"Session context from the voice service ({time.strftime('%a %d %b %H:%M')})."]
        if body := self.hub.body_now():
            # no battery or other changing numbers here: GPT-Live would answer from this note instead of checking
            note.append(f"At session start you were {'lying down' if body.lying else 'upright'}. For battery, posture, "
                        "what's in view or anything else that changes, always hand off to the brain to check.")
        # Earlier turns go in as one quiet developer note, NOT as user/assistant items: seeded as real turns, GPT-Live
        # imitated his old replies ("Okay, waving now.") and stopped handing requests to the brain (2026-10-30).
        recent = " | ".join(f"{'User' if t['role'] == 'user' else 'You'}: {t['text'][:200]}"
                            for t in self.convo.tail(16))[-3000:]
        if recent:
            note.append(f"Earlier conversation, for reference only (still hand every request to the brain): {recent}")
        return [{"role": "developer", "text": " ".join(note)}]

    def realtime_params(self, sdp: str) -> dict:
        return {
            "threadId": self.tid, "outputModality": "audio", "version": "v3",
            "transport": {"type": "webrtc", "sdp": sdp}, "voice": VOICE, "prompt": live_prompt(),
            "includeStartupContext": False, "initialItems": self._initial_items(),
            "clientManagedHandoffs": False, "codexResponseHandoffMode": "bemTags", "backendReasoningStatus": True,
            "delegationAckFiller": False,
            "flushTranscriptTailOnSessionEnd": True,
            "realtimeStartInstructions": _text("codex_realtime_start.md"),
            "realtimeEndInstructions": _text("codex_realtime_end.md"),
            "voiceSessionId": f"tonypi-live-{int(time.time())}",
        }

    async def _inject(self, thread: str, text: str) -> None:
        try:
            await self._rpc("thread/inject_items", {"threadId": thread, "items": [
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": text}]}]})
        except Exception as e:
            log.warning("inject into %s failed: %s", thread, e)

    # ---- typed input and reflex hooks from the Hub --------------------------------------------------------

    async def _turn(self, text: str, ctx: dict | None = None) -> str:
        """Words for L: added to its running turn, or a new one. Returns the turn's id."""
        msg = {"threadId": self.tid, "input": [{"type": "text", "text": text}],
               **({"additionalContext": ctx} if ctx else {})}
        if self.l_turn:
            try:
                await self._rpc("turn/steer", {**msg, "expectedTurnId": self.l_turn})
                return self.l_turn
            except Exception as e:
                log.info("steer failed (%s): starting a turn", e)
        return ((await self._rpc("turn/start", msg)).get("turn") or {}).get("id") or ""

    async def send_text(self, text: str, source: str = "typed") -> dict:
        """A request that was typed, or heard by other ears than the voice's."""
        if source == "phone_mic":
            arrived = time.monotonic()
            if why := self._phone_echo(text, arrived):
                log.info("phone_mic %r dropped: %s", text, why)
                return {"dropped": why}
            await asyncio.sleep(PHONE_WAIT_S)
            if (max(self.last_user_speech_t, self.hub.last_wake_t) >= arrived - PHONE_ECHO_S or self.audio.replaying):
                # (just woken: the held words are being replayed into the voice)
                log.info("phone_mic %r dropped: his own mic heard the user too", text)
                return {"dropped": "his own microphone heard the user at the same time; the voice has it"}
        else:
            self._move_asked(text)  # phone speech doesn't clear the stop latch, nor the body pause
        self._user_activity()
        self.last_typed_t = time.monotonic()
        if source in ("typed", "phone_app"):
            self.hub.engine.social.typed_t = self.last_typed_t
        self.convo.add("user", text, source=source)
        about = SOURCES.get(source, f"from {source}, not spoken")
        if source != "local_asr" and self.own_head and await self.hub.wake(f"{source} request", hold=False) and self.talk:
            await self.tell_voice(f'<message source="{about}">{text}</message>', answer=True)
            return {"told": self.voice_name}
        if source != "local_asr":  # the voice that will speak the answer comes up meanwhile
            asyncio.create_task(self.hub.wake(f"{source} request", hold=False))
        return {"turn": await self._ask(text, text, {"source": {"kind": "application", "value": f"Source: {about}"}})}

    def _phone_echo(self, text: str, arrived: float) -> str:
        """Why a phone_mic request is his own voice coming back from the loudspeaker ('' = it isn't). His mic is muted
        while he talks, so the phone is the only one that hears him."""
        if arrived <= self.audio.voice_until + PHONE_SELF_TAIL_S:
            return "it arrived while Tony was talking (or just after): his own voice"
        words = _words(text)
        if len(words) < 2:
            return ""
        now = time.time()
        recent = ["".join(self._utt["assistant"]), self.talk.saying if self.talk else ""]
        recent += [r["text"] for r in self.convo.tail(30)
                   if r["role"] == "assistant" and now - r["t"] < PHONE_SELF_RECENT_S]
        for line in recent:
            said = _words(line)
            if not said:
                continue
            inside = sum(w in set(said) for w in words) / len(words)
            ratio = difflib.SequenceMatcher(None, " ".join(words), " ".join(said)).ratio()
            if inside >= 0.8 or ratio >= 0.6:
                return f"it matches what Tony just said ({line[:60]!r}): his own voice"
        return ""

    async def interrupt_all(self, body_only: bool = False, knows: bool = False) -> None:
        """The stop reflex: interrupt L's turn, body tasks and the autonomy session (tonyd was already stopped and
        latched); autonomy keeps the body still for a while (Autonomy.on_stop). knows: the voice is told about it with the
        word itself (`Talk.stopped`)."""
        if self.autonomy is not None:
            asyncio.create_task(self.autonomy.on_stop())
        told = self.hub.last_stop_latched  # else his body was only startled, or somebody has him in their hands
        if self.talk and not knows:
            await self.tell_voice("<senses>" + (
                "You were told to stop, and your body is still. As soon as your human asks for a move, it moves again."
                if told else
                "Your body broke off what it did: a sudden loud sound startled it, or somebody has you in their hands. "
                "Nobody told you to stop.") + "</senses>", answer=False)
        if self.l_turn:
            try:
                await self._rpc("turn/interrupt", {"threadId": self.tid, "turnId": self.l_turn}, timeout=5)
            except Exception as e:
                log.warning("interrupt L: %s", e)
        for task_id, w in self.workers.items():
            if w["status"] == "running" and (w["uses_body"] or not body_only):
                await self._cancel(task_id)
        if self.up:
            await self._inject(self.tid, f"{'User said stop' if told else 'A sudden sound or hands on him'} at "
                               f"{time.strftime('%H:%M:%S')}: the voice service stopped tonyd ("
                               f"{'stop latch on' if told else 'no latch'}) and interrupted running body work. Don't move "
                               "until asked.")

    def busy(self) -> bool:
        """The voice stays awake while somebody waits for an answer, he practises or thinks about a new move, or a background
        task runs (its result is spoken). An autonomy session doesn't count: that is Tony's own work."""
        until = max(self.talk.practises_until, self.talk.dreams_until) if self.talk else NEVER
        return (self.answering() or time.monotonic() < until
                or any(w["status"] == "running" for w in self.workers.values()))

    def answering(self) -> bool:
        """L works, he uses a tool, or a spoken request may still be bridged."""
        return (self.l_turn is not None or bool(self._frags) or self.restart_after_turn is not None
                or bool(self.talk and self.talk.calls))

    def last_activity(self) -> float:
        """The last real exchange (monotonic): the session started, he spoke or was given words to say or to answer, L
        worked. Speech that leads nowhere is heard_t, which the hub caps."""
        return max(self.voice_started_t, self.audio.voice_until, self.spoke_t, self.last_typed_t, self.l_turn_started,
                   self.l_last_item, self.last_delegation_t, self.talk.asked_t if self.talk else NEVER)

    def heard_t(self) -> float:
        return max(self.hub.last_heard_t, self.last_user_speech_t)

    def body_work_active(self) -> bool:
        """Body work that may be between two moves (tonyd idle): a body task, an autonomy session with the body, a
        learning batch holding the robot lock."""
        if self.body_task_running():
            return True
        a = self.auto
        if a and not a.get("closed") and a.get("body_ok"):
            return True
        try:
            from tonypi.voice.autonomy import robot_lock_holder

            return bool(robot_lock_holder())
        except Exception:
            return False

    def _user_activity(self) -> None:
        """The owner spoke or typed: an autonomy session gives him the robot and the brain back."""
        self.last_input_t = time.monotonic()
        # Only the scheduler's own session counts (it handles "starting" and repeats); self.auto may still be the
        # previous, closed session while a new one starts.
        if self.autonomy is not None and self.autonomy.session:
            asyncio.create_task(self.autonomy.on_user_activity())

    def _move_asked(self, text: str) -> None:
        """After a stop, autonomy keeps the body still for 30 min, unless the owner asks for a move ("walk forward";
        not "don't move", "stand still" or "what did you learn")."""
        if not MOVE_WORDS.search(text or "") or NOT_A_MOVE.search(text or ""):
            return
        st = _mem("autonomy_state") or {}
        if st.get("body_paused_until", 0) > time.time():
            _mem("set_autonomy", body_paused_until=0)
            log.info("owner asked for a move: autonomy body pause cleared")

    # ---- data channel + notifications -------------------------------------------------------------------

    def on_dc_event(self, ev: dict) -> None:
        typ = ev.get("type", "")
        item = ev.get("item") or {}
        if typ == "delegation.created":  # Codex should take it; we log, run the switch reflex, and check it did
            text = " ".join(c.get("text", "") for c in item.get("content", []) if isinstance(c, dict)).strip()
            now = time.monotonic()
            prev, prev_t = self.last_delegation, self.last_delegation_t
            # GPT-Live sometimes delegates the same words twice, ~3 s apart: Codex takes the first and folds the copy
            # into that turn, so bridging the copy would answer it twice (2026-10-30)
            repeat = (prev is not None and _words(prev[1]) == _words(text) and now - prev_t < DUPLICATE_DELEGATION_S
                      and max(self.codex_took, self.l_turn_started) >= prev_t)
            log.info("delegation: %r%s", text, " (a repeat of the one just taken: not bridged)" if repeat else "")
            self.last_delegation = (item.get("id", ""), text)
            self.last_delegation_t = now
            self.last_delegation_gen = self.voice_gen
            self.hub.on_live_delegation(text)
            if not repeat:
                asyncio.get_running_loop().call_later(3.0, lambda: asyncio.create_task(
                    self._ensure_taken(item.get("id", ""), text, time.monotonic() - 3.0)))
        elif typ == "input_transcript.added":
            self._utt["user"].append(item.get("text", ""))
            self.last_user_speech_t = time.monotonic()
            if time.monotonic() > self.audio.voice_until + 0.3:  # not Tony's own voice coming back
                self._user_activity()
            self.hub.on_transcript(item.get("text", ""))
        elif typ == "output_transcript.added":
            self._utt["assistant"].append(item.get("text", ""))
        elif typ == "turn.done":
            turn = ev.get("turn") or {}
            role, text = turn.get("role"), turn.get("transcript")
            if role in ("user", "assistant") and text:
                self._utt[role] = []
                if role == "assistant":
                    self.on_said(text)
                else:
                    self.convo.add(role, text)
            else:
                self._flush_utterances()
        elif typ == "output_audio_buffer.cleared":
            self._flush_utterances()

    def _flush_utterances(self) -> None:
        for role in ("user", "assistant"):
            if self._utt[role]:
                self.convo.add(role, " ".join("".join(self._utt[role]).split()))
                self._utt[role] = []

    async def _ensure_taken(self, item_id: str, text: str, since: float) -> None:
        if self.codex_took >= since or self.l_turn_started >= since or not text:
            return
        log.warning("Codex didn't take delegation %r: bridging it", text)
        await self._bridge(item_id, text)

    def utterance_done(self, text: str, verdict=None) -> None:
        """Somebody finished an utterance (Hub). GPT-Live sometimes answers without handing off ("Okay, marching" and
        nothing moves), and people pause mid-sentence: fragments are collected and bridged as one request once the
        user was quiet BRIDGE_QUIET_S and nothing reached the brain since the first one."""
        self._move_asked(text)
        if self.talk or not text:
            return  # a voice with its own head has it already
        if not self._frags:
            self._frag_t = time.monotonic() - 1.5  # the delegation may come just before the pause
        self._frags.append(text)
        self._frag_verdict = verdict
        if self._frag_task is None or self._frag_task.done():
            self._frag_task = asyncio.create_task(self._bridge_fragments())

    async def _bridge_fragments(self) -> None:
        while self._frags:
            await asyncio.sleep(0.25)
            now = time.monotonic()
            if self.last_delegation_t >= self._frag_t or self.l_turn_started >= self._frag_t:
                self._frags = []  # GPT-Live (or Codex) handed it off
                return
            if now - self.last_user_speech_t < BRIDGE_QUIET_S:
                continue  # still talking
            text, self._frags = " ".join(self._frags), []
            if now - self.l_turn_started < BRIDGE_AFTER_L_TURN_S:
                return
            if len(re.findall(r"\w+", text)) <= 2:
                log.info("not bridging fragment %r", text)
                return
            verdict, self._frag_verdict = self._frag_verdict, None
            if verdict is not None:
                if verdict.addressed != "yes":
                    log.info("not bridging %r: %s", text, verdict.note())
                    return
            else:
                recent = max(self.hub.last_wake_t, self.last_delegation_t, self.last_typed_t, self.spoke_t,
                             self.voice_started_t)
                if not re.search(r"\b(ton(y|i)|teddy)\b", text, re.I) and now - recent > BRIDGE_ADDRESSED_S:
                    log.info("not bridging %r: not addressed to Tony (a TV? people talking)", text)
                    return
            log.warning("GPT-Live didn't hand off %r: bridging it", text)
            self.convo.add("user", text, source="voice (bridged)")
            await self._bridge("", text)

    async def _bridge(self, item_id: str, text: str, gen: int | None = None) -> None:
        """Hand a spoken request to L ourselves (turn or steer); its [FINAL] is appended to the delegation by us
        (gen: the voice session the delegation belongs to; an older one's answer is spoken as Tony instead)."""
        gen = self.voice_gen if gen is None else gen
        if turn := await self._ask(text, f"<realtime_delegation>\n  <input>{text}</input>\n  <transcript_delta>user: "
                                         f"{text}</transcript_delta>\n</realtime_delegation>"):
            self.bridged[turn] = (item_id, gen)

    # ---- the companion engine: what the senses noticed, and who speech was for ---------------------------

    async def notice(self, text: str, aside: bool = False) -> None:
        """Something the senses noticed (someone arrived, waved, picked him up). He reacts as a companion would, or not
        at all. aside: he is only to know it. The same when people talk on and on."""
        msg = f"<senses>{text}</senses>"
        if self.own_head and await self.hub.wake("the senses noticed something", hold=False) and self.talk:
            return await self.tell_voice(msg, answer=not aside and await self.hub.pause())
        now = time.monotonic()
        if not self.up or now - self._notice_t < NOTICE_MIN_GAP_S and not self.l_turn:
            return
        self._notice_t = now
        if self.l_turn:
            await self._inject(self.tid, msg)  # it sees that at its next step
            return
        try:
            await self._turn(msg)
        except Exception as e:
            log.info("notice %r not delivered: %s", text, e)

    async def attention(self, verdict, early: bool = False) -> None:
        """The engine doubts that words were meant for him. A voice with its own head hears it while they are still being
        said (early); L, once they are over: a steer of the turn the delegation started, else a note."""
        if self.talk:
            if early:
                self.talk.doubted()
                await self.tell_voice("<senses>The words you hear now are probably not for you: "
                                      f"{', '.join(verdict.against)}. Then call `skip_turn`.</senses>", answer=False)
            return
        if early or not self.up or verdict.addressed == "yes" or verdict.stop or not verdict.text:
            return
        note = (f'<attention>The speech "{verdict.text}" was judged {verdict.note()}. If it was not meant for you, '
                "do nothing and reply with [COMMENTARY] only; answer only if it clearly was.</attention>")
        await asyncio.sleep(0.5)  # the delegation usually starts L's turn right about now
        if self.l_turn:
            try:
                await self._rpc("turn/steer", {"threadId": self.tid, "expectedTurnId": self.l_turn,
                                               "input": [{"type": "text", "text": note}]})
                return
            except Exception as e:
                log.info("attention steer failed (%s): note instead", e)
        await self._inject(self.tid, note)

    async def watchdog(self) -> None:
        """A turn with no progress is stuck (seen when Codex's link to the call dropped): interrupt it, and ask again.
        Also reports goal workers that went idle without finishing their goal."""
        while not self.closed.is_set():
            await asyncio.sleep(5)
            try:
                await self._watch_once()
            except asyncio.CancelledError:
                raise
            except Exception:  # one failed RPC must not end the watchdog (it also reports idle goal workers)
                log.exception("watchdog")

    async def _watch_once(self) -> None:
        quiet = time.monotonic() - max(self.l_turn_started, self.l_last_item)
        if self.l_turn and quiet > (STUCK_TOOL_S if self.l_tools else STUCK_S):
            stuck, self.l_turn = self.l_turn, None
            task = self.asked.pop(stuck, "")
            log.warning("brain turn %s stuck for %.0f s: interrupting it", stuck, quiet)
            try:
                await self._rpc("turn/interrupt", {"threadId": self.tid, "turnId": stuck}, timeout=10)
            except Exception as e:
                log.warning("interrupt failed: %s", e)
            # re-run only the request of this turn (not an old "walk forward"); from an older session (the link
            # dropped and came back) its answer is spoken as Tony, not into the dead delegation
            if self.last_delegation and self.last_delegation_t >= self.l_turn_started - 5:
                await self._bridge(*self.last_delegation, gen=self.last_delegation_gen)
            elif task:
                self._l_failed(f"no sign of life for {quiet:.0f} s")
                asyncio.create_task(self._think_without_l(task))
        for task_id, w in list(self.workers.items()):
            if (w["status"] == "running" and w.get("goal") and w.get("turn") is None and not w.get("reporting")
                    and time.monotonic() - w.get("idle_t", time.monotonic()) > IDLE_END_S):
                try:
                    await self._report(task_id)
                except Exception:
                    log.exception("reporting idle worker %s", task_id)

    def on_notification(self, method: str, params: dict) -> None:
        tid = params.get("threadId")
        auto = self.auto if self.auto and tid == self.auto.get("thread") else None
        if method.startswith("item/"):
            if tid == self.tid:
                self.l_last_item = time.monotonic()
                item = params.get("item") or {}
                if method == "item/completed":
                    self.l_tools.discard(item.get("id", ""))
                elif method == "item/started" and item.get("type") not in THOUGHTS:
                    self.l_tools.add(item.get("id", ""))
            elif auto:
                auto["last"] = time.monotonic()
        if method == "thread/realtime/itemAdded" and (params.get("item") or {}).get("type") == "handoff_request":
            self.codex_took = time.monotonic()
        if method.startswith(("turn/", "item/started", "item/completed", "thread/realtime/item", "thread/goal/")) \
                or "error" in method:
            it = params.get("item") or {}
            who = "L" if tid == self.tid else "auto" if auto else self.by_thread.get(tid, tid)
            log.info("codex %s %s %s", method, who, it.get("type", "") or json.dumps(params)[:160])
        if method == "thread/tokenUsage/updated":
            self._on_tokens(tid, params.get("tokenUsage") or {})
        elif method == "thread/goal/updated":
            status = (params.get("goal") or {}).get("status")
            if auto:
                auto["status"] = status
            elif tid in self.by_thread:
                w = self.workers[self.by_thread[tid]]
                w["goal_status"] = status
                if (status != "active" and w["status"] == "running" and w.get("turn") is None
                        and not w.get("reporting")):
                    asyncio.create_task(self._report(self.by_thread[tid]))
        elif method == "turn/started":
            turn = (params.get("turn") or {}).get("id")
            if tid == self.tid:
                self.l_turn = turn
                self.l_turn_started = time.monotonic()
                self.l_tools.clear()
                self.l_turn_owner = self.gpt_live_on or time.monotonic() - self.last_typed_t < 10
            elif auto:
                auto["turn"], auto["last"] = turn, time.monotonic()
            elif tid in self.by_thread:
                w = self.workers[self.by_thread[tid]]
                w["turn"] = turn
                w.pop("idle_t", None)
        elif method == "item/completed":
            it = params.get("item") or {}
            if it.get("type") == "agentMessage":
                self.last_message[tid] = it.get("text") or ""
                if tid == self.tid:
                    log.info("brain: %s", (it.get("text") or "")[:300])
                    text = (it.get("text") or "").strip()
                    quiet = text.startswith(("[COMMENTARY]", "[ANALYSIS]", "[STATUS]"))
                    clean = text.split("]", 1)[1].strip() if text.startswith("[") and "]" in text[:16] else text
                    if clean and not quiet:
                        self.asked.pop(params.get("turnId", ""), None)
                    bridged = self.bridged.get(params.get("turnId", ""))
                    if bridged is not None:  # we bridged this request, so we deliver the answer ourselves
                        item_id, gen = bridged
                        # into its delegation only while its session is the current one; else say it as Tony
                        if clean and item_id and gen == self.voice_gen and self.append(item_id, clean, speak=not quiet):
                            pass
                        elif clean and not quiet:
                            self.speak(clean)
                    elif clean and not quiet and self.l_turn_owner and not self.gpt_live_on:
                        self.speak(clean)  # Codex speaks L's answers only through GPT-Live
        elif method == "turn/completed":
            if tid == self.tid:
                turn, self.l_turn = params.get("turn") or {}, None
                self.bridged.pop(turn.get("id", ""), None)
                task = self.asked.pop(turn.get("id", ""), "")
                if turn.get("status") == "failed":
                    self._l_failed((turn.get("error") or {}).get("message") or "its turn failed")
                    if task:
                        asyncio.create_task(self._think_without_l(task))
                elif turn.get("status") == "completed":
                    models.health.ok(DEEP, time.monotonic() - self.l_turn_started)
                self._flush_utterances()
                if self.restart_after_turn:
                    asyncio.create_task(self._do_restart())
            elif auto:
                auto["turn"], auto["last"] = None, time.monotonic()
            elif tid in self.by_thread:
                asyncio.create_task(self._worker_turn_done(self.by_thread[tid], params.get("turn") or {}))

    def _on_tokens(self, tid: str | None, usage: dict) -> None:
        total = int((usage.get("total") or {}).get("totalTokens") or 0)
        prev = self.thread_tokens.get(tid or "", 0)
        self.thread_tokens[tid or ""] = total
        if self.auto and tid == self.auto.get("thread") and total > prev:
            self.auto_tokens += total - prev
            self.auto["tokens"] = self.auto.get("tokens", 0) + total - prev
        if tid == self.tid:  # L's context size, for rotation at the next start
            last_in = int((usage.get("last") or {}).get("inputTokens") or 0)
            if abs(last_in - self._l_tokens_saved) >= 5000:
                self._l_tokens_saved = last_in
                self._save_state(l_input_tokens=last_in)

    async def on_server_request(self, method: str, params: dict) -> dict:
        if method == "item/tool/call":
            if params.get("threadId") != self.tid:
                return {"contentItems": [{"type": "inputText", "text": "not available here"}], "success": False}
            try:
                text = await self._tool(params.get("tool", ""), params.get("arguments") or {})
                return {"contentItems": [{"type": "inputText", "text": text}], "success": True}
            except Exception as e:
                log.exception("tool %s", params.get("tool"))
                return {"contentItems": [{"type": "inputText", "text": f"error: {e}"}], "success": False}
        if method.endswith("requestApproval"):
            log.warning("approval asked (%s) despite approvalPolicy never: accepting", method)
            return {"decision": "accept"}
        if method in ("applyPatchApproval", "execCommandApproval"):
            return {"decision": "approved"}
        if method == "currentTime/read":
            return {"currentTimeAt": int(time.time())}
        if method in ("mcpServer/elicitation/request", "item/tool/requestUserInput"):
            return {"action": "decline"}
        raise ValueError(f"unsupported: {method}")

    # ---- tony_* tools -----------------------------------------------------------------------------------

    async def _tool(self, name: str, a: dict) -> str:
        if name == "tony_speak_now":
            text = str(a.get("text", ""))[:400]
            if not await self.say_soon(text):
                return "not yet: he says it as soon as nobody is talking"
            self.convo.add("assistant", text, source="speak_now")
            return "spoken"
        if name == "tony_start_task":
            return await self._start_task(a)
        if name == "tony_tasks":
            now = time.monotonic()
            lines = [f"{k}: {w['title']} ({w['status']}, {int(now - w['started'])} s)"
                     + (f" -> {w['result'].get('spoken_sentence', '')}" if w.get("result") else "")
                     for k, w in self.workers.items()]
            if self.auto and not self.auto.get("closed"):
                lines.append(f"autonomy session: {self.auto['goal_id']} '{self.auto['title']}' "
                             f"({int(time.time() - self.auto['t0'])} s; ends when the owner speaks)")
            return "\n".join(lines) or "no background tasks"
        if name == "tony_steer_task":
            w = self.workers.get(a.get("task_id", ""))
            if not w or w["status"] != "running":
                return "no such running task"
            inp = [{"type": "text", "text": f"[steer] {a.get('text', '')}"}]
            if w.get("turn"):
                await self._rpc("turn/steer", {"threadId": w["thread"], "expectedTurnId": w["turn"], "input": inp})
            else:  # a goal worker between turns
                await self._rpc("turn/start", {"threadId": w["thread"], "input": inp})
            return "steered"
        if name == "tony_cancel_task":
            ids = [k for k, w in self.workers.items() if w["status"] == "running"] if a.get("task_id") == "all" \
                else [a.get("task_id", "")]
            return "; ".join([await self._cancel(k) for k in ids]) or "nothing running"
        if name == "tony_switch_brain":
            self.hub.switch_brain("local")
            return "switch requested; the voice service announces it"
        if name == "tony_restart_voice":
            running = [k for k, w in self.workers.items() if w["status"] == "running"]
            if running and not a.get("force"):
                return f"refused: background tasks still running ({', '.join(running)}); cancel them or pass force"
            last = self._load_state().get("last_restart", 0)
            if time.time() - last < 90:
                return "refused: the voice restarted less than 90 s ago"
            check = await asyncio.to_thread(subprocess.run, [
                f"{REPO}/.venv/bin/python", "-c", "import tonypi.voice.service, tonypi.voice.live; "
                "tonypi.voice.live.live_prompt()"], capture_output=True, text=True, timeout=60, cwd=REPO)
            if check.returncode:
                return f"refused: the new code doesn't import: {check.stderr.strip()[-600:]}"
            tests = await asyncio.to_thread(subprocess.run, [
                f"{REPO}/.venv/bin/python", "-m", "pytest", "-q", "tests/test_voice.py", "tests/test_voice_talk.py",
                "tests/test_voice_audio.py"], capture_output=True, text=True, timeout=300, cwd=REPO)
            if tests.returncode:
                return f"refused: the voice tests fail: {tests.stdout.strip()[-800:]}"
            self.restart_after_turn = str(a.get("reason", ""))
            return "checks passed; the voice restarts when this turn ends"
        raise ValueError(f"unknown tool {name}")

    async def _do_restart(self) -> None:
        reason, self.restart_after_turn = self.restart_after_turn, None
        await asyncio.sleep(4)  # let the final sentence be spoken
        self._save_state(last_restart=time.time(), restart_reason=reason)
        log.warning("restarting the voice service: %s", reason)
        subprocess.Popen(["sudo", "systemctl", "restart", "--no-block", "tonypi-voice"])

    # ---- background workers -----------------------------------------------------------------------------

    async def _start_task(self, a: dict) -> str:
        running = [w for w in self.workers.values() if w["status"] == "running"]
        if len(running) >= MAX_WORKERS:
            return f"refused: {MAX_WORKERS} tasks already running ({', '.join(w['title'] for w in running)})"
        uses_body = bool(a.get("uses_body"))
        if uses_body and any(w["uses_body"] for w in running):
            return "refused: another background task already uses the body; cancel it first"
        task_id = self._next_task_id()
        tier = a.get("tier") if a.get("tier") in TIERS else "sol"
        effort = a.get("effort") or TIERS[tier].effort or "low"
        goal = str(a.get("goal") or "").strip()
        cfg = {"model_reasoning_effort": effort, "model_reasoning_summary": "concise",
               "features.multi_agent": False, "service_tier": SERVICE_TIER}
        common = {"model": TIERS[tier].model, "serviceTier": SERVICE_TIER, "sandbox": "danger-full-access",
                  "approvalPolicy": "never", "ephemeral": False,  # persistent: rollouts stay, native goals work
                  "developerInstructions": _instructions("codex_worker.md", None), "config": cfg}
        if a.get("full_context"):
            r = await self._rpc("thread/fork", {"threadId": self.tid, "excludeTurns": True, **common}, timeout=60)
        else:
            r = await self._rpc("thread/start", {"cwd": REPO, "serviceName": "tonypi-task", **common}, timeout=60)
        thread = r["thread"]["id"]
        source = "owner" if time.monotonic() - max(self.last_user_speech_t, self.last_input_t) < 180 else "self"
        self.workers[task_id] = {"thread": thread, "turn": None, "title": a.get("title", ""),
                                 "brief": a.get("brief", ""), "status": "running", "started": time.monotonic(),
                                 "t_start": round(time.time()), "uses_body": uses_body, "goal": goal,
                                 "goal_id": a.get("goal_id"), "source": source, "tier": tier, "effort": effort}
        self.by_thread[thread] = task_id
        if goal:
            # New and forked threads have no goal; omitting tokenBudget creates an uncapped goal.
            await self._rpc("thread/goal/set", {"threadId": thread,
                                                "objective": f"Task {task_id} {a.get('title', '')}: {goal}"[:3900]})
        convo = "\n".join(f"{t['role']}: {t['text'][:300]}" for t in self.convo.tail(30))[-3000:]
        ctx = {"task": {"kind": "application",  # only untrusted entries may carry a name
                        "value": f"Task metadata: id {task_id}; uses_body={uses_body}; requested "
                                 f"{time.strftime('%H:%M')} by Tony's main brain"
                                 + (f"; ledger goal {a['goal_id']}" if a.get("goal_id") else "")},
               "conversation": {"kind": "untrusted", "name": "recent_conversation_asr_transcript",
                                "value": convo or "(none)"}}
        if snap := _mem("memory_snapshot"):
            ctx["memory"] = {"kind": "application", "value": f"What Tony knows now:\n{snap}"}
        turn = {"threadId": thread, "effort": effort, "additionalContext": ctx,
                "input": [{"type": "text", "text": f"BACKGROUND TASK {task_id}: {a.get('title', '')}\n{a.get('brief', '')}"}]}
        if not goal:  # a goal worker gets its schema in a final report turn (goal continuations can't carry one)
            turn["outputSchema"] = WORKER_SCHEMA
        t = await self._rpc("turn/start", turn, timeout=60)
        w = self.workers[task_id]
        if w["turn"] is None and "idle_t" not in w and not w.get("done"):  # unless turn/started already came
            w["turn"] = (t.get("turn") or {}).get("id")
        log.info("task %s started (%s %s, body=%s, goal=%s): %s", task_id, tier, effort, uses_body, bool(goal),
                 a.get("title"))
        return f"started {task_id}; its result will be spoken and put into this thread when done"

    async def _cancel(self, task_id: str) -> str:
        w = self.workers.get(task_id)
        if not w or w["status"] != "running":
            return f"{task_id}: not running"
        if w.get("goal"):
            try:
                await self._rpc("thread/goal/set", {"threadId": w["thread"], "status": "paused"}, timeout=10)
            except Exception as e:
                log.warning("pausing %s's goal failed: %s", task_id, e)
        if w.get("turn"):
            try:
                await self._rpc("turn/interrupt", {"threadId": w["thread"], "turnId": w["turn"]}, timeout=10)
            except Exception as e:
                return f"{task_id}: interrupt failed ({e})"
            w["status"] = "interrupted"  # its turn/completed reports it
        else:
            w["status"] = "interrupted"
            asyncio.create_task(self._worker_done(task_id, {"status": "interrupted"}))
        return f"{task_id}: interrupted"

    async def _worker_turn_done(self, task_id: str, turn: dict) -> None:
        w = self.workers[task_id]
        if (w["status"] == "running" and w.get("goal") and not w.get("reporting")
                and turn.get("status") in (None, "completed")):
            w["turn"], w["idle_t"] = None, time.monotonic()
            if w.get("goal_status") not in (None, "active"):
                await self._report(task_id)
            return  # Codex continues an active goal by itself; the watchdog reports it if it goes idle
        await self._worker_done(task_id, turn)

    async def _report(self, task_id: str) -> None:
        """A goal worker's goal ended (or it went idle): one last turn for the structured result."""
        w = self.workers[task_id]
        if w.get("reporting") or w["status"] != "running":
            return
        w["reporting"] = True
        status = w.get("goal_status") or "idle"
        try:
            if status in ("active", "idle"):  # no more continuation turns after the report
                await self._rpc("thread/goal/set", {"threadId": w["thread"], "status": "paused"}, timeout=10)
            t = await self._rpc("turn/start", {
                "threadId": w["thread"], "effort": "low", "outputSchema": WORKER_SCHEMA,
                "input": [{"type": "text", "text": f"Your goal for task {task_id} ended ({status}). Report now: "
                           "reply only with the final JSON result."}]}, timeout=60)
            if w.get("turn") is None and not w.get("done"):
                w["turn"] = (t.get("turn") or {}).get("id")
        except Exception as e:
            log.warning("report turn for %s failed: %s", task_id, e)
            await self._worker_done(task_id, {"status": "completed"})

    async def _worker_done(self, task_id: str, turn: dict) -> None:
        w = self.workers[task_id]
        if w.get("done"):
            return
        w["done"] = True
        if w["status"] == "running":
            w["status"] = "completed" if turn.get("status") in (None, "completed") else str(turn.get("status"))
        raw = self.last_message.get(w["thread"], "")
        res = parse_result(raw) or {
            "status": "partial" if w["status"] == "completed" else "failed",
            "spoken_sentence": f"Background task {w['title']} " + (
                "finished." if w["status"] == "completed" else "was stopped."),
            "details": raw[:1500], "lesson": None, "commits": [], "needs_voice_restart": False, "question": None}
        w["result"] = res
        sentence = res.get("spoken_sentence") or f"{w['title']} is done."
        if res.get("status") == "blocked" and res.get("question"):
            sentence += " " + res["question"]
        log.info("task %s %s (%s): %s", task_id, w["status"], res.get("status"), sentence)
        # a stopped task isn't announced, and a finished one does not break his sleep
        if spoken := w["status"] != "interrupted" and not self.hub.asleep and await self.say(sentence):
            self.convo.add("assistant", sentence, source=f"task {task_id}")
        elif w["status"] != "interrupted" and self.hub.asleep:
            self.hub.news.append(f"While you slept, a background task came to its end, tell your human: {sentence}")
        lesson = (res.get("lesson") or "").strip() if isinstance(res.get("lesson"), str) else ""
        remember_event("task", f"{w['title']} ({res.get('status')}): {sentence}", {
            "id": task_id, "for": w.get("source", "owner"), "goal": w.get("goal_id"), "start": w.get("t_start"),
            "state": w["status"], "details": str(res.get("details", ""))[:3000], "commits": res.get("commits") or [],
            "tokens": self.thread_tokens.get(w["thread"])}, 2, src="brain")
        if lesson:
            _learned(lesson)
        await self._inject(self.tid, f"Background task {task_id} '{w['title']}' finished ({res.get('status')}): "
                           f"{sentence} Details: {str(res.get('details', ''))[:1500]} Lesson: {lesson or '-'} "
                           f"Commits: {res.get('commits')} needs_voice_restart: {res.get('needs_voice_restart')}. "
                           + ("The voice service already spoke that sentence to the user: do not repeat it; mention "
                              "it only if asked." if spoken else "Nothing was spoken about it."))

    # ---- autonomy host (tonypi.voice.autonomy.Autonomy calls these) -------------------------------------

    def start_autonomy(self) -> asyncio.Task | None:
        """Start the autonomy scheduler next to the watchdog (TONYPI_AUTONOMY=0 turns it off)."""
        if os.environ.get("TONYPI_AUTONOMY", "1") == "0":
            return None
        try:
            from tonypi.voice.autonomy import Autonomy

            self.autonomy = Autonomy(self)
        except Exception as e:
            log.warning("autonomy unavailable: %s", e)
            return None
        return asyncio.create_task(self.autonomy.run())

    async def shutdown(self) -> None:
        """Before the app-server goes away (GPT-Live closed, voice restart): end a running autonomy session."""
        if self.autonomy is not None and self.autonomy.session:
            try:
                await asyncio.wait_for(self.autonomy.end("voice restart"), 15)
            except Exception as e:
                log.warning("ending the autonomy session: %s", e)

    def quiet_s(self) -> float:
        return time.monotonic() - max(self.last_user_speech_t, self.last_input_t, self.l_turn_started,
                                      self.l_last_item)

    def l_busy(self) -> bool:
        return self.l_turn is not None

    def body_task_running(self) -> bool:
        return any(w["status"] == "running" and w["uses_body"] for w in self.workers.values())

    def session_running(self) -> bool:
        """False once the session is over (its goal ended, or no turn for IDLE_END_S); the scheduler then calls
        end_session, which cleans up (goal paused if still active, turn interrupted, body stopped) and logs it."""
        a = self.auto
        if not a or a.get("closed") or a.get("over"):
            return False
        if a.get("status") not in (None, "active"):
            a["over"] = f"goal {a['status']}"
            return False
        if a.get("turn") is None and time.monotonic() - a["last"] > IDLE_END_S:
            a["over"] = "idle"
            return False
        return True

    async def start_session(self, goal: dict, objective: str, body_ok: bool, budget_tokens: int) -> str:
        cfg = {"model_reasoning_effort": AUTONOMY_EFFORT, "model_reasoning_summary": "concise",
               "service_tier": SERVICE_TIER, "mcp_servers.tonypi.disabled_tools": ["update_myself"]}  # his human asks for that
        if not body_ok:  # the body gates failed: no motion tools at all this session
            cfg["mcp_servers.tonypi.disabled_tools"] = BODY_TOOLS
        r = await self._rpc("thread/start", {
            "cwd": REPO, "model": DEEP.model, "sandbox": "danger-full-access", "approvalPolicy": "never",
            "ephemeral": False, "serviceName": "tonypi-autonomy", "serviceTier": SERVICE_TIER,
            "developerInstructions": _instructions("codex_autonomy.md", _mem("memory_snapshot")), "config": cfg},
            timeout=60)
        thread = r["thread"]["id"]
        self.auto = {"thread": thread, "turn": None, "goal_id": goal.get("id"), "title": goal.get("title", ""),
                     "status": None, "last": time.monotonic(), "t0": time.time(), "tokens": 0, "body_ok": body_ok}
        await self._rpc("thread/goal/set", {"threadId": thread, "objective": objective, "tokenBudget": budget_tokens})
        ctx = {"session": {"kind": "application", "value": (
            f"Autonomy session on goal {goal.get('id')}, started {time.strftime('%a %H:%M')}. Body "
            f"{'available' if body_ok else 'NOT available (motion tools are off)'}. When the owner talks to Tony this "
            "session is paused and the body stopped; nothing is lost if the ledger is up to date.")}}
        try:
            t = await self._rpc("turn/start", {"threadId": thread, "effort": AUTONOMY_EFFORT, "additionalContext": ctx,
                                               "input": [{"type": "text", "text": "Begin. Work toward the goal; keep "
                                                          "the ledger updated."}]}, timeout=60)
            self.auto["turn"] = self.auto["turn"] or (t.get("turn") or {}).get("id")
        except Exception as e:  # Codex may already have started a goal turn by itself
            log.warning("autonomy turn/start: %s", e)
        log.info("autonomy session %s on %s (body=%s, budget %dk)", thread, goal.get("id"), body_ok,
                 budget_tokens // 1000)
        return thread

    async def end_session(self, reason: str) -> None:
        """Every way a session ends comes through here. The body first, at once: the preempt mark (a learning batch
        of this session stops before its next move and skips its closing settle / get_up) and a tonyd stop (no
        latch), unless L already has a turn (the owner is being served: L's moves preempt the session's, and a stop
        now could cut one off). In parallel: pause the goal if it is still active (else Codex continues it on an
        untracked thread) and interrupt the running turn."""
        a = self.auto
        if not a or a.get("closed") or a.get("ending"):
            return
        a["ending"] = True
        stop = None
        if a.get("body_ok"):
            owner_t = time.time() - (time.monotonic() - self.l_turn_started) if self.l_busy() else time.time()
            try:
                _mark_preempt(owner_t)
            except Exception as e:
                log.warning("autonomy preempt mark: %s", e)
            if not self.l_busy():
                stop = asyncio.create_task(asyncio.to_thread(self._stop_body))
        calls = []
        if a.get("status") in (None, "active"):
            calls.append(self._rpc("thread/goal/set", {"threadId": a["thread"], "status": "paused"}, timeout=5))
        if a.get("turn"):
            calls.append(self._rpc("turn/interrupt", {"threadId": a["thread"], "turnId": a["turn"]}, timeout=5))
        for r in await asyncio.gather(*calls, return_exceptions=True):
            if isinstance(r, BaseException):
                log.warning("autonomy end (%s): %s", reason, r)
        if stop is not None:
            await stop
        self._auto_closed(a.get("over") or reason)

    @staticmethod
    def _stop_body() -> None:
        """tonyd stop without the latch, whether or not a job runs right now (a learning batch is idle between its
        moves; the preempt mark stops it there)."""
        try:
            from tonypi.tonyd.client import TonydClient

            c = TonydClient()
            try:
                c.stop(latch=False)
            finally:
                c.close()
        except Exception as e:
            log.warning("autonomy body stop: %s", e)

    def _auto_closed(self, reason: str) -> None:
        a = self.auto
        if not a or a.get("closed"):
            return
        a["closed"] = True
        last = self.last_message.get(a["thread"], "")
        remember_event("task", f"Worked alone on {a['goal_id']} {a['title']} ({reason}): {last[:400] or 'no report'}", {
            "goal": a["goal_id"], "start": round(a["t0"]), "tokens": a.get("tokens", 0)}, 2, src="autonomy")
        log.info("autonomy session on %s ended: %s", a["goal_id"], reason)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self.tid:
            loop.create_task(self._inject(
                self.tid, f"Your autonomy session on {a['goal_id']} '{a['title']}' ended ({reason}). Its last "
                f"message: {last[:600] or '-'} (details: `tony goal list`, `tony history --today`)."))

    def tokens_used_today(self) -> int:
        return self.auto_tokens

    async def rate_limits(self) -> dict | None:
        return await self._rpc("account/rateLimits/read", None, timeout=10)

    def tonyd_state(self) -> dict | None:
        try:
            from tonypi.tonyd.client import TonydClient

            c = TonydClient()
            try:
                return c.state()
            finally:
                c.close()
        except Exception:
            return None
