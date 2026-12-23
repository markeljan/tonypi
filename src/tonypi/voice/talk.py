"""A voice with a head of its own: one live model that hears the room, answers in his voice and moves his body.

`Talk` is everything such a conversation needs whatever the provider is: who he is and what he knows (the prompt), what
he can do (the tools and their answers) and what is said going into the memory. eleven.py and gemini_live.py add the wire.

The model answers at once and by itself. What needs more thought it hands to the deep brain (`think`, live.py) and goes on
talking; the answer is spoken when it comes. Two things never depend on it: "stop" (the companion engine reads along and
stops the body itself) and the words he has to say exactly (`say`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Coroutine

from tonypi.core.client import BodyClient, BodyError
from tonypi.mind import models, soul
from tonypi.mind import tools as memory_tools
from tonypi.mind.memory import working_memory
from tonypi.mind.tools import Tool
from tonypi.voice.audio import NEVER
from tonypi.voice.hands import Hands

log = logging.getLogger("tonypi.voice.talk")

MEMORY_CHARS = 8000  # of memory in the prompt; `recall` finds the rest
LESSONS = 4  # of what he has learned about himself: the deep half needs all of it, a conversation hardly any
LOOK_S = 15  # a look may take this long

_S = {"type": "string"}
# His own tools. The moves are named in the prompt, not here: they change, and some providers keep a tool as it was
# registered. tonyd refuses what he cannot do and says why.
TOOLS: dict[str, Tool] = {t.name: t for t in (
    Tool("act", "Do something with your body, now. It starts at once and takes over from what you were doing. It answers "
         "when the move has started, not when it is over.",
         {"move": {**_S, "description": "The name of one of your moves, exactly as listed in your instructions."},
          "count": {"type": "integer", "description": "How many steps or repeats, 1 to 5, for walking and turning."},
          "then": {"type": "array", "description": "What to do after it, when you are asked for more than one thing: moves "
                                                   "in their order, each one when the one before it is over.",
                   "items": {**_S, "description": "The name of a move, for walking and turning with the number of steps: "
                                                  "\"turn_left 3\"."}}},
         ("move",), None),
    Tool("stop", "Stand still at once, and do not move again until your human asks you to.", {}, (), None),
    Tool("look", "Turn your head.", {"to": {**_S, "enum": ["ahead", "up", "down", "left", "right"],
                                            "description": "Which way."}}, ("to",), None),
    Tool("see", "Look through one of your eyes. Always do this before you say what you see.",
         {"question": {**_S, "description": "What you want to know about the picture."},
          "eye": {**_S, "enum": ["head", "desk"], "description": "head: what is in front of you (the usual one). desk: "
                                                                 "yourself and the room, seen from the desk camera."}},
         ("question",), None),
    Tool("feel", "How your body is right now: posture, battery, heat, and what just happened to it.", {}, (), None),
    *memory_tools.TOOLS.values(),
    Tool("daydream", "Try out ways to move in your head for a minute while your body rests. One that works becomes a move "
         "of yours; you will notice when it does.",
         {"about": {**_S, "description": "What kind of move, exactly as listed in your instructions."}}, ("about",), None),
    Tool("think", "Give something to your slower, deeper mind and go on talking: anything you are not sure of, facts, "
         "news, weather, the web, plans, your own code, your phone, the house, learning a new move, long work. You will "
         "hear yourself say the answer when it is ready.",
         {"task": {**_S, "description": "The whole task in plain words, with what your human said and wants to have at "
                                        "the end."}}, ("task",), None),
)}
SEE = "This is what your {eye} camera shows, {age:.0f} s ago. {question} Answer in one or two plain sentences. Say only what " \
      "can really be seen, and say so when it cannot be told."
MAKERS_NOTE = re.compile(r"\s*(\((?:[^()]|\([^()]*\))*\)|;.*|\.$)")  # in a move's description, not for him


def mirrored(text: str) -> str:
    return re.sub(r"(?<![a-z])(left|right)(?![a-z])", lambda m: "right" if m[0] == "left" else "left", text)


def worth_telling(rows: list[dict]) -> list[dict]:
    """The moves without the recordings from the factory, of which nobody has written down what they look like. Of a row
    he dreamed up ("left_foot_up_7cm", "..._8cm") the smallest, the middle and the largest."""
    out, series = [], {}
    for m in rows:
        if n := re.fullmatch(r"(\w+_)(\d+)(cm|deg)", m["name"]):
            series.setdefault((n[1], n[3]), []).append((int(n[2]), len(out)))
        out.append(None if m["name"].startswith("factory_") else m)
    for row in map(sorted, series.values()):
        for _, i in set(row) - {row[0], row[len(row) // 2], row[-1]}:
            out[i] = None
    return [m for m in out if m]


def moves_text(body: BodyClient) -> str:
    try:
        rows, dream = body.moves(), body.tools().get("daydream")
    except (BodyError, OSError):
        return "# Your moves\n\nYour body does not answer right now, so you cannot move."
    # there is one way up for each side he can lie on, and the body knows best which one it is
    up = {"name": "get_up", "description": "from lying to standing",
          "ok": any(m.get("ok") for m in rows if m["name"].startswith("get_up"))}
    rows = [up, *(m for m in worth_telling(rows) if not m["name"].startswith("get_up"))]
    told: dict[str, str] = {}
    can = []
    for name, text in ((m["name"], MAKERS_NOTE.sub("", m.get("description") or "")) for m in rows if m.get("ok")):
        told[name], twin = text, mirrored(name)
        if text and twin != name and told.get(twin) == mirrored(text):
            text = "the other side"
        can.append(name + (f" ({text})" if text and text != name.replace("_", " ") else ""))
    cannot = [m["name"] for m in rows if not m.get("ok")]
    return ("# Your moves\n\nFor `act`: " + (", ".join(can) or "none") + "." +
            (f"\nNot possible right now: {', '.join(cannot)}." if cannot else "") +
            (f"\n\nFor `daydream`: {', '.join(dream.properties['about']['enum'])}." if dream else ""))


class Talk:
    """One conversation. Subclasses give it a wire: _open, _close, _send_audio, _tell, _answer, say."""

    REPLAY = {"lead": 0, "speed": 3.0}  # how the held microphone goes in (audio.release_hold)
    BATCH = 2  # 20 ms chunks sent together
    MORE = ""  # what only this voice has to be told

    def __init__(self, brain, route: models.Route) -> None:
        self.brain, self.hub, self.audio, self.route = brain, brain.hub, brain.audio, route
        self.body = BodyClient()
        self.hands = Hands(self.body, lambda: self.audio.voice_until - time.monotonic())
        self.over = asyncio.Event()  # it ended, whoever ended it
        self.calls = 0  # tool calls being answered
        self.jobs: set[int] = set()  # moves this conversation started
        self.row: tuple[int | None, str, list[str]] = (None, "", [])  # the move he is doing: job, name, what comes after it
        self.dreaming = ""  # the kind of move he was asked for and has not found yet
        self.asked_t = NEVER  # when it last got words to answer
        self.saying = ""  # his answer, on its way through the loudspeaker
        self._tasks: set[asyncio.Task] = set()

    # ---- the wire ------------------------------------------------------------------------------------------------

    async def _open(self, prompt: str) -> None:
        raise NotImplementedError

    async def _close(self) -> None:
        raise NotImplementedError

    async def _send_audio(self, pcm: bytes) -> None:
        raise NotImplementedError

    async def _tell(self, text: str, answer: bool) -> None:
        raise NotImplementedError

    async def _answer(self, call_id: str, name: str, result: dict) -> None:
        raise NotImplementedError

    async def say(self, text: str) -> None:
        """Exactly these words, aloud."""
        raise NotImplementedError

    # ---- its life ------------------------------------------------------------------------------------------------

    async def start(self, why: str = "") -> None:
        """Returns when it hears the microphone; raises when it cannot be had."""
        await self._open(await asyncio.to_thread(self.prompt, why))
        self.go(self._listen_to_mic())

    async def close(self) -> None:
        self.over.set()
        self._was_said()
        self.hands.end()
        for t in list(self._tasks):
            t.cancel()
        try:
            await self._close()
        except Exception as e:
            log.info("closing the voice: %s", e)
        self.body.close()

    def go(self, work: Coroutine) -> None:
        """Do something next to the conversation, and end with it."""
        t = asyncio.create_task(work)
        self._tasks.add(t)
        t.add_done_callback(self._done)

    def _done(self, t: asyncio.Task) -> None:
        self._tasks.discard(t)
        if not t.cancelled() and (e := t.exception()) is not None and not self.over.is_set():
            log.warning("the voice broke off: %s: %s", type(e).__name__, e)
            self.over.set()

    async def _listen_to_mic(self) -> None:
        while not self.over.is_set():
            await self._send_audio(b"".join([await self.audio.next_chunk() for _ in range(self.BATCH)]))

    def prompt(self, why: str = "") -> str:
        """What hardly changes comes first: providers keep the beginning of a prompt in a cache."""
        now = f"It is {time.strftime('%A %d %B %Y, %H:%M')}. {self.body.context()}"
        know = working_memory(MEMORY_CHARS, ids=True, own=LESSONS)
        return soul.prompt("voice", self.MORE, moves_text(self.body), f"# What you know now\n\n{know}" if know else "",
                           f"# Now\n\n{now}" + (f" You are listening because: {why}." if why else ""))

    async def tell(self, text: str, answer: bool = True) -> None:
        """Words that did not come through the microphone. answer: he may react to them; else he just knows."""
        if answer:
            self.asked_t = time.monotonic()
        await self._tell(text, answer)

    # ---- what is said --------------------------------------------------------------------------------------------

    def hearing(self, text: str) -> None:
        """The words so far, while someone is still talking."""
        if text := text.strip():
            self.brain.on_words(text, final=False)

    def heard(self, text: str) -> None:
        self._was_said()  # whoever answers has heard him
        if text := text.strip():
            self.brain.on_words(text, final=True)

    def says(self, text: str) -> None:
        """His answer. It counts as said when it has been heard."""
        self._was_said()
        if text := text.strip():
            self.saying = text
            self.go(self._until_heard(text))

    def no_more(self, since: float) -> None:
        """Somebody has said no more than a word or two, and nothing else since then. A voice that still waits need not."""

    def cut_off(self, text: str | None = None) -> None:
        """Somebody talked over him: stop, and only `text` of the answer was heard (None: nobody knows how much)."""
        self.audio.speaker.cut()
        self.hands.end()
        if text is not None:
            self.saying = text.strip()
            self._was_said()

    def interrupted(self) -> None:
        """The second pair of ears noticed that somebody talks over him: he stops. The clock says how far he got."""
        now, began, end = time.monotonic(), self.audio.began_t, self.audio.voice_until
        words = self.saying.split()
        if now < end:
            words = [*words[:int(len(words) * (now - began) / (end - began))], "..."]
        self.cut_off(" ".join(words))

    async def _until_heard(self, text: str) -> None:
        self.hands.begin(text)
        await asyncio.sleep(0.3)  # the sound may come a moment after the words
        while self.audio.talking:
            await asyncio.sleep(0.05)
        if self.saying is text:
            self._was_said()

    def _was_said(self) -> None:
        text, self.saying = self.saying, ""
        if text:
            self.brain.on_said(text)

    # ---- what he does --------------------------------------------------------------------------------------------

    async def call(self, call_id: str, name: str, args: dict | None) -> None:
        """Answer one tool call. Whatever goes wrong comes back as words."""
        t0, args = time.monotonic(), dict(args or {})
        self.calls += 1
        try:
            result = (await self.brain.think(str(args.get("task") or "")) if name == "think"
                      else await asyncio.to_thread(self._do, name, args))
        except Exception as e:
            log.exception("tool %s", name)
            result = {"ok": False, "why": f"{type(e).__name__}: {e}"}
        finally:
            self.calls -= 1
        log.info("%s(%s): %s in %.2f s", name, json.dumps(args)[:200], str(result)[:200], time.monotonic() - t0)
        await self._answer(call_id, name, result)

    def _do(self, name: str, args: dict) -> dict:
        if name in memory_tools.TOOLS:
            return {"ok": True, "result": memory_tools.call(name, args)}
        if name == "act":
            self.hub.wait_unlatched()
            return self._act(str(args.get("move") or ""), args.get("count"), [str(s) for s in args.get("then") or [] if s])
        if name == "stop":
            self.row = (None, "", [])
        question = str(args.pop("question", "")) if name == "see" else ""
        got = self.body.call_tool(name, {k: v for k, v in args.items() if v not in (None, "")})
        if name == "daydream" and got["ok"]:
            self.dreaming = str(args.get("about"))
        if name == "see" and got["ok"]:
            return {"ok": True, **self.look_at(got.pop("jpeg"), question, got["eye"], got["age_s"])}
        return got

    def _act(self, move: str, count: int | None, then: list[str]) -> dict:
        """The first move begins now, the others when the one before them is over."""
        if then and (strange := {s.split(" ")[0] for s in then} - {m["name"] for m in self.body.moves()} - {"get_up"}):
            return {"ok": False, "why": f"no such move: {', '.join(strange)}"}
        self.row = (None, "", [])
        got = self.body.call_tool("act", {"move": move, **({"count": count} if count else {})})
        if got["ok"]:
            self.jobs.add(got.get("job"))
            self.row = (got.get("job"), move, then)
            got |= {"finished": False, **({"then": then} if then else {})}  # some models say "Done." when it has only begun
        return got

    def moved(self, job: int | None, move: str, result: str) -> None:
        """A move is over. The next one of the row begins, unless this one was cut short."""
        mine, name, then = self.row
        if then and (job == mine or mine is None and move == name):  # the lab does not tell the number of the job
            self.row = (None, "", [])
            if result == "done":
                self.go(self._next(then))

    async def _next(self, then: list[str]) -> None:
        name, _, count = then[0].partition(" ")
        got = await asyncio.to_thread(self._act, name, int(count) if count.isdigit() else None, then[1:])
        if not got["ok"]:
            await self.tell(f"<senses>{name.replace('_', ' ')}: did not begin. {got['why']}</senses>")

    def look_at(self, jpeg: bytes, question: str, eye: str, age_s: float) -> dict:
        """Another model looks for him: this one has no eyes."""
        return {"you_see": models.ask(SEE.format(eye=eye, age=age_s, question=question or "What is there?"), [jpeg],
                                      job="look", timeout=LOOK_S)}
