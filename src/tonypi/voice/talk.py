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
from tonypi.home import desk
from tonypi.mind import models, pictures, soul
from tonypi.mind import tools as memory_tools
from tonypi.mind.memory import working_memory
from tonypi.mind.tools import Tool
from tonypi.voice.audio import MIC_RATE, NEVER
from tonypi.voice.hands import Hands

log = logging.getLogger("tonypi.voice.talk")

MEMORY_CHARS = 8000  # of memory in the prompt; `recall` finds the rest
LESSONS = 4  # of what he has learned about himself: the deep half needs all of it, a conversation hardly any
LOOK_S = 15  # a look may take this long
CAMERA = "opening the desk camera"  # what he does before a film, in the place of a move
AROUND = "looking around"  # the same: he turns left, right and back
FILM_S = 120  # the desk camera stays open for a film
VIDEO_S = 3, 60  # a video through his own eyes: at least and at most
PAGE = "on your page, under Pictures and clips"  # the lab's dashboard, /desk/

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
                                                  "\"turn_left 3\"."}},
          "after": {"type": "boolean", "description": "true: not now but when the move that you are doing is over, for \"and "
                                                      "then ...\" while you still move."},
          "film": {"type": "boolean", "description": "true: when you are asked for a video of it. The desk camera opens "
                                                     "first, which takes up to half a minute, and then you begin."}},
         ("move",), None),
    Tool("stop", "Stand still at once, and do not move again until your human asks you to.", {}, (), None),
    Tool("look", "Turn your head.", {"to": {**_S, "enum": ["ahead", "up", "down", "left", "right"],
                                            "description": "Which way."}}, ("to",), None),
    Tool("see", "Look through one of your eyes. Always do this before you say what you see.",
         {"question": {**_S, "description": "What you want to know about the picture."},
          "eye": {**_S, "enum": ["head", "around", "desk"],
                  "description": "head: what is in front of you (the usual one). around: the whole room, when you are asked "
                                 "to look around or to find something. You turn left and right for it, which takes half a "
                                 "minute, and you will notice when it is over. desk: yourself and the room, seen from the "
                                 "desk camera."},
          "keep": {"type": "boolean", "description": "true: when you are asked to take a picture. Your human gets it."},
          "film": {"type": "integer", "description": "When you are asked for a video of your human, or of anything else in "
                                                     "front of you: how many seconds, 10 if nobody says. It runs from now "
                                                     "on while you go on talking, and you will notice when it is over."}},
         ("question",), None),
    Tool("feel", "How your body is right now: posture, battery, heat, and what just happened to it.", {}, (), None),
    *memory_tools.TOOLS.values(),
    Tool("daydream", "Try out ways to move in your head for a minute while your body rests. One that works becomes a move "
         "of yours; you will notice when it does.",
         {"about": {**_S, "description": "What kind of move, exactly as listed in your instructions."}}, ("about",), None),
    Tool("practise", "Do with your real body what you have only dreamed so far, the gentle things first. It goes on by itself "
         "for some minutes, and anything else that you do ends it. You will notice when it is over.",
         {"minutes": {"type": "integer", "description": "At most so many. 5 if nobody says."}}, (), None),
    Tool("think", "Give something to your slower, deeper mind and go on talking: anything you are not sure of, facts, "
         "news, weather, the web, plans, your own code, your phone, the house, learning a new move, long work. You will "
         "hear yourself say the answer when it is ready.",
         {"task": {**_S, "description": "The whole task in plain words, with what your human said and wants to have at "
                                        "the end."}}, ("task",), None),
)}
SEE = "This is what your {eye} camera shows, {age:.0f} s ago. {question} Answer in one or two plain sentences. Say only what " \
      "can really be seen, and say so when it cannot be told."
FILMED = "You have just taken a video of {seconds} s with the camera in your head. These are three pictures of it, from its " \
         "beginning, middle and end. {question} Answer in one or two plain sentences. Say only what can really be seen."
WIDE = "You have just turned left and right to take this one wide picture: {shows}. The scale on top says how far to your " \
       "left or right a thing is, in degrees from where you look now. {question} Answer in two or three plain sentences and " \
       "say where things are, like \"about 30 degrees to your left\". Say only what can really be seen, and say so when it " \
       "cannot be told."
BLIND = "nobody could tell you what is on it"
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
        self.calls = 0  # tools at work: so long the conversation is not closed for quiet
        self.jobs: set[int] = set()  # moves this conversation started
        self.row: tuple[int | None, str, list[str]] = (None, "", [])  # the move he is doing: job, name, what comes after it
        self.dreaming = ""  # the kind of move he was asked for and has not found yet
        self.practises_until = NEVER  # at the latest; until it is over the conversation is not closed for quiet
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
        self.loop = asyncio.get_running_loop()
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
            return self._act(str(args.get("move") or ""), args.get("count"), [str(s) for s in args.get("then") or [] if s],
                             bool(args.get("after")), bool(args.get("film")))
        if name == "stop":
            self.row = (None, "", [])
        question, keep = (str(args.pop("question", "")), args.pop("keep", False)) if name == "see" else ("", False)
        if name == "see" and (film := args.pop("film", None)):
            if args.get("eye") == "desk":
                return {"ok": False, "why": "the desk camera films you when you move: that is `act` with `film`"}
            seconds = max(VIDEO_S[0], min(VIDEO_S[1], int(film)))
            self.later(self._film(seconds, question))
            return {"ok": True, "filming": f"the next {seconds} seconds", "finished": False, "the_video_will_be": PAGE}
        if name == "see" and args.get("eye") == "around":
            self.hub.wait_unlatched()
            self.row = (None, AROUND, [])
            self.later(self._look_around(question, keep))
            return {"ok": True, "doing": AROUND, "finished": False, **({"the_picture_will_be": PAGE} if keep else {})}
        got = self.body.call_tool(name, {k: v for k, v in args.items() if v not in (None, "")})
        if name == "daydream" and got["ok"]:
            self.dreaming = str(args.get("about"))
        if name == "practise" and got["ok"]:
            if not got["will_try"]:
                return {"ok": False, "why": "there is nothing you have only dreamed so far: `daydream` first"}
            self.practises_until = time.monotonic() + 60 * got["for_minutes_at_most"] + 60  # the last one may take longer
        if name == "see" and got["ok"]:
            try:
                seen = self.look_at(got["jpeg"], question, got["eye"], got["age_s"])
            except models.NoModel:
                if not keep:
                    raise
                seen = BLIND
            if keep:
                pictures.keep(got["jpeg"], got["eye"], seen)
            return {"ok": True, "you_see": seen, **({"the_picture_is": PAGE} if keep else {})}
        return got

    def later(self, work: Coroutine) -> None:
        """What takes longer than the answer to a tool call."""
        async def whole() -> None:
            self.calls += 1
            try:
                await work
            finally:
                self.calls -= 1
        self.loop.call_soon_threadsafe(self.go, whole())

    async def news(self, text: str) -> None:
        """What has become of it, but not in the middle of a sentence."""
        await self.hub.pause()
        await self.tell(f"<senses>{text}</senses>")

    def _act(self, move: str, count: int | None, then: list[str], after: bool = False, film: bool = False) -> dict:
        """The first move begins now, after the one that he is doing, or when the camera is open that is to film it; the
        others when the one before them is over."""
        job, doing, row = self.row
        if film or after and doing:
            then = [f"{move} {count}" if count else move, *then]
        if then and (strange := {s.split(" ")[0] for s in then} - {m["name"] for m in self.body.moves()} - {"get_up"}):
            return {"ok": False, "why": f"no such move: {', '.join(strange)}"}
        if after and doing:
            self.row = (job, doing, row + then)
            return {"ok": True, "doing": doing, "finished": False, "then": row + then}
        if film:
            self.row = (None, CAMERA, then)
            self.later(self._open_camera())
            return {"ok": True, "doing": CAMERA, "finished": False, "then": then, "the_film_will_be": PAGE}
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
        if job == mine if mine else move == name:  # the lab does not tell the number of the job
            self.row = (None, "", [])
            if then and result == "done":
                self.go(self._next(then))

    async def _next(self, then: list[str]) -> None:
        name, _, count = then[0].partition(" ")
        got = await asyncio.to_thread(self._act, name, int(count) if count.isdigit() else None, then[1:])
        if not got["ok"]:
            await self.news(f"{name.replace('_', ' ')}: did not begin. {got['why']}")

    async def _open_camera(self) -> None:
        """The desk camera takes some seconds to open. Whatever he does then, the home service cuts out as a clip."""
        def wait() -> None:
            desk.post("watch", seconds=FILM_S, why="a film")
            desk.get("picture", wait=30, timeout=40)

        try:
            await asyncio.to_thread(wait)
        except desk.HomeError as e:
            self.moved(None, CAMERA, "failed")
            await self.news(f"The desk camera does not open, so you have not begun: {e}")
        else:
            self.moved(None, CAMERA, "done")

    async def _film(self, seconds: int, question: str) -> None:
        """A video of what is in front of him, with what he hears but without his own voice."""
        heard: list[tuple[float, bytes]] = []

        def listen(chunk: bytes) -> None:
            heard.append((time.monotonic(), chunk))

        def film() -> str:
            mp4, stills = pictures.film(seconds, heard, MIC_RATE)
            try:
                seen = models.ask(FILMED.format(seconds=seconds, question=question or "What happens?"), stills, job="look",
                                  timeout=LOOK_S)
            except models.NoModel:
                seen = BLIND
            pictures.keep(stills[0], "head", seen, mp4)
            return seen

        self.audio.open_listeners.append(listen)
        self.hands.still = True
        try:
            news = f"Your video is finished. It is {PAGE}. On it: {await asyncio.to_thread(film)}"
        except Exception as e:
            log.exception("a video")
            news = f"There is no video: {e}"
        finally:
            self.hands.still = False
            self.audio.open_listeners.remove(listen)
        await self.news(news)

    async def _look_around(self, question: str, keep: bool) -> None:
        """He turns left, right and back, and somebody with eyes tells him what is on the wide picture."""
        def look(got: dict) -> str:
            try:
                seen = models.ask(WIDE.format(shows=got["shows"], question=question or "What is there?"), [got["jpeg"]],
                                  job="look", timeout=LOOK_S)
            except models.NoModel:
                seen = BLIND
            if keep:
                pictures.keep(got["jpeg"], "head", f"I looked around. {seen}")
            return seen

        got, why = None, ""
        try:
            got = await asyncio.to_thread(self.body.look_around)
            why = got["why"] or ""
        except (BodyError, OSError) as e:
            why = str(e)
        if self.row[1] != AROUND:
            return  # he does something else by now
        stopped = (s := self.body.now()) and s.latched
        self.moved(None, AROUND, "done" if got and not stopped else "failed")
        if stopped:
            return
        if got:
            text = f"You have looked around. {await asyncio.to_thread(look, got)}"
            await self.news(text + (f" What kept you from seeing more: {why}" if why else ""))
        else:
            await self.news(f"You could not look around, so you have not seen anything: {why}")

    def look_at(self, jpeg: bytes, question: str, eye: str, age_s: float) -> str:
        """Another model looks for him: this one has no eyes."""
        return models.ask(SEE.format(eye=eye, age=age_s, question=question or "What is there?"), [jpeg], job="look",
                          timeout=LOOK_S)
