"""One door to Tony's body, for any brain.

    body = BodyClient()
    body.act("wave")                         # under way within 5 ms; returns its job
    body.act("walk_forward", 2, wait=True)   # returns when it is over
    body.look(tilt=-20)
    body.stop()
    body.now()                               # BodyState from shared memory, no request
    body.context()                           # the body in a few words, for a model's prompt
    body.picture("head")                     # JPEG of the newest frame
    body.look_around()                       # his head turns left and right: one wide JPEG of the room
    body.turn(90)                            # to the left, by his gyro; face() = to whoever is there
    body.come(); body.go_back()              # up to somebody; back to his place

A live voice model gets `body.tool_schemas("gemini")` (or "openai", "anthropic") and each of its calls is answered by
`body.call_tool(name, args)`, which returns a small dict and never raises. What the body does later (it fell, somebody
lifted it, the move ended) arrives as events: `bus.subscribe("moved", "fell", "felt")`.

Every guard stays in tonyd: a move this client asks for can still be refused, stopped or overruled there.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import socket
import time
from dataclasses import asdict, dataclass

from tonypi.core import bus
from tonypi.core.feed import BodyFeed, BodyState, Eye
from tonypi.core.paths import run_dir
from tonypi.tonyd.client import TonydClient, TonydError

BodyError = TonydError
EYE_AGE_S = {"head": 2.0}  # other eyes come over the network, seconds late
MOVES_S = 30.0  # the list of moves is asked again after this long, or when a move was saved
DESK_CM = 35.0  # so far "plenty" of free floor goes at least, as the desk camera's look counts it (home/judge.py)
LOOKS = {"ahead": (0, 0), "up": (None, 20), "down": (None, -30), "left": (30, None), "right": (-30, None)}
WAYS = {"walk_forward": "forward", "walk_backward": "back", "step_left": "left", "step_right": "right"}
SEEN_S = 300  # a look from the desk is good for a walk so long, and for a turn six times as long
POWER = ((12_200, "full"), (11_500, "good"), (11_100, "getting low"), (10_900, "low"), (1, "too low to move"))


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    properties: dict
    required: tuple[str, ...]

    @property
    def schema(self) -> dict:
        return {"type": "object", "properties": self.properties, "required": list(self.required)}


class LabClient:
    """The Motion Lab: what would happen if? Its simulator runs in one process (tonypi-lab.service) for everybody."""

    def __init__(self, path: str | None = None) -> None:
        self._path = path

    @property
    def path(self) -> str:
        """Looked up at each call: the run dir may not be there yet when this client is made."""
        return str(self._path or run_dir() / "lab.sock")

    def call(self, op: str, timeout: float = 60.0, **params) -> dict:
        """BodyError with the lab's reason when it refuses."""
        conn = http.client.HTTPConnection("lab", timeout=timeout)
        conn.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.sock.settimeout(timeout)
        try:
            conn.sock.connect(self.path)
            conn.request("POST", f"/{op}", json.dumps(params), {"Content-Type": "application/json"})
            reply = json.loads(conn.getresponse().read())
        except (OSError, ValueError, http.client.HTTPException) as e:
            raise BodyError(f"the Motion Lab does not answer at {self.path} ({e})") from e
        finally:
            conn.close()
        if "error" in reply:
            raise BodyError(reply["error"])
        return reply

    def moves(self) -> list[dict]:
        """Self-made moves: designed with a brain, or dreamed."""
        return self.call("moves", timeout=5)["moves"]

    def try_move(self, move: dict | str, run: bool = False) -> dict:
        """Play a move (JSON, or the name of a saved one) in the simulator from the pose he is in now, also in a dozen
        other likely worlds. run: and on the body right after, when it holds up."""
        return self.call("try", timeout=90, run=run, **({"name": move} if isinstance(move, str) else {"move": move}))

    def run(self, name: str, wait: bool = True) -> dict:
        """A saved move on the body, if it holds up in the simulator from where he is now."""
        return self.call("run", timeout=90, name=name, wait=wait)

    def save(self, move: dict, note: str = "") -> dict:
        return self.call("save", move=move, note=note)

    def dream(self, about: str | None = None, seconds: float = 60, idea: dict | None = None) -> dict:
        """Think about one kind of move now (crouch, turn_left, left_foot_up ...), or about an idea."""
        return self.call("dream", timeout=10, about=about, seconds=seconds, idea=idea)

    def dreams(self, since: float | None = None) -> dict:
        """What he dreams and has dreamed up. since (epoch seconds): `lately` says how much he has tried since then and
        what is new."""
        return self.call("dreams", timeout=5, since=since)

    def practise(self, minutes: float | None = None, keep_on: bool = False) -> dict:
        """Do on the body what he has only dreamed so far, the gentle things first (lab/practice.py), in the background and
        for 5 minutes, or until somebody asks for something else. keep_on: every ten minutes what he has dreamed since,
        until he is told to stop or the time is up. `practised` events say how it went."""
        return self.call("practise", timeout=30, minutes=minutes, keep_on=keep_on)


class BodyClient:
    def __init__(self, sock: str | None = None) -> None:
        self.tonyd = TonydClient(sock)
        self.lab = LabClient()
        self.feed = BodyFeed()
        self._moves: tuple[float, list[dict]] = (-1e9, [])
        self._asides: list[str] = []  # gestures for while he talks
        self._about: dict[str, str] = {}  # what he can dream about; empty while the lab is not running

    def close(self) -> None:
        self.tonyd.close()

    # ---- acting -----------------------------------------------------------------------------------------------------

    def act(self, move: str, count: int = 1, wait: bool = False, timeout: float = 120.0, label: str | None = None,
            hold_s: float = 0.0) -> dict:
        """Do a move by name; it takes over from a running one. BodyError says why it may not. A move he made up, which his
        body does not know, is simulated first, from where he is now (about 0.3 s). hold_s: more is to come, so he stays
        that long as he ends it before he goes back to how he stands around. The job's "ms": about how long it takes."""
        try:
            return self.tonyd.call("act", timeout=timeout + 5 if wait else 5, move=move, count=count, wait=wait,
                                   wait_s=timeout, label=label, hold_s=hold_s)["job"]
        except BodyError:
            own = next((m for m in self.moves() if m["name"] == move and m["source"] == "self-made"), None)
            if own is None:
                raise
        got = self.lab.run(move, wait=wait)
        if not got["executed"]:
            raise BodyError(f"{move} would not work from here: {got['simulation']['verdict']}")
        return got["body"]["job"] if wait else {"id": None, "skill": move, "state": "running", "ms": own["ms"]}

    def aside(self, move: str) -> float:
        """One of `asides()`, by the way: only when his body has nothing else to do, and whatever he is asked for takes
        over from it. "stand" ends one early. It is no event and no job. Returns the seconds it takes; BodyError = not
        now."""
        return self.tonyd.call("aside", timeout=2, move=move)["ms"] / 1000

    def asides(self) -> list[str]:
        """Small gestures for while he talks. No brain has to know them, so they are not among his `moves`."""
        self.moves()
        return self._asides

    def keep_stance(self) -> dict:
        """He stands from now on as somebody's hands have put him, whenever he has nothing to do. Nothing moves for it, and
        a stop is not in its way. When only gestures of his own moved him since, it is the pose before them. Answers
        within half a second: {"tilt_deg", "since": when he stood like that, "changed": {"joint", "deg"}, the biggest
        difference to how he stood until now}. BodyError: why not like this."""
        return self.tonyd.call("stance", timeout=5)["stance"]

    def forget_stance(self) -> dict:
        """Back to the stance he had before that, or to bent knees: {"now": which}."""
        return self.tonyd.call("stance", timeout=5, forget=True)["stance"]

    def stop(self, latch: bool = False) -> None:
        """Stand still now. latch: and refuse to move until `unlatch` (the human said stop)."""
        self.tonyd.stop(latch=latch)

    def unlatch(self) -> None:
        """Only when the human asks for a move again."""
        self.tonyd.unlatch()

    def look(self, pan: float | None = None, tilt: float | None = None, stays: bool = False) -> dict:
        """Turn the head there in careful small steps; None leaves an axis alone. Returns the angles it goes to. A glance
        to the side is over after 8 s; stays: somebody asked for it, so he looks there for a minute."""
        return self.tonyd.call("head", pan_deg=pan, tilt_deg=tilt, stays=stays)["head_deg"]

    def explore_neck(self, side: str) -> None:
        """Find out how far his head goes to that side ("left" or "right"), at most 40 degrees, each small step checked
        with the camera. Returns at once; some 15 s later the event `looked` has `explored`, `range_deg` and `why` it
        did not work out. Only when his human asks for it, one side after the other with a rest in between."""
        self.tonyd.call("head", explore=side)

    def free_neck(self) -> list[str]:
        """Only when his human has just said that they have looked at his neck and that it is free: nothing else takes the
        lock off a neck that did not follow. He tries it in small steps, each one checked with the camera, and looks ahead;
        what still does not follow is locked again. Returns at once what was locked ("tilt", "pan"); a few seconds later
        the event `looked` has `freed` and, when it did not work out, `why`."""
        return self.tonyd.call("head", free=True)["was_locked"]

    # ---- knowing ----------------------------------------------------------------------------------------------------

    def now(self) -> BodyState | None:
        """The newest body sample (at most 10 ms old), or None when tonyd is not running."""
        return self.feed.latest(max_age=1.0)

    def moves(self) -> list[dict]:
        """Every move he knows, with those he made up himself: name, description, ok, and why not when it is not ok.
        "went" says how often his body has done exactly this move ("done") and how often it has thrown him over ("fell");
        without it he has never tried."""
        now, (asked, rows) = time.monotonic(), self._moves
        if now - asked > MOVES_S or bus.recent("skill_saved", "moved", n=1, max_age_s=now - asked):
            rows = self.tonyd.call("moves")["moves"]
            self._asides = [m["name"] for m in rows if m.get("aside") and m["ok"]]
            rows = [m for m in rows if not m.get("aside")]
            try:
                own, known, self._about = self.lab.moves(), {m["name"] for m in rows}, self.lab.dreams()["about"]
            except BodyError:
                own, self._about = [], {}
            rows += [{"name": m["name"], "description": m["description"], "ok": m["ok"], "ms": m["duration_ms"],
                      "source": "self-made", **({} if m["ok"] else {"why": "it did not hold up in the simulator"}),
                      **({"went": {"done": t["ok"], "fell": t["failed"]}} if any((t := m["trials"]).values()) else {})}
                     for m in own if m["name"] not in known]
            self._moves = (now, rows)
        return rows

    def picture(self, eye: str = "head", max_side: int | None = None) -> bytes | None:
        """The newest frame of an eye as JPEG, or None when there is no recent one."""
        frame = Eye(eye).latest(max_age=EYE_AGE_S.get(eye, 10.0))
        return None if frame is None else frame.jpeg(max_side=max_side)

    def look_around(self) -> dict:
        """The room in one wide picture with a scale in degrees. His head turns to the left, to the right and back, about
        10 s; while his neck may not turn, all of him does, 33 s, and sees further (motion/around.py). {"jpeg", "shows":
        how far it reaches, "why": what kept him from seeing more, or None}. BodyError when he saw nothing."""
        import cv2

        from tonypi.motion.around import SIDE_DEG, look_around

        got = look_around(self)
        if (wide := got.wide) is None:
            raise BodyError(got.why)
        left, right = (max(way * v.heading for v in got.views) + SIDE_DEG for way in (1, -1))
        return {"jpeg": cv2.imencode(".jpg", wide, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes(), "why": got.why,
                "shows": f"the room from {left:.0f} degrees to the left to {right:.0f} to the right"}

    # He goes on until he is there or something ends it: a stop, another request, a fall, his cables. "why" says what kept
    # him from it, or None (motion/around.py, motion/going.py).

    def turn(self, deg: float) -> dict:
        """On the spot, so many degrees by his gyro, + = left, right to about 9: some 9 s for 45. {"turned_deg", "why"}."""
        from tonypi.motion.around import turn_by

        turned, why = turn_by(self, deg)
        return {"turned_deg": turned, "why": why}

    def face(self, x: float | None = None) -> dict:
        """To somebody, best to one who looks at him. Nobody ahead: he looks to the left and to the right, up to 40 s.
        x: where in his picture they were a moment ago, from 0, left, to 1. {"found", "person", "turned_deg", "why"}."""
        from tonypi.motion.around import face

        return _plain(face(self, _who, x))

    def come(self, x: float | None = None) -> dict:
        """Up to them, and he stops 70 cm in front of them: up to two minutes. While his cables hold him, he first looks at
        the floor before his feet and walks only as far as it is free. {"there", "walked_cm", "person", "why"}."""
        from tonypi.motion.going import TURN, come

        return _plain(come(self, _who, x, lambda: self._may_go(TURN), self._ahead))

    def go_back(self) -> dict:
        """To where his cables were laid out or somebody set him down, looking the way he did there, as he reckons it.
        Answers like `come`."""
        from tonypi.motion.going import go_back

        return _plain(go_back(self))

    def _ahead(self, turning):
        """The free floor in front of him (motion/way.py). Only where he cannot see it himself the desk camera is asked."""
        from tonypi.motion import way

        if not self.tonyd.state()["tether"]["on"]:
            return way.Free()
        try:
            return way.ahead(turning)
        except BodyError as e:
            try:
                self._may_go("walk_forward")
            except BodyError as desk:
                raise BodyError(f"{e}, and {desk}") from desk
            return way.Free(DESK_CM)

    def _may_go(self, move: str) -> None:
        """BodyError when the desk camera sees no room for a walk that way, or cables that a turn would pull at
        (docs/HOME.md). A yes may be some minutes old, before a no he has it look again. A turn waits for no first look."""
        from tonypi.home import desk

        if not self.tonyd.state()["tether"]["on"]:
            return
        way, asked = WAYS.get(move), time.time()
        try:
            at = desk.where(max_age_s=SEEN_S) if way else desk.where(wait_s=0, max_age_s=6 * SEEN_S)
        except desk.HomeError as e:
            if way is None:
                return
            raise BodyError(f"nobody sees from outside whether I may walk: {e}") from e
        if _against(at, way) and at["age_s"] > time.time() - asked:
            with contextlib.suppress(desk.HomeError):  # then the old look has to do
                at = desk.where()
        if why := _against(at, way):
            raise BodyError(f"I may not {f'walk {way}' if way else 'turn'} now: {why}")
        if way and not at["reckoned"]:
            self.tonyd.call("tether", seen=True)

    def context(self) -> str:
        """The body in two or three short sentences."""
        s = self.now()
        if s is None:
            return "Your body does not answer right now."
        pose = ("lying down" if s.lying else f"leaning over by {s.tilt:.0f} degrees" if s.tilt >= 20 else
                "kneeling, with both hands free" if s.kneeling else
                "sitting on the floor, leaning on both hands" if s.sitting else "standing")
        doing = f"doing {s.move}" if s.busy else "being handled by someone" if s.held else "still"
        power = next((word for mv, word in POWER if s.battery_mv >= mv), "unknown")
        out = [f"You are {pose}, {doing}{', and you were told to stop' if s.latched else ''}.",
               f"Battery {s.battery_mv / 1000:.1f} V ({power})" + (f", hottest joint {hot} C." if (hot := max(s.temps)) else ".")]
        if last := bus.recent("moved", "fell", "felt", n=1, max_age_s=60):
            ev = last[0]
            what = ev.data.get("text") or (f"Your last move, {ev.data.get('move')}, ended: {ev.data.get('result')}"
                                           + (f" ({ev.data['error']})" if ev.data.get("error") else "") + ".")
            out.append(f"{ev.age():.0f} s ago: {what}")
        return " ".join(out)

    # ---- for models that call functions -----------------------------------------------------------------------------

    def tools(self) -> dict[str, Tool]:
        can = {m["name"]: m.get("description", "") for m in self.moves() if m.get("ok")}
        known = "; ".join(f"{name}: {text}" if text else name for name, text in can.items())
        kinds = "; ".join(f"{name}: {text}" for name, text in self._about.items())
        dream = Tool("daydream", "Work on a new move in your head while your body rests: you imagine thousands of ways, and "
                     f"one that works becomes a move of yours. You can think about: {kinds}", {
                         "about": {"type": "string", "enum": sorted(self._about)}}, ("about",))
        practise = Tool("practise", "Do with your real body what you have only dreamed so far, the gentle things first. What "
                        "works is yours, what tips you over twice you give up. Anything else you do ends it. Nothing on the "
                        "list means: dream first.", {
                            "minutes": {"type": "integer", "minimum": 1, "maximum": 480, "description": "Only when they say "
                                        "how long. Otherwise it is 5, or until you are told to stop."},
                            "keep_on": {"type": "boolean", "description": "For \"keep trying new things until I stop you\": "
                                        "then you also try what you dream meanwhile, about every ten minutes."}}, ())
        return {t.name: t for t in (
            *([dream, practise] if self._about else []),
            Tool("act", "Do something with your body, now. It starts at once and takes over from what you were doing. "
                 f"Your moves: {known}", {
                     "move": {"type": "string", "enum": sorted(can) or ["none"]},
                     "count": {"type": "integer", "minimum": 1, "maximum": 5,
                               "description": "Steps or repeats of walking and turning moves."}}, ("move",)),
            Tool("stop", "Stand still at once and do not move again until your human asks you to.", {}, ()),
            Tool("look", "Turn your head.", {"to": {"type": "string", "enum": list(LOOKS)}}, ("to",)),
            Tool("see", "Take a look: the newest picture from one of your eyes.", {
                "eye": {"type": "string", "enum": ["head", "around", "desk"],
                        "description": "head: what is in front of you. around: the room in one wide picture; your head "
                                       "turns left and right for it, about 10 s. desk: yourself, seen from the desk camera."}},
                 ()),
            Tool("feel", "How your body is: posture, battery, heat, what just happened to it.", {}, ()))}

    def tool_schemas(self, style: str = "openai") -> list[dict]:
        """Function definitions in the shape of "openai" (Realtime and Responses), "gemini" or "anthropic"."""
        out = []
        for t in self.tools().values():
            if style == "openai":
                out.append({"type": "function", "name": t.name, "description": t.description, "parameters": t.schema})
            elif style == "gemini":
                out.append({"name": t.name, "description": t.description, "parameters_json_schema": t.schema})
            elif style == "anthropic":
                out.append({"name": t.name, "description": t.description, "input_schema": t.schema})
            else:
                raise ValueError("style: openai, gemini or anthropic")
        return out

    def call_tool(self, name: str, args: dict | None = None) -> dict:
        """Answer a model's function call: {"ok": true, ...} or {"ok": false, "why": ...}. `see` puts JPEG bytes in
        "jpeg"; how a picture is handed over differs per model, so that is up to the caller."""
        try:
            if (run := getattr(self, f"_tool_{name}", None)) is None:
                raise ValueError(f"there is no tool {name}")
            return {"ok": True, **run(**(args or {}))}
        except (BodyError, OSError, ValueError, TypeError) as e:
            return {"ok": False, "why": str(e)}

    def _tool_act(self, move: str, count: int = 1) -> dict:
        job = self.act(move, int(count))
        return {"doing": move, "job": job.get("id"), **({"takes_about_s": round(ms / 1000, 1)} if (ms := job.get("ms")) else {}),
                **({"note": job["note"]} if job.get("note") else {})}

    def _tool_daydream(self, about: str) -> dict:
        self.lab.dream(about)
        return {"thinking_about": about, "for_about_s": 60}

    def _tool_practise(self, minutes: int | None = None, keep_on: bool = False) -> dict:
        got = self.lab.practise(minutes, bool(keep_on))
        then = {"after_that": "every ten minutes what you have dreamed meanwhile, until you are told to stop"}
        return {"will_try": got["moves"], "for_minutes_at_most": got["minutes"] and round(got["minutes"])} | (
            then if got.get("keeps_on") else {})

    def _tool_stop(self) -> dict:
        self.stop(latch=True)
        return {"stopped": True}

    def _tool_look(self, to: str) -> dict:
        return {"head_deg": self.look(*LOOKS[to], stays=True)}

    def _tool_feel(self) -> dict:
        return {"body": self.context()}

    def _tool_see(self, eye: str = "head") -> dict:
        if eye == "around":
            return {"eye": eye, "age_s": 0.0, **self.look_around()}
        frame = Eye(eye).latest(max_age=EYE_AGE_S.get(eye, 10.0))
        if frame is not None:
            return {"eye": eye, "age_s": round(frame.age(), 1), "jpeg": frame.jpeg()}
        if eye != "desk":
            raise ValueError(f"no picture from the {eye} camera right now")
        from tonypi.home import desk  # nobody was watching: open the camera, which takes up to half a minute

        try:
            got = desk.get("picture", wait=30)
        except desk.HomeError as e:
            raise ValueError(str(e)) from e
        return {"eye": eye, "age_s": float(got.headers["x-age-s"]), "jpeg": got.data}


def _against(at: dict, way: str | None) -> str:
    """What a look from the desk (home.desk.where) says against a walk that way, or against a turn on the spot (None)."""
    if way is None:
        near = at["cables"] in ("tight", "under his feet") or at["somebody"] == "within his reach"
        return at["why_not"] if near else ""
    if not at["may_walk"]:
        return at["why_not"]
    floor = at["room"].get(way, "unclear")
    return "" if floor == "plenty" else f'the free floor there, seen from the desk, is "{floor}"'


def _plain(got) -> dict:
    return {k: round(v) if isinstance(v, float) else v for k, v in asdict(got).items()}


def _who(jpeg: bytes):
    """Who is in this picture, and where?"""
    from tonypi.companion.sight import look
    from tonypi.mind.models import NoModel

    try:
        return look(jpeg)
    except NoModel as e:
        raise BodyError(f"I can't make out who is there: {e}") from e
