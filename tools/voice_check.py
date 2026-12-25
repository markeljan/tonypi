"""Talk to his voice without a robot: say a few lines to it and see how quickly he answers.

    uv run python tools/voice_check.py                           the usual lines, to the voice he would use now
    uv run python tools/voice_check.py "Teddy, wave." "Stop."    these lines
    uv run python tools/voice_check.py --voice gemini:gemini-live-1
    uv run python tools/voice_check.py --address wss://...       an ElevenLabs conversation opened elsewhere (no key needed)

The real provider and the voice service's own code, but the microphone is a recording, the loudspeaker a stop watch and
the body a stand-in that says yes to every move and moves nothing. His memory is an empty one with three made-up notes.
Times count from the end of what was said to him. What the sound card and the room add is not in them: 0.1 to 0.2 s.
"ears" is when the first word is known to the second pair of ears (they need the key): below zero is before the end.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
OWN = tempfile.TemporaryDirectory(prefix="voice-check-", dir="/tmp", ignore_cleanup_errors=True)  # /tmp: a short path
os.environ["TONYPI_BRAIN_DIR"] = os.environ["TONYPI_RUN_DIR"] = OWN.name  # never his real memory, nor his real body

from tonypi.core import bus  # noqa: E402
from tonypi.mind import models  # noqa: E402
from tonypi.mind.memory import memory  # noqa: E402
from tonypi.tonyd.head import SAYS  # noqa: E402
from tonypi.tonyd.movebook import SHIPPED  # noqa: E402
from tonypi.voice.audio import CHUNK_S, MIC_CHUNK, MIC_RATE, NEVER, Audio  # noqa: E402

LINES = ["Teddy, what are you doing?", "Wave at me.", "What do you see?", "Walk three steps forward.", "Stop.",
         "You can move again. What did I say about the car?", "Do you think I should quit my job?",
         "What is the weather like tomorrow?", "I had a really bad day.", "I am going to bed."]
NOTES = ["Your human is called Sam.", "Sam's car makes a grinding noise when braking.", "Sam is allergic to peanuts."]
PATIENCE_S = 8  # for an answer to begin
PAUSE_S = 1.5  # this long without a word and he has finished


class StopWatch:
    """The loudspeaker: knows when he started and how long he talks."""

    starts = 0  # it never opens a sound card, so there is no room to learn
    tune, tune_until = b"", -1e9

    def __init__(self) -> None:
        self.first = self.until = 0.0
        self.cuts = 0

    def say(self, pcm: bytes, rate: int) -> None:
        now = time.monotonic()
        self.first = self.first or now
        self.until = max(now, self.until) + len(pcm) / 2 / rate

    def cut(self, after: float = -1e9) -> None:
        self.cuts += 1
        self.until = min(self.until, max(after, time.monotonic()))


class Body:
    """Does nothing, and agrees to everything."""

    def __init__(self) -> None:
        self.head = {"pan": 0.0, "tilt": 0.0}
        self.tonyd = SimpleNamespace(state=lambda: {"tether": {"on": False}, "head": {
            "locked": [], "moving": False, "head_deg": self.head, "goal_deg": self.head,
            "range_deg": {"pan": [-20, 20], "tilt": [-40, 25]}}}, job=lambda _: {"state": "done"})

    def look(self, pan: float | None = None, tilt: float | None = None, stays: bool = False) -> dict:
        self.head |= {axis: deg for axis, deg in (("pan", pan), ("tilt", tilt)) if deg is not None}
        bus.publish("looked", {"ok": True, "why": "", **self.head})
        return self.head

    def explore_neck(self, side: str) -> None:
        bus.publish("looked", {"explored": side, "ok": True, "why": "", "pan": 24 if side == "left" else -22})

    def moves(self) -> list[dict]:
        rows = [(f.stem, json.loads(f.read_text())) for f in sorted(SHIPPED.glob("*.json"))]
        return [{"name": name, "ok": True, "description": m.get("description", "")} for name, m in rows
                if "talk" not in m.get("tags", ())] + [{"name": name, "ok": True, "description": says, "source": "head"}
                                                       for name, says in SAYS.items()]

    def asides(self) -> list[str]:
        return []

    def aside(self, move: str) -> float:
        return 2.0

    def act(self, move: str, wait: bool = False) -> dict:
        return {"look": {"why": ""}}

    def tools(self) -> dict:
        return {}

    def context(self) -> str:
        return "You are standing, still."

    def now(self) -> None:
        pass

    def call_tool(self, name: str, args: dict) -> dict:
        return {"ok": True, **{"act": {"doing": args.get("move"), "job": 1, "takes_about_s": 3}, "stop": {"stopped": True},
                               "feel": {"body": self.context()},
                               "see": {"jpeg": b"", "eye": "head", "age_s": 0.1}}.get(name, {})}

    def face(self) -> dict:
        return {"found": True, "turned_deg": 0, "why": None}

    def turn(self, deg: float) -> dict:
        return {"turned_deg": deg, "why": None}

    def look_around(self) -> dict:
        return {"jpeg": b"", "shows": "the whole room", "why": None}

    def keep_stance(self) -> dict:
        return {"tilt_deg": 3, "changed": []}

    def forget_stance(self) -> dict:
        return {}

    def close(self) -> None:
        pass


class Brain:
    """What the voice service is to a conversation. Writes down when things happen."""

    def __init__(self) -> None:
        self.hub, self.audio = self, Audio()
        self.audio.speaker = StopWatch()
        self.engine = SimpleNamespace(handled=lambda: False, others_t=NEVER)
        self.last_stop_t, self.over, self.last_lines = NEVER, "", []
        self.now: dict = {}

    def on_words(self, text: str, final: bool) -> None:
        self.note("heard" if final else "hearing", text)

    def on_said(self, text: str) -> None:
        self.now.setdefault("said", []).append(text)

    def on_answered(self) -> None:
        pass

    def on_overheard(self) -> None:
        pass

    def lately_said(self) -> list[str]:
        return []

    def busy(self) -> bool:
        return False

    def play_music(self, name: str = "") -> tuple[float, str]:
        return 20.0, name or "a tune"

    async def think(self, task: str) -> dict:
        return {"ok": True, "started": True}

    def wait_unlatched(self) -> None:
        pass

    def fall_asleep(self) -> bool:
        return True

    def volume(self, to: str = "", percent: float | None = None) -> dict:
        return {"percent": percent or {"softer": 30, "louder": 83, "whisper": 10}.get(to, 50), "was": 50}

    def lately(self) -> str:
        return ""

    def talks(self) -> bool:
        return time.monotonic() < self.audio.speaker.until

    async def pause(self, longest: float = 0.0, unless: Callable[[], bool] = lambda: False) -> bool:
        while self.talks() and not unless():
            await asyncio.sleep(0.02)
        return True

    def note(self, what: str, value: str) -> None:
        self.now.setdefault(what, value)
        self.now.setdefault(f"{what}_t", time.monotonic())


class Conversation:
    """At a given address, for ElevenTalk instead of the owner's account."""

    def __init__(self, url: str) -> None:
        self.url = url

    async def address(self) -> str:
        return self.url


def make(brain: Brain, route: models.Route, address: str, log):
    if route.via == "gemini":
        from tonypi.voice.gemini_live import GeminiTalk
        talk = GeminiTalk(brain, route)
    else:
        from tonypi.voice.eleven import Account, ElevenTalk
        talk = ElevenTalk(brain, route, Conversation(address) if address else Account(route))
        on = talk._on

        async def logged(m: dict) -> None:
            if log and m.get("type") not in ("audio", "ping"):
                print(json.dumps({"t": round(time.monotonic(), 3), **m}), file=log, flush=True)
            await on(m)
        talk._on = logged
    call = talk.call

    async def timed(call_id: str, name: str, args: dict | None) -> None:
        brain.note("acts", f"{name}({', '.join(str(v) for v in (args or {}).values())})")
        await call(call_id, name, args)
    talk.call = timed
    talk.body = talk.hands.body = Body()
    talk._at_human, talk._from_the_side = lambda: (True, "You look at your human now."), lambda side: b""
    models.ask = lambda *_, **__: "A shelf with about ten books, a small cactus and a photo frame."
    return talk


async def record(line: str, talk) -> np.ndarray:
    """Somebody else's voice says it: macOS has one, else ElevenLabs lends one."""
    if shutil.which("say"):
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            subprocess.run(["say", "-o", f.name, "--file-format=WAVE", f"--data-format=LEI16@{MIC_RATE}", line], check=True)
            raw = Path(f.name).read_bytes()
        x = np.frombuffer(raw[raw.index(b"data") + 8:][:len(raw) // 2 * 2], np.int16)
    else:
        http = talk.account.http
        voice = (await http.get("/v2/voices", params={"category": "premade", "page_size": 1})).json()["voices"][0]
        r = await http.post(f"/v1/text-to-speech/{voice['voice_id']}", params={"output_format": f"pcm_{MIC_RATE}"},
                            json={"text": line, "model_id": "eleven_v4_turbo"})
        x = np.frombuffer(r.raise_for_status().content, np.int16)
    loud = np.flatnonzero(np.abs(x) > 500)
    return x[max(0, loud[0] - MIC_RATE // 20):loud[-1]]


async def microphone(audio: Audio) -> None:
    """A quiet room, in real time; a line goes in through audio.inject."""
    rng, due = np.random.default_rng(0), time.monotonic()
    while True:
        audio.on_chunk(rng.normal(0, 60, MIC_CHUNK).astype(np.int16).tobytes())
        due += CHUNK_S
        await asyncio.sleep(max(0, due - time.monotonic()))


async def check(args) -> None:
    for note in NOTES:
        memory().note(note)
    route = models.Route(*args.voice.split(":")) if args.voice else next(
        (r for r in models.routes("voice") if r.via != "codex" and (args.address or not models.missing(r.via))), None)
    if route is None:
        raise SystemExit("no voice to check: it needs ELEVENLABS_API_KEY or GEMINI_API_KEY (or --address)")
    brain = Brain()
    audio, speaker = brain.audio, brain.audio.speaker
    talk = make(brain, route, args.address, open(args.log, "w") if args.log else None)
    lines = [(line, await record(line, talk)) for line in args.lines or LINES]
    tasks, t0 = [asyncio.create_task(microphone(audio))], time.monotonic()
    await talk.start()
    print(f"{route}: listening after {time.monotonic() - t0:.2f} s\n")
    if not models.missing("eleven"):
        from tonypi.voice.eleven import read_along

        def reads(words: str, paused: bool) -> None:
            brain.note("ears", words)
            talk.reads(words, paused)
        tasks.append(asyncio.create_task(read_along(audio, reads, lambda: True)))
    columns = ("ears", "heard", "acts", "speaks")
    print(f"{'said to him':<44} " + " ".join(f"{c:>6}" for c in columns) + "  what he did and said")
    rows = []
    for line, sound in lines:
        brain.now, speaker.first = {}, 0.0
        audio.inject += sound.tobytes()
        while audio.inject:
            await asyncio.sleep(0.005)
        end, now = time.monotonic(), brain.now
        while not talk.over.is_set():
            await asyncio.sleep(0.01)
            if not talk.calls and time.monotonic() > (speaker.until + PAUSE_S if speaker.first else end + PATIENCE_S):
                break
        now["speaks_t"] = speaker.first or None
        rows.append({c: now[f"{c}_t"] - end if now.get(f"{c}_t") else None for c in columns})
        print(f"{line:<44} " + " ".join("     -" if t is None else f"{t:6.2f}" for t in rows[-1].values()) +
              f"  {now.get('acts', '')} {' '.join(now.get('said', ['(silent)']))}" +
              (f"   [he heard: {now['heard']}]" if now.get("heard") else "   [he heard nothing]"), flush=True)
        if talk.over.is_set():
            print("the conversation ended")
            break
    for c in columns:
        if got := [r[c] for r in rows if r[c] is not None]:
            print(f"{c:<7} median {statistics.median(got):.2f} s, worst {max(got):.2f} s, {len(got)} times")
    for t in tasks:
        t.cancel()
    for e in await asyncio.gather(*tasks, return_exceptions=True):
        if not isinstance(e, asyncio.CancelledError):
            print(f"{type(e).__name__}: {e}")
    await talk.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lines", nargs="*")
    ap.add_argument("--voice", help="a route as in mind/models.py, for example eleven:gemini-helium:minimal")
    ap.add_argument("--address", default="", help="wss:// address of an ElevenLabs conversation")
    ap.add_argument("--log", help="write what ElevenLabs sends, sound left out, to this file")
    asyncio.run(check(ap.parse_args()))
