"""Voices with a head of their own: ElevenLabs against a pretend one, Google's against a pretend client, and the whole
service from the microphone to the (simulated) body."""
import asyncio
import base64
import json
import re
import subprocess
import sys
import threading
import time
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from conftest import until
from fake_eleven import FakeEleven, pcm
from google.genai import types
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError

from tonypi.brain import cli, store
from tonypi.companion.hearing import Hearing
from tonypi.companion.sight import Percept
from tonypi.core import bus
from tonypi.core.client import BodyClient, BodyError
from tonypi.core.feed import EyeWriter
from tonypi.core.files import keep
from tonypi.core.paths import user_dir
from tonypi.home import desk
from tonypi.lab.calibration import Calibration
from tonypi.lab.dream import GIVEN
from tonypi.lab.moves import standing
from tonypi.mind import models, pictures, when
from tonypi.mind.memory import memory
from tonypi.mind.models import Route
from tonypi.motion.neck import RANGE, Look
from tonypi.motion.tunes import tune_to
from tonypi.voice import eleven, songs
from tonypi.voice.audio import MIC_CHUNK, NEVER, Audio, Speaker
from tonypi.voice.eleven import ONCE_MORE, Account, ElevenTalk
from tonypi.voice.gemini_live import GeminiTalk
from tonypi.voice.live import LiveBrain, aloud
from tonypi.voice.echo import SILENCE
from tonypi.voice.talk import (
    ABOUT_TO, AIM, AND_THEN, ANEW, AT_IT, AT_THAT, COUNTS, COUNTS_NOT, DID, FINISH, GO_ON, HEARD, IF_SILENT, IF_SO, JUST_COUNT,
    LEARNING, LOOK_FIRST, NOT_HIS_HEAD, NOT_TWICE, NUMBERS, PROMISE, REST, SAID, SAID_IT, SAY_IT, SAY_NOW, SAYING, SEEN_LATER,
    SEEN_NOW, SEES, SENTENCE_S, STILL_LEARNING, STOPPED, TELL, TOOLS, UNDONE, UNSEEN, WAITING, YOU_COUNT, Talk, in_rows,
    learning, moves_text, sentences, spelled)

ROUTE = Route("eleven", "deepseek-v41-flash-1214", "none")
PCM = base64.b64encode(pcm(0.2)).decode()
SOUND_CARD = """import sys, time
t = time.monotonic()
while sys.stdin.buffer.read(1920):
    t = max(t + 0.02, time.monotonic() - 0.1)
    time.sleep(max(0, t - time.monotonic()))"""


def chunk(level: int, noise=np.random.default_rng(0)) -> bytes:
    return (noise.choice([-1, 1], MIC_CHUNK) * level).astype(np.int16).tobytes()


async def soon(cond, timeout: float = 3.0):
    for _ in range(int(timeout / 0.005)):
        if got := cond():
            return got
        await asyncio.sleep(0.005)
    raise AssertionError("it did not happen in time")


def promise(say: str, every: str = "", wake: bool = False, late: float = 0) -> dict:
    return {"id": say, "text": "", "say": say, "every": every, "wake": wake, "due": time.time() - late,
            "t": time.time() - 3600}


# ---- what he is told --------------------------------------------------------------------------------------------------

def test_he_knows_his_moves_by_name_and_not_how_they_were_made(tony):
    body = BodyClient()
    text = moves_text(body)
    assert "get_up (from lying to standing)" in text and "get_up_" not in text  # the body picks the side
    assert "walk_forward (Walk forward, about 5 cm per count. Steers against leaning and pushes)" in text
    assert "squat (" in text and "knee_bends" not in text  # that one is for measuring his servos
    assert "play_lullaby (Brahms' lullaby, on your music box)" in text
    assert "kick_left (stand on the right foot, swing" in text and "kick_right (the other side)" in text
    assert "MuJoCo" not in text and "tools/" not in text
    can, learns = text.split("Not yet: your body is still learning these")
    assert "wave (" in can and "step_left (" in can and "never to show something" in learns and "kick" not in can  # he may fall
    assert LEARNING <= {m["name"] for m in body.moves()}
    assert body.call_tool("act", {"move": "get_up"})["ok"]
    body.close()


def test_what_he_is_told_about_his_moves_stays_short():
    rows = [{"name": n, "ok": True, "description": f"Do {n}"} for n in (
        "bow", "factory_twist", "lean_back_20deg", "crouch_4cm", "crouch_2cm", "crouch_3cm", "lean_back_35deg", "reach_8cm",
        "bob_2x", "bob_3x", "on_left_leg_5s", "on_left_leg_9s")]
    assert [(m["name"], m["description"]) for m in in_rows(rows)] == [
        ("bow", "Do bow"), ("lean_back_20deg/35deg", "Do lean_back_20deg"), ("crouch_2cm/3cm/4cm", "Do crouch_2cm"),
        ("reach_8cm", "Do reach_8cm"), ("bob_2x/3x", "Do bob_2x"), ("on_left_leg_5s/9s", "Do on_left_leg_5s")]
    own = [m | {"source": "lab" if m["name"] == "bow" else "self-made"} for m in rows]
    text = moves_text(SimpleNamespace(moves=lambda: own, tools=dict))  # he knows which ones he has dreamed up
    assert "smallest number first: lean_back_20deg/35deg (Do lean_back_20deg), crouch_2cm/3cm/4cm" in text
    assert text.index("bow (Do bow)") < text.index("Dreamed up")


def test_what_his_body_has_done_he_offers():
    def row(name: str, done: int = 0, fell: int = 0, source: str = "basic moves") -> dict:
        went = {"went": {"done": done, "fell": fell}} if done or fell else {}
        return {"name": name, "ok": True, "source": source, **went}
    dream = "self-made"
    rows = [row("bow"), row("wave", 3, 1), row("squat", 8, 2), row("turn_left", 3), row("turn_right", 2),
            row("kick_left", 9, 1), row("kick_right", 8, 1), row("crouch_2cm", 1, 0, dream), row("crouch_3cm", 2, 0, dream),
            row("crouch_4cm", 0, 0, dream), row("salute", 1, 1, dream)]
    goes = {"face_human", "walk_to_human", "go_back"}
    assert learning(rows) == {"squat", "turn_right", *goes, "kick_right", "crouch_4cm", "salute"}
    walks = [row("turn_left", 3), row("walk_forward", 4), row("walk_backward", 1)]
    assert learning(walks) == {"walk_backward", "go_back"}  # and so he comes when he is called, and may say that he can
    assert not learning([row("turn_left", 3), row("turn_right", 12, 1)])  # and so he turns to whoever is there, too
    can, own, not_yet, dreams, _ = moves_text(SimpleNamespace(moves=lambda: rows, tools=dict)).splitlines()[2:]
    assert "bow, wave, turn_left" in can and "kick_left" in can and "crouch" not in can and "squat" not in can
    assert own.endswith("done them: crouch_2cm/3cm.") and dreams.endswith("first: crouch_4cm, salute.")
    assert not_yet.endswith("face_human (turn to whoever is there), walk_to_human (walk up to whoever is there and stop in "
                            "front of them), go_back (walk back to your place, where your cables are laid out), squat, "
                            "turn_right (turn right on the spot by `count` degrees), kick_right.")


# ---- the agent in the owner's workspace -------------------------------------------------------------------------------

def test_the_agent_is_made_once_kept_up_to_date_and_found_again():
    async def run():
        async with FakeEleven() as e:
            a = Account(ROUTE, e.http)
            agent = await a.agent()
            made = e.agents[agent]
            config = made["conversation_config"]
            assert made["name"] == eleven.NAME and config["tts"]["voice_id"] == "bear"  # the designed one, not the clone
            assert config["agent"]["prompt"]["llm"] == ROUTE.model and "Teddy" in config["agent"]["prompt"]["prompt"]
            assert config["agent"]["prompt"]["backup_llm_config"]["order"] not in ([], [ROUTE.model])
            assert [e.tools[t]["tool_config"]["name"] for t in config["agent"]["prompt"]["tool_ids"]] == list(TOOLS)
            assert made["platform_settings"]["auth"]["enable_auth"]
            e.requests.clear()
            assert await a.agent() == agent and await Account(ROUTE, e.http).agent() == agent
            assert not e.requests  # nothing changed: nothing asked

            def head() -> list[str]:
                prompt = e.agents[agent]["conversation_config"]["agent"]["prompt"]
                return [prompt[k] for k in ("llm", "reasoning_effort", "service_tier")]

            other = Route("eleven", "gpt-6-sol", "none", "fast")
            assert await Account(other, e.http).agent() == agent and head() == ["gpt-6-sol", "none", "fast"]
            assert await a.agent() == agent and head() == [ROUTE.model, "none", "standard"]  # and back again
            assert len(e.agents) == 1 and len(e.tools) == len(TOOLS)

            a.file.unlink()  # a robot that has forgotten it, and the owner has other agents
            e.agents["strategist"] = {"name": "Strategist"}
            assert await a.agent() == agent and len(e.agents) == 2 and len(e.tools) == len(TOOLS)

            e.agents.clear(), e.tools.clear()  # somebody tidied up the workspace
            assert (await a.address()).startswith("ws://") and len(e.agents) == 1 and len(e.tools) == len(TOOLS)
    asyncio.run(run())


def test_a_change_that_is_refused_does_not_take_his_voice_away():
    async def run():
        async with FakeEleven() as e:
            agent = await Account(ROUTE, e.http).agent()
            other, e.refuses = Route("eleven", "gpt-6-sol", "none", "fast"), "PATCH"
            a = Account(other, e.http)
            assert (await a.address()).startswith("ws://") and await a.agent() == agent
            assert sum(r.startswith("PATCH") for r in e.requests) == 1  # tried once, not for every conversation
            e.refuses = "nothing"
            assert await Account(other, e.http).agent() == agent  # after a restart
            assert e.agents[agent]["conversation_config"]["agent"]["prompt"]["llm"] == "gpt-6-sol"
    asyncio.run(run())


def test_an_address_is_kept_ready_for_the_next_conversation_and_used_once():
    async def run():
        async with FakeEleven() as e:
            a, sign = Account(ROUTE, e.http), "GET /v1/convai/conversation/get-signed-url"
            await a.get_ready()
            await a.get_ready()
            assert e.requests.count(sign) == 1
            one, two = await a.address(), await a.address()
            assert one != two and e.requests.count(sign) == 2
            assert e.read_out == [*eleven.ALWAYS] and all(eleven.recorded(t) for t in eleven.ALWAYS)  # fetched once
    asyncio.run(run())


def test_what_he_has_promised_to_say_he_records_before(monkeypatch):
    def sounds():
        return {t for t in (*eleven.ALWAYS, "The tea.", "The bins.") if eleven.recorded(t)}

    async def run():
        async with FakeEleven() as e:
            a, speaker = Account(ROUTE, e.http), Speaker()
            await a.get_ready(["The tea.", "The bins."])
            (eleven.live_dir() / "cannot.pcm").write_bytes(b"from an older version")
            await a.get_ready(["The tea.", "The bins."])
            assert e.read_out == [*eleven.ALWAYS, "The tea.", "The bins."] and len(sounds()) == 5
            eleven.recording("The tea.").write_bytes(b"")  # he was switched off before it was on his card
            await a.get_ready(["The tea."])
            assert sounds() == {*eleven.ALWAYS, "The tea."} and len(list(eleven.live_dir().glob("*.p*"))) == 4
            e.down = True
            await a.speak("The tea.", speaker)
            assert len(speaker.queue) == 2 * len(eleven.recorded("The tea."))  # at twice the rate
            monkeypatch.setenv("ELEVENLABS_VOICE_ID", "another")
            assert not sounds()
    asyncio.run(run())


# ---- a conversation -------------------------------------------------------------------------------------------------

class Brain:
    """The part of live.py a conversation needs."""

    def __init__(self) -> None:
        self.audio, self.log = Audio(), []
        engine = SimpleNamespace(handled=lambda: False)
        self.hub = SimpleNamespace(wait_unlatched=lambda: self.log.append(("unlatched",)), pause=self.pause, last_stop_t=NEVER,
                                   talks=lambda: False, engine=engine, lately=lambda: "")

    async def pause(self, longest=8.0, unless=None):
        self.log.append(("pause",))

    def on_words(self, text, final):
        self.log.append(("heard" if final else "hearing", text))

    def on_answered(self):
        self.log.append(("answered",))

    def on_said(self, text):
        self.log.append(("said", text))

    async def think(self, task):
        self.log.append(("think", task))
        return {"ok": True, "started": True}


def test_a_conversation_from_words_to_move_to_answer(tony, monkeypatch):
    memory().note("Likes tea without milk.", "fact", "human", source="owner")

    async def run():
        async with FakeEleven() as e:
            b = Brain()
            t = ElevenTalk(b, ROUTE, Account(ROUTE, e.http))
            await t.start("someone started talking")
            for part in ("You are Teddy", "Likes tea without milk", "wave", "Battery", "someone started talking"):
                assert part in e.prompt, part
            for _ in range(10):
                b.audio.on_chunk(chunk(5000))
            await soon(lambda: e.heard_s == pytest.approx(0.2))

            await e.hears("Teddy, wave.")
            got = await e.calls("act", move="wave")
            assert got["result"]["ok"] and not got["is_error"] and got["result"]["job"] in t.jobs
            assert got["result"]["finished"] is False
            assert await asyncio.to_thread(until, tony.moves)
            await e.speaks("There. I waved.")
            await soon(lambda: b.audio.speaker.queue)
            assert ("said", "There. I waved.") not in b.log  # it has not been heard yet
            await soon(lambda: ("said", "There. I waved.") in b.log)
            assert b.log[:2] == [("heard", "Teddy, wave."), ("answered",)] and b.log.count(("answered",)) == 1

            got = await e.calls("act", move="fly")  # not a move of his: he is told why
            assert got["is_error"] and got["result"]["why"]
            assert (await e.calls("recall", query="tea"))["result"]["result"].count("milk") == 1
            assert "Battery" in (await e.calls("feel"))["result"]["body"]
            assert (await e.calls("think", task="Look up the weather."))["result"]["started"]
            assert ("think", "Look up the weather.") in b.log
            await t.tell("<senses>Somebody came in.</senses>", answer=False)
            await e.hears("Good.")
            await soon(lambda: ("heard", "Good.") in b.log)
            await t.tell("<message>Hello.</message>")
            await e.speaks("Somebody writes hello.")
            await soon(lambda: ("said", "Somebody writes hello.") in b.log)
            assert b.log.count(("answered",)) == 1  # that was about the message
            await e.send("ping", event_id=7)
            await soon(lambda: e.got[-1] == {"type": "pong", "event_id": 7})
            assert [m["type"] for m in e.got[-3:]] == ["contextual_update", "user_message", "pong"]
            await t.close()
            assert t.over.is_set()
    asyncio.run(run())


def test_when_somebody_talks_over_him_he_stops_and_knows_how_far_he_got():
    async def run():
        async with FakeEleven() as e:
            b = Brain()
            t = ElevenTalk(b, ROUTE, Account(ROUTE, e.http))
            await t.start()
            await e.speaks("I would like to tell you a very long story.", seconds=30, event_id=4)
            await soon(lambda: t.saying)
            await e.send("interruption", event_id=5)
            await soon(lambda: not b.audio.speaker.queue)
            await e.send("audio", audio_base_64="AAAA", event_id=4)  # the rest of it is still on its way
            await e.send("agent_response_correction", original_agent_response="I would like to tell you a very long story.",
                         corrected_agent_response="I would like...")
            await e.speaks("Yes?", event_id=6)
            await soon(lambda: ("said", "Yes?") in b.log)
            assert [x for x in b.log if x[0] == "said"] == [("said", "I would like..."), ("said", "Yes?")]

            await e.speaks("Where was I. There was a kettle.", seconds=30, event_id=7)
            await soon(lambda: t.saying)
            await t.tell("<message>What time is it?</message>")  # not said but written, into his sentence
            await e.send("interruption", event_id=8)
            await e.speaks("Four.", event_id=8)
            await soon(lambda: ("said", "Four.") in b.log)
            n = len(b.log)
            await e.speaks("On a rock in the sea there was a light.", seconds=30, event_id=9)
            await soon(lambda: t.saying and b.audio.speaker.queue)
            b.audio.voice_t = time.monotonic()
            t.interrupted()  # at the first sound: then he has said nothing
            assert not t.saying and not [x for x in b.log[n:] if x[0] == "said"]
            await t.close()
    asyncio.run(run())


def test_exact_words_are_read_out_and_the_conversation_knows_it():
    async def run():
        async with FakeEleven() as e:
            b = Brain()
            t = ElevenTalk(b, ROUTE, Account(ROUTE, e.http))
            await t.start()
            await t.say("The kettle is on.")
            await soon(lambda: ("said", "The kettle is on.") in b.log)
            assert e.read_out == ["The kettle is on."] and "The kettle is on." in e.got[-1]["text"]
            assert e.got[-1]["type"] == "contextual_update"
            await t.close()
    asyncio.run(run())


def test_a_conversation_that_breaks_off_is_over():
    async def run():
        async with FakeEleven() as e:
            t = ElevenTalk(Brain(), ROUTE, Account(ROUTE, e.http))
            await t.start()
            assert not t.over.is_set()
            await e.ws.close()
            await asyncio.wait_for(t.over.wait(), 2)
            await t.close()
    asyncio.run(run())


# ---- Google's -------------------------------------------------------------------------------------------------------

class FakeGemini:
    """The live part of Google's client: `messages` go to the robot, `sent` is what came back."""

    def __init__(self) -> None:
        self.messages: asyncio.Queue = asyncio.Queue()
        self.sent, self.asked = [], None
        self.aio = SimpleNamespace(live=SimpleNamespace(connect=self.connect))

    def connect(self, *, model, config):
        self.asked = model, config
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        self.sent.append(("closed",))

    async def send_realtime_input(self, **kw):
        self.sent.append(("realtime", kw))

    async def send_client_content(self, **kw):
        self.sent.append(("content", kw))

    async def send_tool_response(self, *, function_responses):
        self.sent.append(("answers", function_responses))

    async def receive(self):
        while True:
            m = await self.messages.get()
            yield m
            if m.server_content and m.server_content.turn_complete:
                return

    def says(self, **content):
        self.messages.put_nowait(types.LiveServerMessage(server_content=types.LiveServerContent(**content)))


def test_googles_voice_hears_acts_and_answers(tony):
    async def run():
        g, b = FakeGemini(), Brain()
        t = GeminiTalk(b, Route("gemini", "gemini-live-1"), client=g)
        await t.start()
        model, config = g.asked
        assert model == "gemini-live-1" and "You are Teddy" in config.system_instruction
        assert [f.name for f in config.tools[0].function_declarations] == list(TOOLS)
        for _ in range(2):
            b.audio.on_chunk(chunk(5000))
        await soon(lambda: g.sent)
        assert g.sent[0][1]["audio"].mime_type == "audio/pcm;rate=16000" and len(g.sent[0][1]["audio"].data) == 1280

        g.says(input_transcription=types.Transcription(text="Teddy, "))
        g.says(input_transcription=types.Transcription(text="wave."))
        g.messages.put_nowait(types.LiveServerMessage(tool_call=types.LiveServerToolCall(function_calls=[
            types.FunctionCall(id="1", name="act", args={"move": "wave"})])))
        answer = (await soon(lambda: [x for x in g.sent if x[0] == "answers"]))[0][1][0]
        assert (answer.id, answer.name, answer.response["ok"]) == ("1", "act", True)
        assert b.log[:3] == [("hearing", "Teddy,"), ("hearing", "Teddy, wave."), ("heard", "Teddy, wave.")]

        sound = types.Content(parts=[types.Part(inline_data=types.Blob(data=pcm(0.1), mime_type="audio/pcm;rate=24000"))])
        g.says(model_turn=sound, output_transcription=types.Transcription(text="There. "))
        g.says(output_transcription=types.Transcription(text="I waved."))
        g.says(turn_complete=True)
        await soon(lambda: ("said", "There. I waved.") in b.log)

        g.says(model_turn=sound, output_transcription=types.Transcription(text="And another"))  # talked over
        g.says(interrupted=True)
        await soon(lambda: ("said", "And another") in b.log)
        assert not b.audio.speaker.queue

        await t.tell("<senses>Dark.</senses>", answer=False)
        assert g.sent[-1][0] == "content" and g.sent[-1][1]["turn_complete"] is False
        await t.say("Hello.")
        assert g.sent[-1][0] == "realtime" and "Hello." in g.sent[-1][1]["text"]
        g.messages.put_nowait(types.LiveServerMessage(go_away=types.LiveServerGoAway(time_left="50s")))
        await asyncio.wait_for(t.over.wait(), 2)  # at the next pause; the voice service starts the next one
        await t.close()
        assert g.sent[-1] == ("closed",)
    asyncio.run(run())


# ---- the whole service ------------------------------------------------------------------------------------------------

@pytest.fixture
def house(tony, monkeypatch):
    """The voice service on a simulated body, with a pretend ElevenLabs and no sound card, camera, Codex or Google."""
    from tonypi.mind import models
    from tonypi.voice import service

    monkeypatch.setenv("ELEVENLABS_API_KEY", "test")
    for key in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "TONYPI_MODEL_VOICE", "TONYPI_LOCAL_MODELS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(models, "binary", lambda name: None)
    monkeypatch.setattr(models, "health", models._Health())
    monkeypatch.setattr(service.Mind, "start", lambda self: None)
    monkeypatch.setattr(service.Audio, "_open_mic", lambda self: asyncio.sleep(0))
    monkeypatch.setattr(service.Audio, "_read_mic", lambda self: asyncio.sleep(0))
    monkeypatch.setattr("tonypi.voice.audio.Speaker.open", staticmethod(
        lambda: subprocess.Popen([sys.executable, "-c", SOUND_CARD], stdin=subprocess.PIPE)))
    monkeypatch.setattr("tonypi.voice.echo.Filter.KNOWS", 0)  # he has heard himself before
    monkeypatch.setattr("tonypi.voice.talk.minute_s", lambda: 60)  # the clock does not change in the middle of a test

    class House:
        def __init__(self) -> None:
            self.tony, self.now = tony, tony.d.feed
            self.level = 200  # what the microphone hears
            self.played: list[bytes] = []  # what went to the loudspeaker

        async def __aenter__(self):
            self.eleven = await FakeEleven().__aenter__()
            monkeypatch.setattr(eleven, "API", f"http://127.0.0.1:{self.eleven.port}")
            self.hub = hub = service.Hub()
            hub.live._account = Account(ROUTE, self.eleven.http)
            say = hub.audio.speaker.say
            hub.audio.speaker.say = lambda pcm, rate: (self.played.append(pcm), say(pcm, rate))
            self.sock = str(tony.d.run_dir / "voice.sock")
            monkeypatch.setattr(service.Hub, "serve", lambda self_, path=self.sock, serve=service.Hub.serve: serve(self_, path))
            self.tasks = [asyncio.create_task(hub.main()), asyncio.create_task(self.microphone())]
            await soon(lambda: hub.senses and eleven.recorded(NUMBERS[-1]))  # everything is ready before anybody talks
            self.eleven.read_out.clear()
            await asyncio.sleep(0.3)
            return self

        async def __aexit__(self, *_):
            for t in self.tasks:
                t.cancel()
            await asyncio.gather(*self.tasks, return_exceptions=True)
            if self.hub.live.talk:
                await self.hub.live.talk.close()
            await self.eleven.__aexit__()

        async def microphone(self):
            while True:
                self.hub.audio.on_chunk(chunk(self.level))
                await asyncio.sleep(0.02)

        async def somebody_says(self, text, then=None, seconds=0.5):
            """Loud for a while; then ElevenLabs hears `text` and does `then`."""
            async def answer(e):
                await e.hears(text)
                if then:
                    await then(e)
            self.eleven.answers.append(answer)
            self.eleven.saying, self.level = text, 6000
            await asyncio.sleep(seconds)
            self.level = 200
    return House


def test_somebody_talks_to_him_asleep_and_he_does_it(house, caplog):
    caplog.set_level("INFO")

    async def run():
        async with house() as h:
            assert h.hub.voice == "off" and not h.eleven.prompt  # no conversation while nobody talks

            async def wave(e):
                assert (await e.calls("act", move="wave"))["result"]["ok"]
                await e.speaks("There.")
            t0 = time.monotonic()
            await h.somebody_says("Teddy, wave.", wave)
            await soon(h.tony.moves)
            assert time.monotonic() - t0 < 2
            assert h.eleven.heard_s >= 0.4  # also what was said before the conversation was up
            await soon(lambda: [e["text"] for e in memory().events(("heard", "said"))] == ["Teddy, wave.", "There."])
            assert h.hub.status()["voice"] == str(ROUTE) and not h.hub.live.up
            moved = await soon(lambda: [m for m in h.eleven.got if "wave: done" in m.get("text", "")], 8)
            assert moved[0]["type"] == "contextual_update"  # he feels that it is over
            times, = [m for m in caplog.messages if m.endswith("after the last word")]
            assert 0 < float(times.split()[2]) < 2
    asyncio.run(run())


def test_several_moves_come_one_after_the_other_and_a_stop_ends_them_all(house):
    async def run():
        async with house() as h:
            def felt(what: str):
                return any(what in m.get("text", "") for m in h.eleven.got)

            async def three(e):
                assert "no such move: fly" in (await e.calls("act", move="shrug", then=["bow", "fly"]))["result"]["why"]
                got = (await e.calls("act", move="shrug", then=["turn_left 1"]))["result"]
                assert got["doing"] == "shrug" and got["then"] == ["turn_left 1"] and not got["finished"]
                assert "no such move: fly" in (await e.calls("act", move="fly", after=True))["result"]["why"]
                got = (await e.calls("act", move="bow", after=True))["result"]  # "... and then bow"
                assert got["doing"] == "shrug" and got["then"] == ["turn_left 1", "bow"]
            await h.somebody_says("Teddy, shrug, then turn left and bow.", three)
            await soon(lambda: felt("shrug: done"), 8)
            job = await soon(lambda: (s := h.hub.body_now()).busy and s.move == "turn_left" and s)
            assert job
            await h.somebody_says("Stop.", seconds=0.6)
            await soon(lambda: felt("You were told to stop") and not h.hub.live.talk.row[1])
            await asyncio.sleep(0.5)
            assert not h.hub.body_now().busy and not felt("bow") and not felt("turn left:")  # one of many turns

            async def bow(e):  # after nothing: at once
                assert (await e.calls("act", move="bow", after=True))["result"]["doing"] == "bow"
            await h.somebody_says("Teddy, bow.", bow)
            await soon(lambda: h.hub.body_now().move == "bow")
    asyncio.run(run())


def test_somebody_talks_to_him_while_he_moves_and_he_finishes_the_move(house, monkeypatch):
    async def run():
        async with house() as h:
            def felt(what: str):
                return any(what in m.get("text", "") for m in h.eleven.got)

            await h.somebody_says("Teddy, do a squat.", lambda e: e.calls("act", move="squat"))
            await soon(lambda: h.hub.body_now().move == "squat" and h.hub.reads_along())
            await h.somebody_says("And then bow.", lambda e: e.calls("act", move="bow", after=True), seconds=0.9)
            await soon(lambda: felt("squat: done") and h.hub.body_now().move == "bow", 8)
            await h.somebody_says("Hold on.", seconds=0.6)
            await soon(lambda: felt("bow: cancelled") and h.hub.body_now().latched)

            stands, tilt = h.hub.body_now(), [70]
            monkeypatch.setattr(h.hub, "body_now", lambda: replace(stands, tilt=tilt[0]))
            assert not h.hub.body()["gets_up"]
            h.hub.on_event(bus.Event("fell"))
            assert h.hub.body()["gets_up"]
            tilt[0] = 5
            await asyncio.sleep(0.2)
            tilt[0] = 40  # he bows, and has been up since
            assert not h.hub.body()["gets_up"]
    asyncio.run(run())


def test_he_moves_by_himself_and_only_words_open_a_conversation(house):
    """Not the noise of his motors."""
    async def run():
        async with house() as h:
            await asyncio.to_thread(h.tony.c.act, "squat", wait=False)
            h.level = 6000
            await soon(lambda: h.hub.body_now().busy and h.hub.reads_along())
            await asyncio.sleep(1.5)
            assert h.hub.body_now().busy and h.hub.engine.hearing.speaking and not h.hub.talks()
            assert h.hub.voice == "off" and not h.eleven.prompt
            await h.somebody_says("Teddy, what are you doing?", lambda e: e.speaks("A squat."), seconds=1.0)
            await soon(lambda: said() == ["A squat."])
    asyncio.run(run())


def test_a_film_begins_when_the_desk_camera_is_open(house, monkeypatch):
    async def run():
        async with house() as h:
            asked, opened = [], threading.Event()
            monkeypatch.setattr(desk, "post", lambda what, **_: asked.append(what))
            monkeypatch.setattr(desk, "get", lambda what, **_: opened.wait(5))

            async def film(e):
                got = (await e.calls("act", move="bow", film=True))["result"]
                assert got["doing"] == "opening the desk camera" and got["then"] == ["bow"] and not got["finished"]
            await h.somebody_says("Teddy, make a video of you bowing.", film)
            await soon(lambda: asked == ["watch"])
            await asyncio.sleep(0.3)
            assert not h.hub.body_now().busy
            opened.set()
            await soon(lambda: h.hub.body_now().move == "bow")

            opened.clear()  # and when he is told to stop before that, he does not begin
            await h.somebody_says("Teddy, another one.", film)
            await soon(lambda: len(asked) == 2)
            await h.somebody_says("Stop.", seconds=0.6, then=lambda e: e.calls("stop"))
            opened.set()
            await asyncio.sleep(0.5)
            assert not h.hub.body_now().busy

            def dark(*_, **__):
                raise desk.HomeError("no_picture", "nobody knows why")
            monkeypatch.setattr(desk, "get", dark)
            await h.somebody_says("Teddy, a video of you bowing.", film)
            await soon(lambda: any("The desk camera does not open" in m.get("text", "") for m in h.eleven.got))
            assert not h.hub.body_now().busy
    asyncio.run(run())


def test_he_takes_a_picture_and_can_forget_it(house, monkeypatch):
    monkeypatch.setattr("tonypi.voice.talk.models.ask", lambda *_, **__: "Somebody with a red hat at a desk.")

    async def run():
        async with house() as h:
            sees = asyncio.create_task(camera())

            async def told(text):
                """He notices it a moment after the call was answered."""
                got = await soon(lambda: [m for m in h.eleven.got if text in m.get("text", "")])
                assert got[0]["type"] == "user_message"
                assert got[0]["text"].endswith(f"Somebody with a red hat at a desk.{TELL}</senses>")
                h.eleven.got.remove(got[0])

            async def shoot(e):
                assert (await e.calls("see", question="Who is there?"))["result"] == {
                    "ok": True, "doing": "looking", "finished": False, "now": IF_SILENT[SEEN_LATER]}
                await told("You have looked. ")
                assert not pictures.folder().exists()
                got = (await e.calls("see", question="Who is there?", keep=True))["result"]
                assert "just taken" in got["doing"] and "Pictures" in got["the_picture_will_be"]
                await told("The picture is on your page")
                about, = pictures.folder().glob("*.json")
                assert json.loads(about.read_text()).items() >= {
                    "eye": "head", "seen": "Somebody with a red hat at a desk."}.items()
                assert about.with_suffix(".jpg").read_bytes()[:2] == b"\xff\xd8"
                assert "red hat" in (await e.calls("recall", query="the picture you took"))["result"]["result"]
                await e.calls("see", question="And now?", keep=True)
                await told("The picture is on your page")
                asks = (await e.calls("forget", what="picture"))["result"]["result"]  # which one?
                ids = re.findall(r"e\d+", asks)
                assert "Nothing deleted" in asks and len(ids) == 2 and len(list(pictures.folder().iterdir())) == 4
                await asyncio.sleep(0.25)  # he reads that
                got = (await e.calls("forget", what=f"[{ids[0]}]"))["result"]["result"]
                assert "1 of them with a picture" in got and not about.exists()
                assert [f.suffix for f in sorted(pictures.folder().iterdir())] == [".jpg", ".json"]  # the other one
                assert "Nothing deleted" in (await e.calls("forget", what="red hat"))["result"]["result"]
                await asyncio.sleep(0.25)
                assert "with a picture" in (await e.calls("forget", what="red hat", sure=True))["result"]["result"]
                assert not list(pictures.folder().iterdir())
            await ask(h, "Teddy, take a picture of me.", shoot)
            sees.cancel()
    asyncio.run(run())


async def camera():
    eye = EyeWriter("head", 640, 480)
    while True:
        eye.write(np.full((480, 640, 3), 99, np.uint8))
        await asyncio.sleep(0.03)


def test_through_his_camera_on_the_desk_he_sees_which_way_it_has_to_turn(house, monkeypatch):
    asked = []
    monkeypatch.setattr("tonypi.voice.talk.models.ask", lambda prompt, *_, **__: asked.append(prompt) or
                        "Your feet are cut off at the bottom: it has to look a little lower.")

    async def run():
        async with house() as h:
            eyes = [EyeWriter(eye, 64, 48) for eye in ("head", "desk")]

            async def looks(question, eye, meanwhile, more, wants=None):
                async def look(e):
                    for eye_ in eyes:
                        eye_.write(np.full((48, 64, 3), 99, np.uint8))
                    got = await e.calls("see", question=question, eye=wants or eye)
                    assert got["result"] == {  # not "opening the camera"
                        "ok": True, "doing": "looking", "finished": False, "now": IF_SILENT[SEEN_LATER]}
                    if meanwhile:
                        await e.speaks(meanwhile)
                h.eleven.got.clear()
                await ask(h, question, look)
                news = await soon(lambda: [m["text"] for m in h.eleven.got if "You have looked" in m.get("text", "")])
                assert news[0].endswith(f"look a little lower.{more}</senses>")
                assert question in asked[-1] and (AIM in asked[-1]) == (eye == "desk")
            await looks("Can your other camera see all of you?", "desk", "", TELL)
            await looks("Is it better now, and how old are you?", "desk", "Let me see.", TELL)
            for tried in {"look": {"to": "up"}, "act": {"move": "look_up"}}.items():  # with his own head
                got = (await h.eleven.calls(tried[0], **tried[1]))["result"]
                assert not got["ok"] and got["why"] == NOT_HIS_HEAD
            await looks("Tell me what I am wearing.", "head", "", TELL, wants="desk")  # that one shows him and not them
            await looks("What is there, and tell me a joke.", "head", "A robot goes to the doctor. " * 3, NOT_TWICE)
            await looks("What is there, and tell me a story.", "head", "On a rock in the sea there was a light, and...", FINISH)
    asyncio.run(run())


def test_he_takes_a_video_of_whoever_asks_and_goes_on_talking(house, monkeypatch):
    av = pytest.importorskip("av")
    looked = []

    def look(prompt, images, **_):
        looked.append(len(images))
        if len(looked) > 1:
            raise models.NoModel("no model for look")
        return "Somebody dances."
    monkeypatch.setattr("tonypi.voice.talk.models.ask", look)
    monkeypatch.setattr("tonypi.voice.talk.VIDEO_S", (1, 2))

    async def run():
        async with house() as h:
            sees, films = asyncio.create_task(camera()), asyncio.Event()

            async def shoot(e):
                assert not (await e.calls("see", question="Am I there?", eye="desk", film=1))["result"]["ok"]
                got = (await e.calls("see", question="What is my human doing?", film=1))["result"]
                assert got["ok"] and "1 seconds" in got["doing"] and not got["finished"]
                await soon(lambda: h.hub.audio.open_listeners[2:])
                again = (await e.calls("see", question="My human, dancing", film=2))["result"]
                assert again["doing"] == got["doing"]  # one film at a time
                assert not await h.hub.live.talk.hands._gesture("wave_left")  # he holds still for it
                films.set()
            await h.somebody_says("Teddy, make a video of me dancing.", shoot)
            await films.wait()
            await h.somebody_says("Can you see me?", seconds=0.3)  # he listens on
            await soon(lambda: any("Your video is finished" in m.get("text", "") for m in h.eleven.got))
            about, = pictures.folder().glob("*.json")
            assert json.loads(about.read_text())["seen"] == "Somebody dances." and about.with_suffix(".jpg").exists()
            with av.open(about.with_suffix(".mp4")) as f:
                seconds = {s.type: float(s.duration * s.time_base) for s in f.streams}
                assert seconds == pytest.approx({"video": 1, "audio": 1}, abs=0.15)
                heard = np.concatenate([a.to_ndarray()[0] for a in f.decode(audio=0)])
                assert np.abs(heard).max() > 0.1  # the question is on it
            assert looked == [3] and not h.hub.audio.open_listeners[2:]
            assert await h.hub.live.talk.hands._gesture("wave_left")

            await h.somebody_says("Another one.", shoot)  # kept even if no model can have a look at it
            await soon(lambda: len(list(pictures.folder().glob("*.mp4"))) == 2)
            sees.cancel()
    asyncio.run(run())


def test_he_looks_around_and_goes_on_talking(house, monkeypatch):
    asked, why = [], [None, "you are too hot", "turn_left was cancelled"]

    def around(self):
        self.act("stand", wait=True)
        time.sleep(1)
        if (w := why.pop(0)) == "you are too hot":
            raise BodyError(w)
        return {"jpeg": b"wide", "shows": "the room from 85 degrees to the left to 85 to the right", "why": w}

    def look(prompt, images, **_):
        asked.append((prompt, images))
        return "The door is about 30 degrees to your left."
    monkeypatch.setattr(BodyClient, "look_around", around)
    monkeypatch.setattr("tonypi.voice.talk.models.ask", look)

    async def run():
        async with house() as h:
            def told(text):
                return any(text in m.get("text", "") for m in h.eleven.got)

            async def look_around(e):
                got = (await e.calls("see", question="Where is the door?", eye="around", keep=True))["result"]
                assert got["ok"] and not got["finished"] and "not taken yet" in got["the_picture"]
                got = (await e.calls("act", move="bow", after=True))["result"]
                assert got["ok"] and got["then"] == ["bow"]
                turns.set()
            turns = asyncio.Event()
            await h.somebody_says("Teddy, look around, where is the door? And then bow.", look_around)
            await turns.wait()
            assert not asked and h.hub.live.busy()  # the conversation stays open, however long nobody talks
            talk, during = h.hub.live.talk, []
            tell = talk.tell

            async def telling(text, answer=True, more="", about=""):
                during.append((text, h.hub.audio.talking))
                await tell(text, answer)
            monkeypatch.setattr(talk, "tell", telling)
            await soon(lambda: not h.hub.body_now().busy)
            await h.somebody_says("Can you hear me?", seconds=0.3,  # he listens on, and answers
                                  then=lambda e: e.speaks("Yes. I can hear you quite well while I turn.", 2))
            await soon(lambda: told("You have looked around. "), 5)
            (reminded, _), news = during
            assert reminded == AT_IT.format(", on your feet", "looking around")
            assert news == ("<senses>You have looked around. The wide picture is on your page, under Pictures and clips. "
                            "On it: The door is about 30 degrees to your left.</senses>", False)
            assert not told("stand") and not h.hub.live.busy()  # not of each turn, and not into his own sentence
            (prompt, images), = asked
            assert "85 to the right" in prompt and "Where is the door?" in prompt and images == [b"wide"]
            await soon(lambda: h.hub.body_now().move == "bow")
            about, = pictures.folder().glob("*.json")
            assert json.loads(about.read_text())["seen"].startswith("I looked around. The door")

            async def again(e):
                assert (await e.calls("see", question="", eye="around"))["result"]["ok"]
                turns.set()
            await soon(lambda: not h.hub.body_now().busy, 8)
            await h.somebody_says("Look around again.", again)
            await soon(lambda: told("You could not look around, so you have not seen anything: you are too hot"))
            turns.clear()
            await h.somebody_says("And once more.", again)
            await turns.wait()
            h.hub.live.talk.row = (None, "", [])  # he does something else meanwhile
            await asyncio.sleep(1)
            assert len(asked) == 1
    asyncio.run(run())


def test_a_move_is_known_by_its_words():
    for said, meant in {"turn_left 90": "turn_left 90", "turn left by 90 degrees": "turn_left 90", "Look left": "look_left",
                        "look_left -5": "look_left -5", "kick 2": "kick 2", "kick_2": "kick_2",
                        "one leg left 1": "one_leg_left 1", "stand on your head": None, "fly": None, "": None}.items():
        assert spelled(said, {"stand", "turn_left", "look_left", "kick", "kick_2", "one_leg_left"}) == meant


def test_he_turns_to_whoever_asks_and_by_degrees(house, monkeypatch):
    asked, looked = [], []

    def turns(body):
        body.act("stand", wait=True)  # one of the moves it is made of
        time.sleep(1)

    def to_human(body):
        turns(body)
        return {"found": True, "turned_deg": 40, "why": None}

    def by_degrees(body, deg):
        asked.append(deg)
        if deg > 100:
            return {"turned_deg": 0.0, "why": "my cable is too short"}
        turns(body)
        return {"turned_deg": deg, "why": None}
    monkeypatch.setattr(BodyClient, "face", to_human)
    monkeypatch.setattr(BodyClient, "turn", by_degrees)
    monkeypatch.setattr("tonypi.voice.talk.models.ask", lambda prompt, *_, **__: looked.append(prompt) or "Somebody waves.")

    async def run():
        async with house() as h:
            sees = asyncio.create_task(camera())

            def told(text, kind="user_message"):
                return [m for m in h.eleven.got if text in m.get("text", "") and m["type"] == kind]

            async def look_at_me(e):
                assert (await e.calls("act", move="face_human", then=["bow"]))["result"] == {
                    "ok": True, "doing": "turning to your human", "finished": False, "then": ["bow"],
                    "now": STILL_LEARNING.format("face human")}  # and not of the bow, which he can do
                assert (await e.calls("see", question="What do I do?"))["result"]["then"] == ["see"]
                assert h.hub.live.busy() and not told("You have looked")  # first he turns
            await h.somebody_says("Teddy, look at me and bow. What do I do?", look_at_me)
            await soon(lambda: h.hub.body_now().move == "bow", 5)
            await soon(lambda: told("You have looked. Somebody waves."))
            assert told("Your human is in front of you now", "contextual_update")  # no news while there is more to do
            assert not told("stand", "contextual_update")  # not of every single one
            again = await ask(h, "Look at me again.", lambda e: e.calls("act", move="face_human"))
            assert again["result"]["now"] == IF_SILENT[SAID]  # that he is still learning it, once is enough
            await soon(lambda: told("Your human is in front of you now"), 5)
            back = await ask(h, "Turn back to me, please.", lambda e: e.calls("act", move="turn_left", count=90))
            assert back["result"]["doing"] == "turning to your human"  # wherever they are by now
            await soon(lambda: not h.hub.live.busy() and not h.hub.live.talk.row[1], 5)

            async def turn(e):
                refused = (await e.calls("act", move="turn_left", count=120))["result"]
                assert refused == {"ok": False, "why": "You have not turned: my cable is too short"}
                assert (await e.calls("look", to="left"))["result"]["doing"] == "turning left"  # his neck cannot
                await e.hears("No, right.")
                right = (await e.calls("act", move="turn_right"))["result"]
                assert right["doing"] == "turning right" and right["now"] == STILL_LEARNING.format("turn right")
                await e.hears("Two steps to the left, and then kick.")
                left = (await e.calls("act", move="turn_left", count=2, then=["kick_left"]))["result"]
                assert left["ok"] and left["now"] == STILL_LEARNING.format("kick left")
                h.hub.live.talk.row = (*h.hub.live.talk.row[:2], [])
            await h.somebody_says("Turn left.", turn)
            await soon(lambda: told("You have turned 30 degrees to the left.", "contextual_update"))
            assert asked == [120, 40, -45, 30]
            assert not told("40 degrees", "contextual_update") and not told("45 degrees", "contextual_update")  # overtaken

            sees.cancel()
    asyncio.run(run())


def test_what_he_sees_he_is_told_with_how_far_he_got(house, monkeypatch):
    def as_far_as_it_goes(body, deg):
        time.sleep(1)
        return {"turned_deg": 118.0, "why": "that is as far as my cable lets me turn"}
    monkeypatch.setattr(BodyClient, "turn", as_far_as_it_goes)
    monkeypatch.setattr("tonypi.voice.talk.models.ask", lambda *_, **__: "A bookshelf.")

    async def run():
        async with house() as h:
            sees = asyncio.create_task(camera())

            def told():
                return [(m["type"], m["text"]) for m in h.eleven.got if m.get("text", "").startswith("<senses>")]

            async def turns(e):
                assert (await e.calls("act", move="turn_left", count=180))["result"]["ok"]
                assert (await e.calls("see", question="What is there?"))["result"]["then"] == ["see"]
            await h.somebody_says("Teddy, turn around and tell me what you see.", turns)
            await soon(lambda: "A bookshelf." in str(told()), 6)
            (one, turned), (two, seen) = told()
            assert (one, two) == ("contextual_update", "user_message")  # once, and not twice, he has something to say
            assert "118 degrees" in turned and "as far as my cable" in turned and "A bookshelf." in seen
            sees.cancel()
    asyncio.run(run())


def test_he_looks_from_where_his_moves_take_him(house, monkeypatch):
    did, turn_s = [], 0.5

    def turn(body, deg):
        did.append(f"turns {deg}")
        time.sleep(turn_s)
        return {"turned_deg": deg, "why": None}

    def around(body):
        did.append("looks around" if not body.now().busy else "stands up again")
        return {"jpeg": b"wide", "shows": "the room", "why": None}

    def ask_eyes(prompt, *_, **__):
        did.append("looks to one side" if "You have turned" in prompt else "looks")
        return "A bookshelf."
    monkeypatch.setattr(BodyClient, "turn", turn)
    monkeypatch.setattr(BodyClient, "look_around", around)
    monkeypatch.setattr("tonypi.voice.talk.models.ask", ask_eyes)

    async def run():
        async with house() as h:
            sees = asyncio.create_task(camera())

            def told(text, kind="user_message"):
                return [m for m in h.eleven.got if text in m.get("text", "") and m["type"] == kind]

            async def through():
                await soon(lambda: not h.hub.live.busy() and not h.hub.live.talk.row[1], 12)
                await asyncio.sleep(0.1)  # what he was told last is on its way
                done, did[:] = [*did], []
                return done

            async def describes(e):
                assert (await e.calls("act", move="bow"))["result"]["ok"]
                assert (await e.calls("see", eye="around", question="What is there?"))["result"] == {
                    "ok": True, "doing": "bow", "finished": False, "then": ["see"], "now": IF_SILENT[SEEN_LATER]}
            await ask(h, "Teddy, bow, and then describe the room to me.", describes)
            assert await through() == ["looks around", "looks"] and told("You have looked around. A bookshelf.")

            async def turns(e):
                await e.calls("act", move="bow", then=["turn_left 90", "tell them what is there"])
                assert (await e.calls("see", eye="left", question="And there?"))["result"]["then"] == ["see"]
            await ask(h, "Bow, turn to the left and tell me what is there.", turns)
            assert await through() == ["turns 90", "looks"]  # what was to his left is ahead of him now
            assert told("tell them what is there", "contextual_update") and not told("tell them what is there")
            assert told("You have looked. A bookshelf.")

            async def waves(e):
                await e.calls("act", move="wave")
                assert (await e.calls("see", question="Who is there?"))["result"]["doing"] == "looking"
                await soon(lambda: did == ["looks"], 2)  # for that he need not wait
                assert h.hub.body_now().busy
            await ask(h, "Wave to me and tell me who is there.", waves)
            await through()

            async def stops(e):
                await e.calls("act", move="turn_right", count=90)
                await e.calls("see", question="What is there?")
                assert (await e.calls("stop"))["result"]["ok"]
            await ask(h, "Turn right, and what is there? No, better not.", stops)
            assert await through() == ["turns -90"]

            async def asks_again(e):
                await e.calls("act", move="turn_right", count=90, then=["bow"])
                await e.hears("And what do you see now?")
                await e.calls("see", question="What is there?")
                assert [s.split()[0] for s in h.hub.live.talk.row[2]] == ["see", "bow"]
            await ask(h, "Turn right, and then bow.", asks_again)
            assert await through() == ["turns -90", "looks"]
            sees.cancel()
    asyncio.run(run())


def test_what_he_asks_for_in_one_breath_comes_one_after_the_other(house, monkeypatch):
    """A step back and a look came as two calls at once: he looked while he walked, and never told what he saw."""
    did, act = [], Talk._act
    monkeypatch.setattr(Talk, "_act", lambda *a: time.sleep(0.3) or act(*a))  # his body is asked first
    monkeypatch.setattr(BodyClient, "turn",
                        lambda body, deg: did.append(deg) or time.sleep(1.0) or {"turned_deg": deg, "why": None})
    monkeypatch.setattr("tonypi.voice.talk.models.ask",
                        lambda *_, **__: did.append("looks") or time.sleep(0.5) or "A bookshelf.")

    async def run():
        async with house() as h:
            sees = asyncio.create_task(camera())

            async def at_once(e):
                await e.speaks("Turning, and then I look.", 0.2)
                turn, look = await asyncio.gather(e.calls("act", move="turn_left", count=90),
                                                  e.calls("see", question="What is there?"))
                assert turn["result"]["doing"] == look["result"]["doing"] == "turning left"
                await soon(lambda: e.got[-1].get("text", "").startswith("<senses>You have looked. A bookshelf."))
                assert e.got[-2]["result"] == json.dumps(look["result"])  # first the answer, and then what he sees
            await ask(h, "Teddy, turn left and tell me what is there.", at_once)
            assert did == [90, "looks"]

            async def stops(e):  # that waits for nothing, and what waits for its turn he does not begin any more
                nod, bow = (asyncio.create_task(e.calls("act", move=move)) for move in ("nod", "bow"))
                await soon(lambda: h.hub.live.talk.calls == 2)
                assert (await e.calls("stop"))["result"]["ok"] and not nod.done()
                assert not (await nod)["result"]["ok"] and (await bow)["result"] == STOPPED
            await ask(h, "Nod, and then bow. No, stop.", stops)
            await soon(lambda: not h.hub.live.busy())
            assert h.tony.d.latest is None or h.tony.d.latest.skill != "bow"

            async def is_held(e):
                await e.speaks("I am turning.", 0.2)
                await e.calls("act", move="turn_left", count=45)
                look = asyncio.create_task(e.calls("see", question="What do you see?"))
                await soon(lambda: h.hub.live.talk.owed)
                h.hub.stop_body("a shout", latch=False)
                assert (await look)["result"] == STOPPED
            await ask(h, "Turn a little further, and tell me what you see.", is_held)
            sees.cancel()
    asyncio.run(run())


def test_what_he_has_seen_and_said_he_does_not_do_again(house, neck, monkeypatch):
    did = []

    def around(body):
        did.append("looks around")
        return {"jpeg": b"wide", "shows": "the room", "why": None}
    monkeypatch.setattr(BodyClient, "look_around", around)
    monkeypatch.setattr("tonypi.voice.talk.models.ask", lambda prompt, *_, **__: did.append("looks at it") or "A bookshelf.")

    async def run():
        async with house() as h:
            sees = asyncio.create_task(camera())

            def told(text):
                return [m["text"] for m in h.eleven.got if text in m.get("text", "") and m["type"] == "user_message"]

            async def once_more(e):
                await e.calls("act", move="bow")
                await e.speaks("Bowing.", 0.3)
                look = asyncio.create_task(e.calls("see", timeout=15, eye="around"))
                await soon(lambda: told("You have looked around"), 12)
                return [a["result"] for a in (await look, await e.calls("act", move="bow", then=["see around"]),
                                              await e.calls("see", eye="around", question="What is around me?"))]
            look, bow, again = await ask(h, "Teddy, bow and have a look around.", once_more)
            assert look["finished"] and bow["finished"] and again["finished"]
            assert bow["now"] == again["now"] == ("You have looked around. A bookshelf. That was just now, so look no further. "
                                                  "Tell them.")
            assert did == ["looks around", "looks at it"] and h.tony.d.latest.skill == "bow"
            assert len([m for m in h.eleven.got if "bow: done" in m.get("text", "")]) == 1

            async def closer(e):
                await e.calls("see")
                await soon(lambda: told("You have looked. A bookshelf."), 8)
                await e.speaks("A bookshelf.", 0.3)
                return (await e.calls("see"))["result"], (await e.calls("see", question="Is there a cat on it?"))["result"]
            same, cat = await ask(h, "And ahead of you? Is there a cat?", closer)
            assert same["now"] == SAID and cat["now"] == SEEN_LATER  # that he does not know yet
            await soon(lambda: len(told("You have looked. A bookshelf.")) == 2, 8)

            for words, heard in (("I am looking. It is Friday, by the way.", "It is Friday, by the way."),
                                 ("Turning is new to me, so I may stumble. I will look when I am there, and tell you.", ""),
                                 ("Up. My neck goes no further than this.", "")):
                n = len(told("You have looked. A bookshelf."))

                async def says(e):
                    await e.speaks(words, 0.5)
                    await e.calls("see", timeout=15)
                await ask(h, f"What is there, and what else, {n}?", says)
                last = (await soon(lambda: told("You have looked. A bookshelf.")[n:], 8))[0]
                assert last.endswith(f"A bookshelf.{HEARD.format(heard) if heard else TELL}</senses>")
            sees.cancel()
    asyncio.run(run())


def test_from_one_place_he_looks_only_once(house, neck, monkeypatch):
    slow, looks = [0.1], []

    def seen(prompt, pictures, *_, **__):
        looks.append("looks")
        time.sleep(slow[0])
        return {b"left": "A door.", b"right": "A window."}.get(pictures[0], "A bookshelf.")
    monkeypatch.setattr("tonypi.voice.talk.models.ask", seen)
    monkeypatch.setattr(Talk, "_from_the_side", lambda talk, side: time.sleep(0.3) or side.encode())

    async def run():
        async with house() as h:
            sees = asyncio.create_task(camera())

            def told(text):
                return [m["text"] for m in h.eleven.got if text in m.get("text", "") and m["type"] == "user_message"]

            async def takes(n, words, does):
                """Told that in one breath he looks so many times, and tells what he sees no more often."""
                h.eleven.got.clear()
                looks.clear()
                got = await ask(h, words, does)
                await soon(lambda: not h.hub.live.busy() and not h.hub.live.talk.row[1], 12)
                await asyncio.sleep(0.3)
                assert len(looks) == len(told("You have looked")) == n
                return got

            async def in_other_words(e):
                await e.calls("see", question="Can I see their shoes, and what are they like?")
                await soon(lambda: told("You have looked."), 8)
                return (await e.calls("see", question="Can I see their shoes now?"))["result"]
            again = await takes(1, "Teddy, can you see my shoes?", in_other_words)
            assert again == {"ok": True, "finished": True, "now": SEEN_NOW.format("You have looked. A bookshelf.")}

            async def closer(e):  # that they have asked for, and he had not
                await e.calls("see", question="Are shoes visible?")
                await soon(lambda: told("You have looked."), 8)
                assert (await e.calls("see", question="Are the person's shoes in the picture?"))["result"]["finished"]
                return (await e.calls("see", question="Which color are the shoes?"))["result"]
            assert not (await takes(2, "Which color are the shoes that I have on?", closer))["finished"]

            async def promises(e):
                await e.calls("act", move="bow")
                await e.speaks("Bowing. When I am up again I will tell you.", 0.2)
            await takes(1, "Bow, and tell me what I am holding.", promises)

            async def sways(e):  # he stands still for a moment before he looks
                await e.calls("act", move="bow")
                await soon(lambda: h.hub.live.talk.row[1] == SEES, 8)
                await e.calls("see", question="What are they holding?")
            await takes(1, "Bow, and tell me what I am holding in my hand.", sways)

            async def left(e):
                await e.calls("act", move="bow", then=["look left"])  # as some models write it
                await soon(lambda: told("You have looked."), 8)
                assert (await e.calls("see", eye="left"))["result"]["finished"]
            await takes(1, "Bow, look to your left, and tell me what is there.", left)

            async def glances(e):  # and he is at it when he asks for it once more
                await e.calls("act", move="bow")
                await soon(lambda: h.hub.live.talk.row[1] == "looking to your left", 8)
                await e.calls("see", eye="left", question="What is there?")
            await takes(1, "Bow, look to your left, and tell me what is there.", glances)

            async def turns_his_head(e):  # there he has just glanced, and that he is up is no word about it
                await e.calls("see", eye="left")
                await soon(lambda: told("You have looked to your left."), 8)
                await e.speaks("I am up.", 0.2)
                got = (await e.calls("look", to="left"))["result"]
                await e.speaks("A door is there.", 0.2)
                return got, (await e.calls("see", eye="left"))["result"]
            got, again = await takes(1, "Get up, look to your left, and tell me what is there.", turns_his_head)
            assert got == {"ok": True, "finished": True, "now": SEEN_NOW.format("You have looked to your left. A door.")}
            assert again == {"ok": True, "finished": True, "now": SAID} and abs(h.hub.body_now().head[0]) < 1

            async def around(e):  # his head is back, and somebody with eyes has the picture
                await e.calls("act", move="bow", then=["look around", "tell them what you see"])
                await soon(lambda: told("You have done that."), 8)
                await e.calls("see", eye="around", timeout=15)
                await soon(lambda: told("You have looked around."), 12)
            slow[0] = 1
            monkeypatch.setattr(BodyClient, "look_around", lambda body: {"jpeg": b"wide", "shows": 100, "why": None})
            await takes(1, "Bow, have a look around, and tell me what you see.", around)
            assert not any("tell them what you see" in text for text in told("You have done that."))

            async def ahead_and_around(e):  # the one is not the other
                await e.calls("see")
                await e.calls("act", move="bow", then=["look around"])
                await soon(lambda: told("You have looked."), 8)
                await e.speaks("A bookshelf.", 0.2)
                await soon(lambda: any("look around" in text for text in told("You have done that.")), 8)
            await takes(1, "What do you see? Bow, and have a look around.", ahead_and_around)

            async def down(e):
                await e.calls("see", question="Can I see their shoes?")
                await soon(lambda: told("You have looked."), 8)
                await e.calls("look", to="down")
            await takes(2, "When you see my shoes, bow.", down)

            async def while_somebody_looks(e):  # when he has bowed he asks for it once more
                await e.calls("act", move="bow", then=["tell them what they are wearing"])
                await e.speaks("Bowing.", 0.2)
                first = asyncio.create_task(e.calls("see", timeout=15))
                await soon(lambda: not h.hub.live.talk.row[1], 8)
                assert (await e.calls("see", timeout=15))["result"]["finished"] and (await first)["result"]["ok"]
            slow[0] = 5
            await takes(1, "Bow, and then tell me what I am wearing.", while_somebody_looks)
            assert not told("You have done that.")

            async def at_once(e):  # by the time that he has bowed they have heard it
                await e.calls("act", move="bow", then=["tell them what they are wearing"])
                await e.calls("see")
                await soon(lambda: told("You have looked."), 2)
                await e.speaks("A grey hoodie.", 0.2)
            slow[0] = 0.1
            await takes(1, "Bow, and then tell me what I have on.", at_once)
            assert not told("You have done that.")

            async def to_the_side(e):  # he had forgotten to look, and his own program did it
                await e.calls("act", move="bow", then=["look_left"])
                await soon(lambda: told("You have looked."), 12)
                return (await e.calls("see", eye="left"))["result"]
            assert (await takes(1, "Bow and look to your left. What is there?", to_the_side))["finished"]

            async def both(e):
                await e.speaks("Let me see.", 0.2)
                sides = [asyncio.create_task(e.calls("see", eye=side, timeout=15)) for side in ("left", "right")]
                await soon(lambda: told("You have looked to your left. A door."), 8)
                await e.calls("see", eye="right", question="And on the right?", timeout=15)  # not the door once more
                await asyncio.gather(*sides)
                await soon(lambda: told("You have looked to your right. A window."), 2)
            await takes(2, "What is on your left, and on your right?", both)
            sees.cancel()
    asyncio.run(run())


def test_told_what_he_sees_he_does_not_take_the_same_way_again(house, neck, monkeypatch):
    did = []

    def turn(body, deg):
        did.append(f"turns {deg}")
        time.sleep(0.3)
        return {"turned_deg": deg, "why": None}
    monkeypatch.setattr(BodyClient, "turn", turn)
    monkeypatch.setattr(BodyClient, "face", lambda body: did.append("faces") or {"found": True, "turned_deg": 40, "why": None})
    monkeypatch.setattr("tonypi.voice.talk.models.ask", lambda *_, **__: "A door. Nobody is there.")

    async def run():
        async with house() as h:
            sees = asyncio.create_task(camera())

            async def goes(e):
                h.eleven.got.clear()
                did.clear()
                await e.calls("act", move="turn_right", count=45)
                await e.speaks("Turning right.", 0.2)
                look = asyncio.create_task(e.calls("see", timeout=15))
                news = await soon(lambda: [m["text"] for m in e.got if "You have looked." in m.get("text", "")], 12)
                return news[0], (await e.calls("act", move="turn_right", count=45, timeout=15))["result"], await look
            news, again, _ = await ask(h, "Teddy, turn right, and if somebody is there, wave.", goes)
            assert news.endswith(f"Nobody is there.{TELL.replace(' If', DID.format('`turn_right`') + ' If')}</senses>")
            assert again["finished"] and again["now"] == SEEN_NOW.format("You have looked. A door. Nobody is there.") + IF_SO
            assert did == ["turns -45"]
            await h.eleven.calls("act", move="turn_right", count=45, then=["wave"])  # that is new
            await soon(lambda: h.tony.d.latest and h.tony.d.latest.skill == "wave", 5)
            await soon(lambda: not h.hub.live.busy() and not h.hub.live.talk.row[1], 8)
            assert did == ["turns -45"]

            for words in ("Go to the window, and tell me what you see.", "Turn right until you see the window."):
                news, again, _ = await ask(h, words, goes)  # there he may have to go on
                assert news.endswith(f"Nobody is there.{TELL}</senses>") and not again["finished"]
                await soon(lambda: not h.hub.live.busy() and not h.hub.live.talk.row[1], 8)
                assert did == ["turns -45"] * 2

            async def to_them(e):  # and turned to them, he looks at them
                h.eleven.got.clear()
                did.clear()
                await e.calls("act", move="turn_left", count=90, then=["look_human"])
                await e.speaks("Turning back to you.", 0.2)
                look = asyncio.create_task(e.calls("see", timeout=15))
                await soon(lambda: any("You have looked." in m.get("text", "") for m in e.got), 12)
                again = (await e.calls("act", move="turn_left", count=90, then=["look_human"], timeout=15))["result"]
                return again, (await e.calls("look", to="human"))["result"], await look
            again, head, _ = await ask(h, "Turn back to me, and tell me what I have in my hand.", to_them)
            now = SEEN_NOW.format("You have looked. A door. Nobody is there.")
            assert again["finished"] and again["now"] == now and head == {"ok": True, "finished": True, "now": now}
            assert did == ["faces"]
            sees.cancel()
    asyncio.run(run())


def test_that_he_is_up_is_no_word_about_what_he_sees():
    for text in ("I am up.", "Up again.", "There.", "Sitting. And looking around now.", "I've stepped closer.",
                 "Turning back to you now.", "I am looking at you."):
        assert all(map(AT_THAT.search, sentences(text))), text
    for text in ("Nobody.", "Nothing.", "A rubber duck.", "There is a door.", "I'm looking at a white door.",
                 "You are holding a cup.", "Standing in front of me is a person."):
        assert not any(map(AT_THAT.search, sentences(text))), text


def test_what_depends_on_a_look_waits_for_it(house, neck, monkeypatch):
    monkeypatch.setattr("tonypi.voice.talk.models.ask", lambda *_, **__: time.sleep(0.8) or "A door. Nobody is there.")

    async def run():
        async with house() as h:
            sees = asyncio.create_task(camera())

            async def looks_and_waves(e):
                h.eleven.got.clear()
                await e.speaks("Looking.", 0.2)
                look = asyncio.create_task(e.calls("see", timeout=15))
                await asyncio.sleep(0.2)
                wave = (await e.calls("act", move="wave", timeout=15))["result"]
                return wave, any("You have looked." in m.get("text", "") for m in h.eleven.got), (await look)["result"]
            wave, _, look = await ask(h, "Teddy, if somebody is there, wave.", looks_and_waves)
            assert wave == UNSEEN and look["finished"] and not h.hub.body_now().busy
            await soon(lambda: any("Nobody is there." in m.get("text", "") for m in h.eleven.got))
            assert (await h.eleven.calls("act", move="wave"))["result"]["ok"]  # by now he knows
            await soon(lambda: not h.hub.live.busy(), 8)
            wave, knew, _ = await ask(h, "Who is there? And wave.", looks_and_waves)
            assert wave["ok"] and not knew  # that does not depend on it
            await soon(lambda: not h.hub.live.busy(), 8)
            for words, move, first in (
                    ("If I am holding something yellow, clap.", "clap", True), ("Whenever you see me, nod.", "nod", True),
                    ("If you can see the door, go there.", "turn_left", False), ("If it is Friday, wave.", "wave", False)):
                got = (await ask(h, words, lambda e: e.calls("act", move=move)))["result"]
                assert (got == LOOK_FIRST) == first
                h.hub.live.talk.row = (None, "", [])
            sees.cancel()
    asyncio.run(run())


def test_what_he_sees_they_hear_also_when_nobody_is_there(house, neck, monkeypatch):
    did = []
    monkeypatch.setattr("tonypi.voice.talk.SILENT_S", 0.5)
    monkeypatch.setattr("tonypi.voice.talk.models.ask", lambda prompt, *_, **__: did.append("looks") or "A white door.")

    async def run():
        async with house() as h:
            sees = asyncio.create_task(camera())
            look = BodyClient.look
            monkeypatch.setattr(BodyClient, "look", lambda *a, **k: did.append("turns his head") or look(*a, **k))

            def told(text):
                return [m["text"] for m in h.eleven.got if text in m.get("text", "") and m["type"] == "user_message"]

            for asked, says, waits in (
                    ("Is somebody there? Then wave.", "", True), ("What do you see now?", "A white door.", False),
                    ("And your eyes?", "", False), ("And who is there?", "And looking at it now.", True)):
                h.eleven.got.clear()
                await ask(h, asked, lambda e: e.calls("see"))
                await soon(lambda: told("You have looked. A white door."), 8)
                if says:
                    await h.eleven.speaks(says, 0.3)
                await asyncio.sleep(1.5)
                assert len(told(WAITING)) == waits

            async def looks_left(e):  # from there, and not before his head has turned
                await e.calls("act", move="bow", then=["look_left"])
                await e.calls("see", eye="left")
            did.clear()
            await ask(h, "Bow, and look to your left. What is there?", looks_left)
            await soon(lambda: told("You have looked. A white door.")[1:], 12)
            assert did == ["turns his head", "looks"]
            sees.cancel()
    asyncio.run(run())


def test_he_looks_even_when_he_has_forgotten_it(house, neck, monkeypatch):
    did, why = [], []

    def turn(body, deg):
        did.append(f"turns {deg}")
        time.sleep(0.3)
        return {"turned_deg": deg / 2, "why": why.pop()} if why else {"turned_deg": deg, "why": None}

    def around(body):
        did.append("looks around")
        return {"jpeg": b"wide", "shows": "the room", "why": None}
    monkeypatch.setattr(BodyClient, "turn", turn)
    monkeypatch.setattr(BodyClient, "face", lambda body: time.sleep(0.3) or {"found": True, "why": None})
    monkeypatch.setattr(BodyClient, "look_around", around)
    monkeypatch.setattr(Talk, "_from_the_side", lambda talk, side: time.sleep(0.3) or side.encode())
    monkeypatch.setattr("tonypi.voice.talk.models.ask", lambda prompt, *_, **__: did.append(prompt) or "A bookshelf.")

    async def run():
        async with house() as h:
            sees = asyncio.create_task(camera())

            def told(text, kind="user_message"):
                return [m for m in h.eleven.got if text in m.get("text", "") and m["type"] == kind]

            async def through():
                await soon(lambda: not h.hub.live.busy() and not h.hub.live.talk.row[1], 12)
                done, did[:] = [*did], []
                return done
            await ask(h, "Teddy, turn left and tell me what you see there.",
                      lambda e: e.calls("act", move="turn_left", count=90))
            turned, looked = await through()
            assert turned == "turns 90" and 'You have just been asked: "what you see there".' in looked
            await soon(lambda: told("You have looked. A bookshelf."))
            assert told("You have turned 90 degrees", "contextual_update")

            why.append("that is as far as my cable lets me turn")  # and he hears of it together with what he sees
            await ask(h, "Turn right and describe the room.", lambda e: e.calls("act", move="turn_right", count=90))
            assert [d[:12] for d in await through()] == ["turns -90", "looks around", "You have jus"]  # and only once
            await soon(lambda: told("You have looked around. A bookshelf."))
            assert told("as far as my cable", "contextual_update") and not told("as far as my cable")

            await ask(h, "Look up, and tell me what you see there.", lambda e: e.calls("look", to="up"))
            up, = await through()
            assert 'You have just been asked: "what you see there".' in up
            await ask(h, "Turn your head to the left, and if somebody is there, wave.", lambda e: e.calls("look", to="left"))
            left, = await through()
            assert 'You have just been asked: "if somebody is there, wave".' in left
            await ask(h, "Bow, and look to your right. What is there?", lambda e: e.calls("act", move="bow"))
            assert len(await through()) == 1  # and not at what is ahead of him
            await soon(lambda: told("You have looked to your right. A bookshelf."))

            async def aside(e):  # what is ahead does not help him, and he says no word about it
                n = len(told("You have looked. A bookshelf."))
                await e.calls("see", question="Is there a lamp?")
                await soon(lambda: len(told("You have looked. A bookshelf.")) > n, 8)
                await e.calls("look", to="left")
            await ask(h, "Can you tell me whether there is a lamp?", aside)
            assert len(await through()) == 2

            for no_look in "Turn left and tell me a story there.", "Turn left, and tell me what you saw on the way.":
                await ask(h, no_look, lambda e: e.calls("act", move="turn_left", count=90))
                assert await through() == ["turns 90"]

            for words, looks in ("Waving. That is you, and nobody else.", 0), ("I wave.", 1):
                async def waves(e):
                    await e.calls("act", move="wave_right")
                    await e.speaks(words, 0.5)
                await ask(h, "Wave, and tell me who is there.", waves)
                assert len(await through()) == looks  # unless he has told them what he saw before

            async def goes_on(e):  # and only once
                await e.calls("act", move="turn_left", count=90)
                await soon(lambda: did[1:], 8)
                await soon(lambda: told("You have looked. A bookshelf."), 8)
                await e.speaks("A bookshelf.", 0.2)
                await e.calls("act", move="turn_right", count=90)
            h.eleven.got.clear()
            await ask(h, "Turn left, tell me what is there, and turn right again.", goes_on)
            left, looked, right = await through()
            assert (left, right) == ("turns 90", "turns -90") and "what is there" in looked

            async def bows(e):  # he does not bow once more because he was told what he sees
                await e.calls("act", move="face_human", then=["bow"])
                await e.calls("see", question="What is it?")
                await soon(lambda: len(told("You have looked. A bookshelf.")) == 2, 8)
                assert (await e.calls("act", move="bow"))["result"]["doing"] == "bow"
                await soon(lambda: h.hub.body_now().move == "bow")
                assert h.hub.body_now().job == 4  # and the first three were a bow and two waves
            await ask(h, "Look at me, bow, and tell me what I am holding.", bows)
            await through()

            async def bows_and_looks(e):
                job = (await e.calls("act", move="bow"))["result"]["job"]
                await e.calls("see", question="What is it?")
                await soon(lambda: len(told("You have looked. A bookshelf.")) == n, 8)
                await through()
                once_more = (await e.calls("act", move="bow"))["result"]
                return once_more["finished"] and "job" not in once_more, h.tony.d.latest.id - job
            n = 3
            assert await ask(h, "Bow, and tell me what I am wearing.", bows_and_looks) == (True, 0)  # that is done
            n = 4
            assert await ask(h, "Bow, tell me what you see, and bow again.", bows_and_looks) == (False, 1)
            await through()
            sees.cancel()
    asyncio.run(run())


def test_nobody_hears_what_he_only_thinks(house, monkeypatch):
    monkeypatch.setattr(BodyClient, "turn", lambda body, deg: time.sleep(1.5) or {"turned_deg": deg, "why": None})
    eyes = []
    monkeypatch.setattr("tonypi.voice.talk.models.ask",
                        lambda *_, **__: eyes.append(1) or time.sleep(0.5) or "A bookshelf.")

    async def run():
        async with house() as h:
            sees = asyncio.create_task(camera())
            for words_first, thought in (
                    True, "I'll call `act` with turn_left 90, and `see` comes into `then`, so that I turn first."), (
                    False, "The `see` goes into `then`: I will turn to the left first, and I will look afterwards. Good."):
                async def thinks_aloud(e):
                    e.words_first = words_first
                    await e.speaks(thought, 4.0)
                    got = await e.calls("act", move="turn_left", count=90)
                    assert got["result"]["doing"] == "turning left"  # and he does not wait until that is over
                    e.words_first = True
                    await e.speaks("Turning left." if words_first else "Left it is.", 0.5)
                    look = asyncio.create_task(e.calls("see", question="What is there?", timeout=12))
                    await soon(lambda: h.hub.live.talk.will_see)
                    await e.speaks("I have turned. Looking now.", 1.0)
                    seen = len(eyes)
                    await soon(lambda: len(eyes) > seen, 5)
                    await e.speaks("Still at it. I can see somebody, or nobody, and soon I will know which of the two.", 1.0)
                    assert (await look)["result"]["now"] == SEEN_LATER
                await ask(h, "Teddy, turn left and tell me what is there.", thinks_aloud)
                await soon(lambda: not h.hub.live.busy() and not h.hub.live.talk.row[1], 8)
                assert said()[-1] == ("Turning left." if words_first else "Left it is.")
                assert not any("call" in s or "goes into" in s or "have turned" in s or "Still" in s for s in said())

            async def too_soon(e):
                await e.calls("act", move="wave_right")
                await e.calls("see", question="Who is there?")
                await e.speaks("Waving. I can only see somebody with a green hat.", 1.0)
            await ask(h, "Wave, and tell me who is there.", too_soon)
            await soon(lambda: said()[-1] == "Waving.", 5)
            await soon(lambda: not h.hub.live.busy() and not h.hub.live.talk.row[1], 8)

            async def in_two_parts(e):
                await e.calls("see", question="What is there?")
                await e.speaks("I look.\n\nThere is a room, and in it there is a bear who has not looked yet.", 1.0)
            await ask(h, "And what is there now?", in_two_parts)
            await soon(lambda: said()[-1] == "I look.", 5)
            await soon(lambda: not h.hub.live.busy(), 8)

            for joke in "Why do bears turn round? Because they can.", (
                    "There was once a lighthouse keeper who had never looked at the sea, because he only worked at night."):
                async def tells(e):
                    await e.speaks("Turning again.", 0.5)
                    await e.calls("act", move="turn_left", count=90)
                    await e.calls("see", question="What is there?")
                    await e.speaks(joke, 1.0)
                await ask(h, "Turn left, tell me a joke, and then what you see.", tells)
                await soon(lambda: said()[-1] == joke, 5)
                await soon(lambda: not h.hub.live.busy() and not h.hub.live.talk.row[1], 8)
            sees.cancel()
    asyncio.run(run())


def test_he_comes_when_he_is_called_and_goes_back(house, monkeypatch):
    def walks(there, cm, why=None, seconds=1.0):
        def walk(body):
            time.sleep(seconds)
            return {"there": there, "walked_cm": cm, "person": None, "why": why}
        return walk

    async def run():
        async with house() as h:
            def told(text, kind="user_message"):
                return [m for m in h.eleven.got if text in m.get("text", "") and m["type"] == kind]

            async def asked(words, move, body, **more):
                monkeypatch.setattr(BodyClient, "come" if move == "walk_to_human" else "go_back", body)
                return (await ask(h, words, lambda e: e.calls("act", move=move, **more)))["result"]
            got = await asked("Teddy, come here.", "walk_to_human", walks(True, 42.0))
            assert got == {"ok": True, "doing": "walking to your human", "finished": False,
                           "now": STILL_LEARNING.format("walk to human")}
            h.hub.looks_up = False
            h.hub.look_up()  # somebody talks to him, but he looks at the floor before his feet
            assert not h.hub.looks_up and not told("You stand")
            await soon(lambda: told("You stand in front of your human now."), 5)

            far = "a black cable is right in front of me"
            await asked("Closer, and then bow.", "walk_to_human", walks(True, 0.0, seconds=0.5), then=["bow"])
            await soon(lambda: told("Your human is right in front of you already", "contextual_update"))
            await soon(lambda: h.hub.body_now().move == "bow")
            assert await asked("Come here.", "walk_to_human", walks(False, 0.0, far, 0)) == {
                "ok": False, "why": f"You have not walked to your human: {far}"}
            assert (await asked("Come here.", "walk_to_human", walks(False, 15.4, far, 0.5)))["ok"]
            await soon(lambda: told(f"You have walked 15 cm to your human and are not there yet: {far}."))

            assert (await asked("Go home.", "go_back", walks(True, 30.0)))["doing"] == "walking back to your place"
            await soon(lambda: told("You are back at your place."), 5)
            await asked("Go home.", "go_back", walks(True, 0.0, seconds=0.5))
            await soon(lambda: told("You are at your place already. From here you can walk again as far as your cable goes."))
            await asked("Go home.", "go_back", walks(False, 5.0, "I was given something else to do", 1.5))
            await ask(h, "Wave.", lambda e: e.calls("act", move="wave"))
            await soon(lambda: h.hub.body_now().move == "wave_right")
            await asyncio.sleep(1.5)
            assert not told("something else to do")  # he knows that
    asyncio.run(run())


def test_on_his_way_to_somebody_his_arms_and_his_head_are_still(house, monkeypatch):
    """Between two short walks he looks at the floor. A nod beside "Coming." had ended that."""
    monkeypatch.setattr("tonypi.voice.hands.CHANCE", (1.0,))  # small gestures whenever he says something
    played = []
    monkeypatch.setattr("tonypi.voice.hands.Hands._play", lambda self, name: played.append(name) or 0.3)
    monkeypatch.setattr(BodyClient, "come", lambda self: time.sleep(2.5) or {
        "there": True, "walked_cm": 30.0, "person": None, "why": None})

    async def run():
        async with house() as h:
            monkeypatch.setattr(h.tony.d.touch, "feed", lambda *a: [])
            h.tony.d.touch.held = False

            async def comes(e):
                await e.calls("act", move="walk_to_human")
                await e.speaks("👍 I am on my way to you, slowly and with great care.", 2.0)
            await h.somebody_says("Teddy, come here.", comes)
            await soon(lambda: h.hub.audio.talking)
            assert h.hub.live.talk.turning
            await asyncio.sleep(1.5)
            assert h.hub.audio.talking and h.hub.live.talk.turning and not played
            await soon(lambda: not h.hub.live.talk.turning, 3)
            await h.somebody_says("Thank you.", lambda e: e.speaks("👍 You are welcome. It was not very far to go.", 2.0))
            await soon(lambda: "nod" in played)
    asyncio.run(run())


def test_after_a_move_that_went_wrong_he_does_the_next_one(house, monkeypatch):
    """Not when it would lead somewhere else from there, nor after a stop, nor when he could not get up."""
    def turn(body, deg):
        time.sleep(0.5)
        return {"turned_deg": 28.0, "why": "my cable is too short"}
    monkeypatch.setattr(BodyClient, "turn", turn)

    async def run():
        async with house() as h:
            perform, did, late = h.tony.d.body.perform, [], [0.0]

            def too_hot(move, *a, **k):
                if move == "bow":
                    time.sleep(late[0])
                    raise ValueError("my left knee is too hot")
                did.append(move)
                return perform(move, *a, **k)
            monkeypatch.setattr(h.tony.d.body, "perform", too_hot)

            async def news(text, move, *then, does=(), joke=""):
                async def begins(e):
                    await e.calls("act", move=move, then=list(then))
                    if joke:
                        await e.speaks(joke)
                h.eleven.got.clear()
                did.clear()
                await ask(h, "Teddy, do this, and then that.", begins)
                await soon(lambda: any(text in m.get("text", "") and m["type"] == "user_message" for m in h.eleven.got), 8)
                await soon(lambda: [m for m in did if m != "stand"] == list(does) and not h.hub.live.talk.row[1], 8)
                assert len([m for m in h.eleven.got if m["type"] == "user_message"]) == 1  # all of it at once
            rest = ". You have gone on with: {}.</senses>"
            cable = "28 degrees to the left: my cable is too short"
            hot = "bow: did not begin. my left knee is too hot"
            await news(f"{cable}. {hot}{rest.format('wave')}", "turn_left", "bow", "bow", "wave", does=["wave"])
            await news(cable + rest.format("wave, shrug"), "turn_left", "wave", "shrug", does=("wave", "shrug"))
            await news(cable + rest.format("wave").replace("</senses>", NOT_TWICE + "</senses>"), "turn_left", "wave",
                       does=["wave"],
                       joke="A robot goes to the doctor. The doctor finds a loose screw. The robot says thank you.")
            astray = ". So you have left out {}: from here it would lead somewhere else"
            await news(cable + ".</senses>", "turn_left")
            await news(cable + ". Then do the rest of what they asked you for: say something nice.</senses>", "turn_left",
                       "say something nice")
            await news(cable + astray.format("walk_forward 3") + ".</senses>", "turn_left", "walk_forward 3")

            # and then he does not walk by himself, whatever he calls it
            async def refused(e, **args):
                got = (await e.calls("act", **args))["result"]
                return not got["ok"] and "Do it only when your human asks for it again" in got["why"]
            assert await refused(h.eleven, move="walk_forward", count=3)
            assert await refused(h.eleven, move="turn_left", count=60)
            assert await refused(h.eleven, move="wave", then=["bow", "step right 2"])
            assert not await refused(h.eleven, move="wave")
            await h.hub.live.talk.tell("<senses>It is getting dark.</senses>")
            assert await refused(h.eleven, move="walk_forward", count=3)
            assert not await ask(h, "Then walk three steps.", partial(refused, move="walk_forward", count=3))

            # his cable is at its end already: that is the answer to the call
            with monkeypatch.context() as m:
                m.setattr(BodyClient, "turn", lambda body, deg: {"turned_deg": 0.0, "why": "my cable is too short"})
                got = await ask(h, "Turn left, wave and turn right.", lambda e: e.calls(
                    "act", move="turn_left", then=["wave", "turn_right"]))
                assert got["result"] == {
                    "ok": False, "why": "You have not turned: my cable is too short", "and_then":
                    "So you have left out turn_right: from here it would lead somewhere else. You have gone on with: wave."}
                await soon(lambda: did[-1:] == ["wave"])
            await news(cable + astray.format("walk_forward 3, turn_right 90") + rest.format("shrug"),
                       "turn_left", "walk_forward 3", "shrug", "turn_right 90", does=["shrug"])
            await news(hot + ".</senses>", "wave", "bow", does=["wave"])

            async def refuses(and_then):  # nor when his body gives up at once
                h.eleven.got.clear()
                got = await ask(h, "Bow, and then wave.", lambda e: e.calls("act", move="bow", then=["wave"]))
                assert got["result"] == {"ok": False, "why": "my left knee is too hot", "and_then": and_then}
                return got["result"]
            n = did.count("wave")
            same = await refuses("You have gone on with: wave.")
            await soon(lambda: did.count("wave") == n + 1)
            assert (await h.eleven.calls("act", move="bow", then=["wave"]))["result"] == same  # and he does not wave twice
            assert (await h.eleven.calls("act", move="wave"))["result"] | {"finished": True} == {
                "ok": True, "doing": "wave", "finished": True, "now": IF_SILENT[SAID]}  # when it is over, too
            await soon(lambda: not h.hub.live.talk.row[1], 8)
            assert did.count("wave") == n + 1
            await ask(h, "Wave once more.", lambda e: e.calls("act", move="wave"))
            await soon(lambda: did.count("wave") == n + 2)
            with monkeypatch.context() as m:
                now = BodyClient.now
                m.setattr(BodyClient, "now", lambda body: (s := now(body)) and replace(s, flags=s.flags | 4))  # he lies
                await refuses("What was to come after that you have not done: wave.")
            await asyncio.sleep(0.3)
            assert not any("too hot" in m.get("text", "") for m in h.eleven.got)
            late[0] = 0.3  # it had begun
            await news(hot.replace("did not begin", "failed") + rest.format("wave"), "bow", "wave", does=["wave"])
            h.eleven.got.clear()  # and the joke does not depend on his knee
            await ask(h, "Bow, and then tell me a joke.", lambda e: e.calls("act", move="bow"))
            await soon(lambda: any(f"too hot.{AND_THEN}</senses>" in m.get("text", "") for m in h.eleven.got), 8)
            await h.eleven.speaks("👋 The wave is done.")
            await soon(lambda: said()[-1:] == ["The wave is done."])
            assert not h.hub.live.talk.hands._chosen  # and his arm does not do it again
            h.hub.live.talk.row = (None, "dance_6", [])  # one he has made up: nobody tells him its number
            bus.publish("moved", {"job": 99, "move": "dance_6", "result": "failed", "error": "my right hip is too hot"})
            await soon(lambda: any("hip" in m.get("text", "") and m["type"] == "user_message" for m in h.eleven.got))

            h.eleven.got.clear()
            await ask(h, "Nod, and then wave.", lambda e: e.calls("act", move="nod", then=["wave"]))
            await asyncio.sleep(0.2)
            h.hub.stop_body("a shout", latch=False)
            await soon(lambda: not h.hub.live.talk.row[1])
            await asyncio.sleep(0.7)
            assert not any("have not done" in m.get("text", "") or "did not work" in m.get("text", "") for m in h.eleven.got)
    asyncio.run(run())


def test_he_looks_aside_and_turns_back(house, monkeypatch):
    asked, looked, faces, now, startled = [], [], [0.0], BodyClient.now, []

    def turn(body, deg):
        asked.append(round(deg))
        body.act("stand", wait=True)  # one of the moves it is made of
        if startled:  # by a shout: he gets half the way
            faces[0] += deg / 2
            return {"turned_deg": deg / 2, "why": startled.pop()}
        faces[0] += deg
        return {"turned_deg": deg, "why": None}
    monkeypatch.setattr(BodyClient, "turn", turn)
    monkeypatch.setattr(BodyClient, "now", lambda body: (s := now(body)) and replace(s, heading=faces[0]))
    monkeypatch.setattr("tonypi.voice.talk.models.ask", lambda prompt, *_, **__: looked.append(prompt) or "Somebody waves.")

    async def run():
        async with house() as h:
            sees = asyncio.create_task(camera())

            def told(text, kind="user_message"):
                return [m for m in h.eleven.got if text in m.get("text", "") and m["type"] == kind]

            async def right(e):
                assert (await e.calls("see", eye="right", question="What is there?"))["result"] == {
                    "ok": True, "doing": "looking to your right", "finished": False, "then": ["turn_back"],
                    "now": SEEN_LATER}
                assert not told("to your right")
            await h.somebody_says("What is on your right?", right)
            await soon(lambda: told("You have looked to your right. Somebody waves."), 8)
            assert "You have turned to your right" in looked[-1]
            await soon(lambda: told("You look ahead again.", "contextual_update"), 8)
            assert asked == [-40, 40] and not told("turn")  # the rest he has only been told so that he knows it

            async def left(e):
                assert (await e.calls("see", eye="left", question="And there?"))["result"]["ok"]
                await soon(lambda: asked[2:] == [40, -40], 8)
                startled.append("turn_right was cancelled")
            await h.somebody_says("And on your left?", left)
            await soon(lambda: told("You still look aside: turn_right was cancelled", "contextual_update"), 8)
            await h.somebody_says("And on your right?", lambda e: e.calls("see", eye="right", question="And there?"))
            await soon(lambda: len(told("You have looked to your right.")) == 2, 8)
            await soon(lambda: asked[4:] == [-60, 40])  # from where he was half turned back
            await soon(lambda: len(told("You look ahead again.", "contextual_update")) == 2, 8)

            async def stay(e):  # nobody has asked what is there
                assert (await e.calls("look", to="left"))["result"]["doing"] == "turning left"
                await soon(lambda: not h.hub.live.talk.turning, 8)
                assert (await e.calls("look", to="left"))["result"] == {"ok": True, "looking": "left"}
                assert (await e.calls("look", to="right"))["result"]["doing"] == "turning right"
                await soon(lambda: not h.hub.live.talk.turning, 8)
                assert (await e.calls("look", to="ahead"))["result"]["doing"] == "turning back"
            await h.somebody_says("Look left, look right and look ahead.", stay)
            await soon(lambda: asked[6:] == [40, -80, 40], 8)
            await soon(lambda: not h.hub.live.busy(), 8)

            async def and_then(e):  # what he is to do after it is no reason not to tell what is there
                assert (await e.calls("see", eye="left", question="What is there?"))["result"]["ok"]
                assert (await e.calls("act", move="bow", after=True))["result"]["then"] == ["turn_back", "bow"]
            seen = len(told("to your left"))
            await ask(h, "What is on your left? And then bow.", and_then)
            await soon(lambda: len(told("to your left")) == seen + 1, 8)
            await soon(lambda: h.hub.body_now().move == "bow", 8)
            await soon(lambda: not h.hub.live.busy() and not h.hub.body_now().busy, 8)

            async def overtaken(e):
                assert (await e.calls("see", eye="left", question="What is there?"))["result"]["ok"]
                await e.hears("No, bow.")
                assert (await e.calls("act", move="bow"))["result"]["doing"] == "bow"
            seen = len(told("to your left"))
            await h.somebody_says("What is on your left?", overtaken)
            await soon(lambda: h.hub.body_now().move == "bow", 8)
            await soon(lambda: not h.hub.live.busy(), 8)
            assert len(told("to your left")) == seen  # he did not get there
            sees.cancel()
    asyncio.run(run())


async def ask(h, text, then):
    """Says it, and waits until `then` has got all its answers, or raises what was wrong with them."""
    over = asyncio.get_running_loop().create_future()

    async def answer(e):
        try:
            over.set_result(await then(e))
        except BaseException as why:
            over.set_exception(why)
    await h.somebody_says(text, answer)
    return await asyncio.wait_for(over, 20)


@pytest.fixture
def neck(tony, monkeypatch):
    """His neck turns to the side as well, and gets wherever it is sent. Where it went."""
    head, went = tony.d.head, []

    def aim(pan, tilt, ms=400, cancelled=lambda: False, stays=False):
        head.neck.moving = True
        try:
            for _ in range(10):
                if cancelled():
                    return Look(pan=head.neck.angle["pan"], tilt=head.neck.angle["tilt"], why="stopped")
                time.sleep(0.03)
            pan, tilt = (max(RANGE[k][0], min(RANGE[k][1], v)) for k, v in (("pan", pan), ("tilt", tilt)))
            head.neck.angle, head.neck.command = {"pan": pan, "tilt": tilt}, {"pan": pan, "tilt": tilt}
            time.sleep(0.15)  # it comes to rest
            went.append((round(pan), round(tilt)))
            return Look(ok=True, pan=pan, tilt=tilt, seen=True)
        finally:
            head.neck.moving = False
    head.pan_ok, head.neck.off, head.goal, head.neck.command = True, {}, {"pan": 0.0, "tilt": 0.0}, {"pan": 0.0, "tilt": 0.0}
    monkeypatch.setattr(head.neck, "aim", aim)
    return went


def test_he_knows_how_far_his_head_goes(house, neck, monkeypatch):
    async def run():
        async with house() as h:
            def told(text):
                return [m for m in h.eleven.got if text in m.get("text", "")]

            async def is_over(timeout):  # between two moves of a row there is nothing in it for a moment
                await soon(lambda: not h.hub.live.talk.row[1] and not h.hub.body_now().busy, timeout)

            async def look(e, there=None, **args):
                got = (await e.calls("look", **args))["result"]
                if there:
                    assert got["ok"] and not got["finished"], got
                    await soon(lambda: neck[-1:] == [there] and not h.hub.live.talk.turning)
                return got.get("how_far") or got.get("why") or got["doing"]

            async def left(e):
                assert await look(e, (10, 20), to="left", further=10) == (  # up at whoever talks
                    "10 degrees to the left, and it goes 10 further left")
            await ask(h, "Teddy, look to your left.", left)

            async def a_little_more(e):
                end = "20 degrees to the left, which is as far as your neck goes"
                assert await look(e, (20, 20), further=15) == end  # what goes without saying he may leave out
                went = list(neck)
                for more in ({"further": 5}, {}):
                    assert await look(e, to="left", **more) == f"your head is there already: {end}"
                assert (await e.calls("act", move="look_left"))["result"]["ok"] is False and neck == went
                assert await look(e, (15, 20), to="right", further=5) == (
                    "15 degrees to the left, and it goes 35 further right")
                assert await look(e, (15, 25), to="up") == "25 degrees up, which is as far as your neck goes"
                assert await look(e, (0, 0), to="ahead") == "looking ahead"
            await ask(h, "A little more.", a_little_more)
            assert not told("Your head")  # he knows it by the answers

            async def row(e):  # each one when the one before it is over
                await e.calls("act", then=["look_left", "look_right 10", "nod", "wave"])
            await ask(h, "Look left, a bit to the right, nod and wave.", row)
            await soon(lambda: h.hub.body_now().move == "wave_right", 8)
            assert neck[-2:] == [(20, 0), (10, 0)]

            await is_over(8)

            async def calls(e):  # the same as calls of their own, which some models make of it
                assert (await e.calls("look", to="left"))["result"]["ok"]
                assert (await e.calls("look", to="right"))["result"]["then"] == ["look_right"]
                assert (await e.calls("look", to="left", further=5))["result"]["then"] == ["look_right", "look_left 5"]
                got = (await e.calls("act", move="nod", then=["look up", "turn left by 90", "moonwalk"]))["result"]
                assert got["why"] == "no such move: moonwalk"
                got = (await e.calls("act", move="wave", then=["look up"]))["result"]
                assert got["then"] == ["look_right", "look_left 5", "wave", "look_up"] and got["doing"].endswith("the left")
            await ask(h, "Look left, then right, then a little to the left, and then wave and look up.", calls)
            await soon(lambda: neck[-1] == (-15, 20), 12)
            assert neck[-4:] == [(20, 0), (-20, 0), (-15, 0), (-15, 20)]
            await is_over(5)  # also a look at the end of a row is over at some time

            async def beside(e):
                await e.calls("act", move="bow", then=["salute_left"])
                await soon(lambda: h.hub.body_now().move == "bow")
                assert (await e.calls("look", to="down"))["result"]["how_far"] == "30 degrees down, and it goes 10 further down"
                assert h.hub.live.talk.row[1:] == ("bow", ["salute_left"])
            await ask(h, "Bow, then salute, and look down.", beside)
            await soon(lambda: h.hub.body_now().move == "salute_left", 12)
            assert neck[-1] == (-15, -30)
            await is_over(8)

            async def nods(e):  # its end is told by nobody, and what comes after it waited for ever
                assert (await e.calls("act", move="nod"))["result"]["doing"] == "nodding"
                assert (await e.calls("look", to="ahead"))["result"]["then"] == ["look_ahead"]
                assert (await e.calls("act", move="bow"))["result"]["then"] == ["look_ahead", "bow"]
            await ask(h, "Nod, look straight ahead, and then bow.", nods)
            await soon(lambda: h.hub.body_now().move == "bow", 8)
            assert neck[-1] == (0, 0)
            nodded, body = [], h.hub.live.talk.body
            act = body.act
            monkeypatch.setattr(body, "act", lambda *a, **how: nodded.append(a[0]) or act(*a, **how))
            await ask(h, "And nod three times.", lambda e: e.calls("act", move="nod", count=3))
            assert h.hub.live.talk.row[1:] == ("bow", [])  # beside it
            await soon(lambda: not h.hub.live.busy() and not h.hub.body_now().busy, 12)
            assert nodded == ["nod"] * 3

            h.tony.d.head.neck.aim = lambda *_, **__: Look(why="I can't watch my neck now")
            async def refused(e):
                await e.calls("act", move="bow")
                await soon(lambda: h.hub.body_now().move == "bow")
                assert (await e.calls("look", to="ahead"))["result"] == {
                    "ok": False, "why": "Your head did not get there: I can't watch my neck now"}
                assert h.hub.live.talk.row[1] == "bow"
            await ask(h, "Bow and look ahead.", refused)
    asyncio.run(run())


def test_to_look_aside_he_turns_his_head_alone(house, neck, monkeypatch):
    looked = []

    def look(prompt, images, **_):
        looked.append((prompt, cv2.imdecode(np.frombuffer(images[0], np.uint8), 1).shape[1]))
        return "A lamp."
    monkeypatch.setattr("tonypi.voice.talk.models.ask", look)
    monkeypatch.setattr(BodyClient, "turn", lambda *_: pytest.fail("all of him turned"))

    async def run():
        async with house() as h:
            sees, h.hub.looks_up = asyncio.create_task(camera()), True
            for side, other, wide in (("left", "right", 420), ("right", "left", 455)):
                async def aside(e, side=side):
                    got = (await e.calls("see", eye=side, question="What is there?"))["result"]
                    assert got["doing"] == f"looking to your {side}" and got["then"] == ["turn_back"]
                await ask(h, f"What is on your {side}?", aside)
                await soon(lambda: any(f"You have looked to your {side}. A lamp." in m.get("text", "") for m in h.eleven.got), 8)
                await soon(lambda: neck[-1][0] == 0)
                assert neck[-2][0] == (16 if side == "left" else -16)
                prompt, width = looked[-1]
                assert f"its {other} edge is straight ahead of you" in prompt and abs(width - wide) < 3
            sees.cancel()
    asyncio.run(run())


def test_asked_to_look_at_somebody_his_head_finds_them(house, neck, monkeypatch):
    there = []  # who is in the next pictures

    def look(jpeg):
        return Percept([{"facing": facing, "x": x, "distance_m": 2.0, "gesture": "none"} for x, facing in there.pop(0)], "")
    monkeypatch.setattr("tonypi.voice.talk.sight.look", look)
    monkeypatch.setattr(BodyClient, "turn", lambda *_: pytest.fail("all of him turned"))

    async def run():
        async with house() as h:
            sees, h.hub.looks_up = asyncio.create_task(camera()), True

            async def look_at_me(e):
                assert (await e.calls("look", to="human"))["result"]["doing"] == "looking for your human, not found yet"

            async def at_me(*pictures) -> str:
                """What he notices, asked to look at them."""
                there[:] = pictures
                before = len(h.eleven.got)
                await ask(h, "Teddy, look at me.", look_at_me)
                got = await soon(lambda: [m["text"] for m in h.eleven.got[before:] if "<senses>You" in m.get("text", "")], 8)
                return got[0].removeprefix("<senses>").removesuffix("</senses>")
            now = "You look at your human now."
            assert await at_me([(0.9, False), (0.47, True)]) == now  # the one who looks at him
            assert abs(neck[-1][0]) < 3
            assert await at_me([], [], [(0.35, True)]) == now  # on his right
            assert [round(pan) for pan, _ in neck[-3:-1]] == [16, -16] and -12 < neck[-1][0] < 0
            assert "further than your neck goes" in await at_me([], [(0.02, True)]) and neck[-1][0] == 20
            assert await at_me([], [], []) == ("You have looked ahead, left and right for your human, and nobody is there.")
            assert neck[-1][0] == 0

            async def and_a_joke(e):
                await e.calls("look", to="human")
                await e.speaks("A joke. A robot goes to the doctor. The doctor finds a loose screw. The robot says thank you.")
            there[:] = [[(0.5, True)]]
            await ask(h, "Look at me, and tell me a joke.", and_a_joke)
            await soon(lambda: h.eleven.got[-1].get("text") == f"<senses>{now}</senses>", 8)
            assert h.eleven.got[-1]["type"] == "contextual_update"  # else he tells another one

            async def and_wave(e):
                await e.calls("act", move="look_human", then=["wave"])
            there[:] = [[(0.5, True)]]
            await ask(h, "Look at me and wave.", and_wave)
            await soon(lambda: h.hub.body_now().move == "wave_right", 8)
            sees.cancel()
    asyncio.run(run())


def test_he_knows_what_he_hangs_on(house, monkeypatch):
    up = {"wlan0": "5"}
    monkeypatch.setattr("tonypi.voice.talk.ports", lambda: up)

    async def run():
        async with house() as h:
            async def feel(e):
                assert (await e.calls("feel"))["result"]["internet"].startswith("over Wi-Fi. It works")
                up["eth0"] = "7"
                assert (await e.calls("feel"))["result"]["internet"].startswith("over Wi-Fi and a network cable.")
            await ask(h, "Teddy, are you on the cable?", feel)
    asyncio.run(run())


def test_what_he_is_at_he_does_not_begin_again(house):
    async def run():
        async with house() as h:
            async def twice(e):
                first = (await e.calls("act", move="bow"))["result"]
                assert first["ok"] and not first["finished"]
                assert (await e.calls("act", move="bow"))["result"] == first  # before anybody has said a word
                assert (await e.calls("act", move="bow"))["result"] == first | {"finished": True}  # not a third time
                await soon(lambda: not h.hub.body_now().busy, 8)
                await soon(lambda: not h.hub.live.talk.row[1])
                assert (await e.calls("act", move="bow"))["result"]["job"] != first["job"]
            await h.somebody_says("Teddy, bow.", twice)
            await soon(lambda: h.tony.d.latest and h.tony.d.latest.skill == "bow" and len(h.eleven.got) > 3, 8)
            again = (await h.eleven.calls("act", move="bow"))["result"]
            await h.somebody_says("And again.")
            await soon(lambda: memory().events(("heard",))[-1]["text"] == "And again.")
            assert (await h.eleven.calls("act", move="bow"))["result"]["job"] != again["job"]  # now somebody has asked
    asyncio.run(run())


def test_who_asks_again_and_again_waits_until_it_is_over(house, monkeypatch):
    """A small model asked three times a second, up to 150 times, and said meanwhile that he could not sit down."""
    questions = []
    monkeypatch.setattr("tonypi.voice.talk.models.ask",
                        lambda prompt, *_, **__: questions.append(prompt) or time.sleep(0.5) or "A bookshelf.")

    async def run():
        async with house() as h:
            sees, held = asyncio.create_task(camera()), []

            def told(text):
                return [i for i, m in enumerate(h.eleven.got) if text in m.get("text", "") and m["type"] == "user_message"]

            async def asks_again(e, move, then=()):
                got = (await e.calls("act", move=move, then=list(then)))["result"]
                await e.speaks(f"One {move}.", 0.3)
                held.append(asyncio.create_task(e.calls("act", move=move, then=list(then), timeout=12)))
                await soon(lambda: h.hub.live.talk.owed)
                await asyncio.sleep(0.3)
                assert h.hub.live.talk.row[1] == move and not held[-1].done()
                return got

            async def bows(e):
                got = await asks_again(e, "bow")
                assert got["now"] == IF_SILENT[SAID]  # by then he has said a word
                assert (await held[-1])["result"] == got | {"finished": True, "now": SAID} and not h.hub.live.talk.row[1]
            await ask(h, "Teddy, bow.", bows)

            await ask(h, "Now bow, wave and bow again.", lambda e: asks_again(e, "bow", ["wave_right", "bow"]))
            got = (await ask(h, "How are you?", lambda e: held[-1]))["result"]  # there is something else to answer
            assert not got["finished"] and h.hub.live.talk.row[1]
            await soon(lambda: not h.hub.live.talk.row[1], 12)

            async def looks(e):
                await e.calls("see", question="Who is there?")
                await e.speaks("Let me look.", 0.2)
                await e.calls("see", question="And what do they hold?")
                at, = await soon(lambda: told("You have looked. A bookshelf."))
                assert e.got[at - 1]["type"] == "client_tool_result"  # first the answer, and then what he sees
            await ask(h, "Who is there, and what do they hold?", looks)
            assert len(questions) == 1  # one look

            async def fails(e):
                await asks_again(e, "wave_right")
                job = h.hub.live.talk.row[0]
                bus.publish("moved", {"job": job, "move": "wave_right", "result": "failed", "error": "too hot"})
                assert not (await held[-1])["result"]["finished"]  # nobody tells him that it is done
                await soon(lambda: told("too hot"))
            await ask(h, "And wave.", fails)
            sees.cancel()
    asyncio.run(run())


def test_he_finds_out_how_far_his_head_goes(house, monkeypatch):
    monkeypatch.setattr("tonypi.voice.talk.NECK_REST_S", 0.3)

    async def run():
        async with house() as h:
            async def tries(e, why=""):
                def explore(side):
                    sides.append(side)
                    time.sleep(0.2)
                    bus.publish("looked", {"ok": True, "why": "", "pan": 1.0})  # the look before it
                    bus.publish("looked", {"explored": side, "ok": not why, "why": why, "pan": 27.4 if side == "left" else -24.0})
                sides.clear()
                h.hub.live.talk.body.explore_neck = explore
                got = (await e.calls("act", move="test_neck", then=["wave"]))["result"]
                assert not got["finished"] and got["then"] == ["wave"]

            async def told(text):
                await soon(lambda: any(text in m.get("text", "") for m in h.eleven.got))
            sides = []
            await h.somebody_says("Test how far your head goes, and wave.", tries)
            await told("how far your head goes: 27 degrees to the left and 24 degrees to the right.")
            assert sides == ["left", "right"]
            await soon(lambda: h.hub.body_now().move == "wave_right" and h.hub.body_now().busy)
            await ask(h, "Once more.", lambda e: tries(e, "I see too little to try how far my neck goes"))
            await told("You could not find out how far your head goes to the left: I see too little")
            assert sides == ["left"]
            monkeypatch.setattr("tonypi.voice.talk.NECK_REST_S", 2)
            h.eleven.got.clear()
            await ask(h, "Again.", tries)
            await ask(h, "Stop.", lambda e: e.calls("stop"))
            await asyncio.sleep(2)
            assert sides == ["left"] and not any("how far your head goes" in m.get("text", "") for m in h.eleven.got)
    asyncio.run(run())


def test_his_neck_is_free_when_his_human_says_so(house):
    """Never by his own idea, and "look up" alone is no such word."""
    async def run():
        async with house() as h:
            def tried():
                asked.append(1)
                bus.publish("looked", {"ok": True, "why": "", "pan": 0.0})  # the look before it
                bus.publish("looked", {"ok": not still, "why": still, "freed": [] if still else ["tilt"]})
                if not still:
                    locked.clear()
                return ["tilt"]
            asked, still, locked = [], "tilt is locked: it did not follow", h.tony.d.head.neck.locked
            h.tony.d.head.neck.lock("tilt", "it did not follow")

            async def up(e):
                h.hub.live.talk.body.free_neck = tried
                got = (await e.calls("look", to="up"))["result"]
                assert not got["ok"] and "tell you that it is free" in got["why"] and "it did not follow" in got["why"]
                got = (await e.calls("act", move="free_neck"))["result"]
                assert not got["ok"] and "nobody has told you" in got["why"] and not asked

            async def free(e):
                return (await e.calls("act", move="free_neck", then=["look_up"]))["result"]
            await h.somebody_says("Hello, Teddy.")
            await soon(lambda: memory().events(("heard",)))
            await ask(h, "Look up.", up)
            got = await ask(h, "I have looked at your neck, and it is free.", free)
            assert asked == [1] and not got["ok"] and "still locked: tilt is locked" in got["why"]
            still = ""
            assert (await ask(h, "Now it is free.", free))["then"] == ["look_up"]
            await soon(lambda: h.tony.d.head.goal["tilt"] > 0)
            assert asked == [1, 1] and "tilt" not in h.tony.d.head.state()["locked"]
    asyncio.run(run())


def test_a_fall_that_he_made_up_does_not_break_off_his_walk(house):
    async def run():
        async with house() as h:
            async def ups(e):
                return (await e.calls("act", move="get_up"))["result"]

            async def does(move, *then):
                got = await ask(h, "Do it.", lambda e: e.calls("act", move=move, then=list(then)))
                assert got["result"]["ok"]
                await soon(lambda: h.hub.body_now().move == move.split()[0])
            await does("walk_forward 5")
            got = await ask(h, "How are you?", ups)
            assert not got["ok"] and got["why"].endswith("nothing to get up from. What you are doing goes on")
            assert h.hub.body_now().move == "walk_forward"
            await soon(lambda: not h.hub.body_now().busy, 10)
            got = await ask(h, "Get up, and wave.", lambda e: e.calls("act", move="get_up", then=["wave"]))
            assert got["result"]["why"].endswith("nothing to get up from") and "gone on with: wave" in got["result"]["and_then"]
            await soon(lambda: h.hub.body_now().move.startswith("wave"))
            await does("bow", "get_up", "shrug")
            await soon(lambda: h.hub.body_now().move == "shrug", 8)
            await does("lie_down")
            assert (await ask(h, "No, get up again.", ups))["ok"]  # they have changed their mind
    asyncio.run(run())


def test_in_the_middle_of_a_move_he_is_reminded_of_it(house):
    async def run():
        async with house() as h:
            def told():
                return [m["text"] for m in h.eleven.got if "in the middle of a move" in m.get("text", "")]
            assert (await ask(h, "Do some kung fu.", lambda e: e.calls("act", move="kung_fu")))["result"]["ok"]
            def quiet():
                return time.monotonic() - h.hub.live.talk.mid_t > SENTENCE_S
            await soon(lambda: h.hub.body_now().move == "kung_fu" and h.hub.reading and quiet())
            await asyncio.sleep(0.2)
            assert not told()
            fights = AT_IT.format(", on your feet", "kung fu")
            assert (await ask(h, "And then bow.", lambda e: e.calls("act", move="bow", after=True)))["result"]["ok"]
            assert told() == [fights]  # before he answered
            await ask(h, "How are you?", lambda e: e.speaks("Fighting."))
            assert told() == [fights]  # once is enough
            await soon(lambda: h.hub.body_now().move == "bow", 10)
            await h.somebody_says("Stop.")
            await soon(lambda: not h.hub.body_now().busy)
            await asyncio.sleep(0.5)
            assert told() == [fights]  # that goes on no longer
            assert [m["context_id"] for m in h.eleven.got if m.get("text") == fights] == ["move"]  # the next one replaces it

            async def counts(e):
                e.words_first = True
                await e.speaks("Five. Four. Three. Two. One.", 4.0)
                return (await e.calls("act", move="bow"))["result"]
            assert (await ask(h, "Count down, and then bow.", counts))["doing"] == SAYING
            await soon(quiet)
            assert h.hub.audio.talking
            await ask(h, "How are you?", lambda e: e.speaks("Fine."))
            assert ABOUT_TO.format("bow") in [m.get("text") for m in h.eleven.got]
    asyncio.run(run())


def test_he_answers_a_call_before_he_is_told_what_came_of_it(house, monkeypatch):
    """Else ElevenLabs puts what they have asked in front of their next words once more."""
    monkeypatch.setattr(BodyClient, "go_back", lambda body: {"there": True, "walked_cm": 0.0, "person": None, "why": None})

    async def run():
        async with house() as h:
            def told():
                return any("the rest of what they asked" in m.get("text", "") for m in h.eleven.got)

            async def is_there(e):
                await e.calls("act", move="go_back", then=["tell them a joke"])
                await asyncio.sleep(0.3)
                assert not told()
                await e.speaks("I am there already.", 1.0)
                await asyncio.sleep(0.6)
                assert not told()  # he has not finished
                await soon(told, 2)
            await ask(h, "Teddy, go back to your place, and then tell me a joke.", is_there)

            async def says_nothing(e):
                h.eleven.got.clear()
                await e.calls("act", move="go_back", then=["tell them a joke"])
                await soon(told, 1.5)
            await ask(h, "Go home, and then tell me a joke.", says_nothing)
    asyncio.run(run())


def test_asked_to_go_on_his_body_goes_on_as_well(house):
    async def run():
        async with house() as h:
            async def both(e):
                await e.calls("act", move="squat", count=3)
                await e.speaks("The old lighthouse stood on a rock, far out in the grey sea, and nobody came. " * 3, 9.0)
            await ask(h, "Teddy, do three squats and tell me a story meanwhile.", both)
            await soon(lambda: h.hub.live.talk.repeats and h.hub.live.talk.repeats.done == 1, 8)
            await h.somebody_says("Wait.", lambda e: e.speaks("Waiting."))
            text = (await soon(lambda: [m["text"] for m in h.eleven.got if "nobody has heard it" in m.get("text", "")], 8))[0]
            assert UNDONE[0].format("squat 2") in text and UNDONE[1] in text and not h.hub.body_now().busy
    asyncio.run(run())


def test_he_knows_what_time_it_is_an_hour_later(house, monkeypatch):
    async def run():
        async with house() as h:
            def told():
                return [m["text"] for m in h.eleven.got if m.get("context_id") == "clock"]  # he sees only the last one
            await ask(h, "How are you?", lambda e: e.speaks("Fine."))
            assert not told()  # his instructions have just said it
            h.hub.live.talk.clock_t -= 3600
            await ask(h, "What time is it?", lambda e: e.speaks("Late."))
            # before he answered, once
            assert re.fullmatch(r"<clock>It is \w+ \d+ \w+ \d{4}, \d\d:\d\d: [a-z -]+\.</clock>", *told())
            memory().note("The eggs.", "promise", due=time.time() + 130, say="Your eggs are done.")
            memory().note("The bins.", "promise", due=time.time() + 7200)
            await ask(h, "How long do my eggs need?", lambda e: e.speaks("Not long."))
            assert len(told()) == 1
            h.hub.live.talk.clock_t -= 10
            await ask(h, "How long is left?", lambda e: e.speaks("Two minutes."))
            assert len(told()) == 2
            assert re.search(r' Left until you say "Your eggs are done\." \[n1\] at [a-z -]+: 2 minutes( and 10 seconds)?\.<',
                             told()[1])
            changed = await ask(h, "Make it four.", lambda e: e.calls("remember", remind_at="4 minutes", changes="n1"))
            assert "in 4 minutes, once" in changed["result"]["result"] and len(told()) == 2
            await ask(h, "When is that?", lambda e: e.speaks("Soon."))  # at once
            assert len(told()) == 3 and re.search(r"\[n3\] at .*: (4 minutes|3 minutes and 50 seconds)\.<", told()[2])
            monkeypatch.setattr("tonypi.voice.talk.minute_s", lambda: 0)  # another minute has just begun
            await ask(h, "And now?", lambda e: e.speaks("Soon."))
            assert len(told()) == 4
    asyncio.run(run())


def test_what_goes_wrong_later_does_not_end_the_conversation(house):
    async def run():
        async with house() as h:
            async def two(e):
                body, act = h.hub.live.talk.body, h.hub.live.talk.body.call_tool
                body.call_tool = lambda name, args: act(name, args) if args.get("move") != "bow" else {}["bow"]
                await e.calls("act", move="nod", then=["bow"])
            await h.somebody_says("Teddy, nod and bow.", two)
            await soon(lambda: any("What you were at went wrong: KeyError: 'bow'" in m.get("text", "") for m in h.eleven.got), 8)
            assert not h.hub.live.talk.over.is_set()
    asyncio.run(run())


def test_he_turns_around_to_the_side_where_his_cable_is_longer():
    did, cable = [], {}
    talk = ElevenTalk(Brain(), ROUTE, Account(ROUTE))
    talk.body = SimpleNamespace(tonyd=SimpleNamespace(state=lambda: {"tether": cable}))
    talk._turns = lambda doing, then, turn: did.append((doing, turn.args[0]))
    for on, turned, count in ((True, 40, 180), (True, -40, 180), (False, 40, 180), (True, 40, 90)):
        cable |= {"on": on, "turned_deg": turned}
        talk._turn("turn_left", count, [])
    assert did == [("turning right", -180), ("turning left", 180), ("turning left", 180), ("turning left", 90)]
    talk.body.turn = lambda deg: {"turned_deg": deg * got, "why": "my cables would wind around me. I can turn the other way"}
    got = 0.9  # told why it was not all of it, he turned back
    assert talk._by_degrees(180) == (True, "You have turned 162 degrees to the left.")
    got = 0.5
    assert talk._by_degrees(-180) == (False, "You have turned 90 degrees to the right: my cables would wind around me")
    got = 0  # "turn back": the other way leads there
    assert talk._by_degrees(-60) == (False, "You have not turned: my cables would wind around me. I can turn the other way")


def test_on_his_knees_his_arms_come_down_and_he_stays_there():
    did, state = [], SimpleNamespace(kneeling=True, sitting=False, lying=False, goals=())
    talk = ElevenTalk(Brain(), ROUTE, Account(ROUTE))
    done = SimpleNamespace(job=lambda job: {"state": "done"})
    talk.body = SimpleNamespace(tonyd=done, now=lambda: state, moves=lambda: [{"name": "bow"}], call_tool=lambda tool, args: (
        did.append(args["move"]), {"ok": True, "job": len(did), "doing": args["move"], "takes_about_s": 1.3})[1])
    assert talk._act("arms_down", 0, ["bow", "arms_down"]) == {
        "ok": True, "job": 1, "doing": "letting both arms hang", "takes_about_s": 1.3, "finished": False,
        "then": ["bow", "arms_down"], "now": SAID}
    state.kneeling = False
    talk._act("arms_down", 0, [])
    state.sitting = True
    talk._act("arms_down", 0, [])
    assert did == ["kneel", "stand", "sit_down"]


def test_he_counts_what_his_body_has_done(monkeypatch):
    """Twelve squats are three goes for his body. Each number comes when one more is done, and not while anybody talks."""
    monkeypatch.setattr("tonypi.voice.talk.WALK", SimpleNamespace(rock=1.0, period=0.1))
    monkeypatch.setattr("tonypi.voice.talk.FEELS_S", 0.0)

    async def run():
        b, asked, words, talks = Brain(), [], [], [False]
        b.last_lines, b.hub.talks = [], lambda: talks[0]
        talk, state = ElevenTalk(b, ROUTE, Account(ROUTE)), SimpleNamespace(
            kneeling=False, sitting=False, lying=False, goals=())
        talk.loop = asyncio.get_running_loop()
        talk.body = SimpleNamespace(
            tonyd=SimpleNamespace(job=lambda job: {"state": "done"}), now=lambda: state,
            moves=lambda: [{"name": n} for n in ("squat", "bow", "push_ups", "walk_forward")] + [
                {"name": "crouch_3cm", "source": "self-made"}],
            call_tool=lambda tool, args: (asked.append((args["move"], args.get("count", 1))), {
                "ok": True, "job": len(asked), "doing": args["move"], "takes_about_s": 3.0 * args.get("count", 1)})[1])

        async def word(text):
            words.append(text)
        talk.word = word

        async def body(topic, move="squat", **data):
            ev = bus.Event(topic=topic, src="tonyd", t=0.0, mono=0.0, data={"job": len(asked), "move": move, **data})
            talk.body_says(ev)
            often = ""
            if topic == "moved":
                often = talk.how_often(ev)
                talk.moved(ev.data["job"], move, data["result"])
            await asyncio.sleep(0.01)
            return often

        assert not talk._act("squat", 21, [])["ok"] and not asked
        got = talk._act("squat", 12, ["bow"], aloud=True)
        assert got["times"] == 12 and got["then"] == ["bow"] and got["takes_about_s"] == 36 and got["you_count"] == COUNTS
        for _ in range(5):
            await body("moving", "stand")  # some moves begin with it each time
            await body("moving")
        assert words == NUMBERS[:4] and await body("moved", result="done") == " (5 of 12 done)"
        await soon(lambda: len(asked) == 2)
        await body("moving")
        assert words == NUMBERS[:5]  # the sixth has only begun
        talks[0] = True
        await body("moving")
        talks[0] = False
        await body("fell")
        for part in ("get_up_front", "squat", "squat"):  # he does the seventh once more
            await body("moving", part)
        assert words == [*NUMBERS[:5], "Seven."]
        await body("moving")
        await body("moving")
        await body("moved", result="done")
        await soon(lambda: len(asked) == 3)
        await body("moving")
        await body("moving")
        assert await body("moved", result="done") == ", 12 times, and you have counted them aloud"
        assert ("said", " ".join(words)) in b.log and words[-2:] == ["Eleven.", "Twelve."] and talk.repeats is None
        await soon(lambda: asked[3:] == [("bow", 1)])
        assert asked[:3] == [("squat", 5), ("squat", 5), ("squat", 2)]

        words.clear()
        assert "you_count" not in talk._act("squat", 4, [])  # nobody has asked him to count
        await body("moving")
        await body("moving")
        assert await body("moved", result="cancelled") == " (1 of 4 done)" and not words
        assert talk._act("push_ups", 10, [], aloud=True)["you_count"] == COUNTS_NOT and asked[-1] == ("push_ups", 1)
        asked.clear()
        talk._act("crouch_3cm", 3, [], aloud=True)  # one at a time is all his body does of what he has made up
        for n in range(1, 4):
            await body("moving", "crouch_3cm")
            await body("moved", "crouch_3cm", result="done")
            await soon(lambda: len(asked) == min(3, n + 1))
        assert words == NUMBERS[:3]

        words.clear()
        asked.clear()
        talk._act("walk_forward", 4, [], aloud=True)
        step = partial(body, "moving", "walk_forward", gait="walk_forward")
        await step()  # all of it is one part
        await soon(lambda: words == NUMBERS[:2])
        await body("fell")
        await asyncio.sleep(0.3)
        assert words == NUMBERS[:2]
        await body("moving", "get_up_back")
        await step()
        await soon(lambda: words[2:] == NUMBERS[:4])  # the last one, too, before he has come to rest
        assert await body("moved", "walk_forward", result="done", recoveries=1) == ", 4 steps, and you have counted them aloud"
        talk._act("walk_forward", 4, [], aloud=True)
        await step()
        await soon(lambda: len(words) == 7)
        assert await body("moved", "walk_forward", result="failed") == " (1 of 4 done)" and len(words) == 7
    asyncio.run(run())


def test_he_counts_aloud_as_his_body_goes(house):
    async def run():
        async with house() as h:
            got = (await ask(h, "Teddy, shrug three times and count them.", lambda e: e.calls(
                "act", move="shrug", count=3, aloud=True)))["result"]
            assert got["times"] == 3 and got["you_count"] == COUNTS and not h.played
            await soon(lambda: h.played, 5)
            assert h.hub.live.talk.repeats.done == 1 and h.hub.body_now().busy
            await h.somebody_says("How many are left?", lambda e: e.speaks("One after this one."))
            await soon(lambda: "One after this one." in said())
            assert any("shrug, number 2 of 3, and 1 more after it. It goes on" in m.get("text", "") for m in h.eleven.got)
            await soon(lambda: re.fullmatch(r"One\. (Two\. )?Three\.", said()[-1]), 8)
            await soon(lambda: any("3 times, and you have counted them aloud" in m.get("text", "") for m in h.eleven.got))
            assert not h.eleven.read_out  # he has them recorded
            h.hub.live.talk.they_said.clear()
            got = await ask(h, "Shrug twice and tell me a story.", lambda e: e.calls("act", move="shrug", count=2, aloud=True))
            assert got["result"]["times"] == 2 and "you_count" not in got["result"]
    asyncio.run(run())


def test_he_owns_up_before_he_counts_his_steps(house):
    async def run():
        async with house() as h:
            async def walks(e):
                got = (await e.calls("act", move="walk_forward", count=2, aloud=True))["result"]
                await e.speaks("I am still learning to walk.", 1.5)
                return got
            got = await ask(h, "Teddy, walk two steps and count them.", walks)
            assert got["doing"] == SAYING and got["you_count"] == COUNTS and YOU_COUNT in got["now"]
            assert "You are still learning walk forward: say so" in got["now"] and not h.hub.body_now().busy
            await soon(lambda: h.hub.body_now().move == "walk_forward", 5)
            assert 0 < time.monotonic() - h.hub.audio.voice_until + 0.3 < 1
            await soon(lambda: any("2 steps, without a fall, and you" in m.get("text", "") for m in h.eleven.got), 9)
            assert "One. Two." in said()
            got = await ask(h, "Two more, and count them.", walks)
            assert got["doing"] == SAYING and got["you_count"] == COUNTS and got["now"] == JUST_COUNT  # they know the rest
    asyncio.run(run())


def test_what_they_want_to_hear_after_a_move_he_says_then(house):
    async def run():
        async with house() as h:
            def told(what):
                return [m for m in h.eleven.got if what in (text := m.get("text", ""))
                        and "the rest of what they asked you for: say something nice." in text]

            async def does(e, *then):
                return (await e.calls("act", move="shrug", then=[*then]))["result"]
            row = "say something nice", "point_left"
            got = await ask(h, "Teddy, shrug, then say something nice, and then point left.", lambda e: does(e, *row))
            assert got["doing"] == "shrug" and got["then"] == [*row]
            await soon(lambda: h.hub.body_now().busy)
            assert not told("") and (await soon(partial(told, "You have done that."), 8))[0]["type"] == "user_message"
            await soon(lambda: not h.hub.body_now().busy, 1)
            before = [m for m in h.eleven.got if m.get("type") in ("user_message", "contextual_update")][-2]["text"]
            assert before.startswith("<senses>shrug: done")
            await h.eleven.speaks("You are good company.", 1.0)
            await soon(lambda: h.hub.body_now().move == "point_left", 4)
            assert 0 < time.monotonic() - h.hub.audio.voice_until + 0.3 < 1
            await soon(lambda: not h.hub.body_now().busy and not h.hub.live.talk.row[1], 8)
            assert len(told("")) == 1

            assert "no such move: moonwalk" in (await ask(h, "Shrug, then moonwalk.", lambda e: does(e, "moonwalk")))["why"]
            got = await ask(h, "Shrug, take two steps, and tell me when you are there.",
                            lambda e: does(e, "walk_forward 2", "tell them that you are there"))
            assert "still learning walk forward" in got["now"] and AND_THEN not in got["now"]
            await soon(lambda: not h.hub.body_now().busy and not h.hub.live.talk.row[1], 12)

            async def beside(e):  # while his body does it, although he has put it behind that
                got = await does(e, "tell the story")
                await e.speaks("Shrugging.\n\nThere once was a robot with a hat.", 1.0)
                return got
            h.eleven.got.clear()
            got = await ask(h, "Teddy, shrug, and tell me a story meanwhile.", beside)
            assert "then" not in got and got["now"] == SAY_NOW.format("tell the story")
            await soon(lambda: said()[-1].endswith("There once was a robot with a hat."))
            await soon(lambda: not h.hub.body_now().busy and not h.hub.live.talk.row[1], 8)
            assert not any("the rest of what they asked" in m.get("text", "") for m in h.eleven.got)

            # he does not say it yet, whether his voice comes first or his words
            for words_first, now, later in (False, "Shrugging.", "It is warm here."), (True, "Up they go.", "I like that hat."):
                async def too_soon(e):
                    await does(e, "say something nice")
                    e.words_first = words_first
                    await e.speaks(f"{now}\n\n{later}", 2.0)
                await h.somebody_says("Teddy, shrug, and then say something nice.", too_soon)
                await soon(lambda: said()[-1] == now)
                assert h.hub.audio.voice_until < time.monotonic()
                h.eleven.got.clear()
                assert (await soon(partial(told, ""), 8))[0]["text"].endswith(f"{ANEW}</senses>")
                await h.eleven.speaks(later, 0.5)
                await soon(lambda: said()[-1] == later)
    asyncio.run(run())


def test_what_he_says_first_comes_before_the_move(house):
    async def run():
        async with house() as h:
            async def does(e, text, seconds, **more):
                e.words_first = True
                await e.speaks(text, seconds)
                return (await e.calls("act", move="shrug", then=["point_left"], **more))["result"]
            three = partial(does, text="Three. Two. One.", seconds=1.5)
            got = await ask(h, "Teddy, count down from three, and then shrug.", three)
            assert got["doing"] == SAYING and got["then"] == ["shrug", "point_left"] and not h.hub.body_now().busy
            await soon(lambda: h.hub.body_now().move == "shrug", 4)
            assert 0 < time.monotonic() - h.hub.audio.voice_until + 0.3 < 1
            await soon(lambda: not h.hub.body_now().busy and not h.hub.live.talk.row[1], 8)
            async def both_are_done():
                await soon(lambda: h.hub.body_now().move == "point_left", 8)
                await soon(lambda: not h.hub.body_now().busy and not h.hub.live.talk.row[1], 8)
            line = "Up with my shoulders, then. I have seen people do it."
            assert (await ask(h, "Teddy, shrug.", partial(does, text=line, seconds=2.0)))["doing"] == "shrug"  # meanwhile
            await both_are_done()
            got = await ask(h, "Say something, and then shrug.", partial(does, text=line, seconds=2.0, after=True))
            assert got["doing"] == SAYING and got["now"] == SAID_IT
            await soon(lambda: h.hub.body_now().move == "shrug", 4)
            assert 0 < time.monotonic() - h.hub.audio.voice_until + 0.3 < 1
            await both_are_done()

            # he asks for the move before he says it
            async def before(e, text, seconds, **more):
                got = (await e.calls("act", move="shrug", after=True))["result"]
                e.words_first = not more  # all of a long story is written only when its beginning is to be heard already
                await e.speaks(text, seconds, **more)
                return got
            for what, how in (("Ready, steady, go.", {"seconds": 1.5}),
                              ("He waited all day, and nobody came. " * 3, {"seconds": 1.0, "rest_s": 1.5, "written_s": 1.6})):
                got = await ask(h, "Teddy, say something first, and then shrug.", partial(before, text=what, **how))
                assert got["now"] == SAY_IT and got["doing"] == SAYING and not h.hub.body_now().busy
                await soon(lambda: h.hub.body_now().move == "shrug", 5)
                assert 0 < time.monotonic() - h.hub.audio.voice_until + 0.3 < 1
                await soon(lambda: not h.hub.body_now().busy and not h.hub.live.talk.row[1], 8)

            # stopped before it has begun
            await ask(h, "Teddy, count down, and then shrug.", partial(does, text="Five. Four. Three. Two. One.", seconds=5.0))
            await h.somebody_says("Stop.", seconds=0.8)
            await soon(lambda: h.hub.body_now().latched)
            await soon(lambda: not h.hub.live.talk.row[1])
            await asyncio.sleep(0.5)
            assert not h.hub.body_now().busy and h.hub.live.talk.undone[1] == ["shrug", "point_left"]
    asyncio.run(run())


def test_he_does_not_only_say_that_he_looks(house):
    for text in ("Let me look", "I am looking at tomorrow", "I'll check the news", "One moment", "I will find out"):
        assert PROMISE.search(text), text
    for text in ("I will look after you", "I am looking forward to it", "I'll see you in the morning", "Let me be",
                 "I am looking at you", "You are looking good", "I will try"):
        assert not PROMISE.search(text), text

    async def run():
        async with house() as h:
            def told():
                return [m for m in h.eleven.got if "you have used no tool" in m.get("text", "")]
            await h.somebody_says("Teddy, will it rain?", lambda e: e.speaks("A moment. I am looking at tomorrow.", 0.4))
            assert (await soon(told))[0]["type"] == "user_message"
            await h.eleven.speaks("I am still looking.", 0.4)
            await soon(lambda: "I am still looking." in said())

            async def feels(e):
                await e.calls("feel")
                await e.speaks("Let me look.", 0.4)
            await ask(h, "And your battery?", feels)
            await soon(lambda: "Let me look." in said())
            await asyncio.sleep(1)
            assert len(told()) == 1
    asyncio.run(run())


def test_he_plays_a_tune_without_the_dance(house):
    async def run():
        async with house() as h:
            speaker, tunes = h.hub.audio.speaker, h.hub.tunes
            await soon(lambda: tunes.get("dance_disco") is not None)
            assert not h.hub.play_music()[0]  # nobody would hear a "stop"
            await ask(h, "Teddy, hello.", lambda e: e.speaks("Good morning."))
            await soon(lambda: h.hub.reading)
            got = [(await asyncio.to_thread(h.hub.play_music, name))[1] for name in ("", "", "lullaby")]
            assert got[0] in {f'"{s.says}"' for s in songs.SONGS.values()} and got[1:] == [
                "the tune of a dance of yours", '"Brahms\' lullaby"']  # in turns, or what he is asked for
            got = (await ask(h, "Teddy, play some music and shrug.", lambda e: e.calls(
                "act", move="play_tune", then=["shrug"])))["result"]
            assert got["doing"].startswith('playing "') and got["takes_about_s"] > 10 and got["then"] == ["shrug"]
            assert len(speaker.tune)
            await soon(lambda: h.hub.body_now().busy)
            await soon(lambda: not h.hub.body_now().busy, 8)
            assert len(speaker.tune)  # the music goes on
            await h.somebody_says("Stop.", seconds=0.8)
            await soon(lambda: not len(speaker.tune))
    asyncio.run(run())


def test_the_songs_of_his_music_box(monkeypatch):
    for name, s in songs.SONGS.items():
        beats, bars = [b for _, b in songs.notes(s.melody)], s.chords.split()
        assert sum(beats) == s.bar * len(bars), name  # no note is missing
        sound = songs.song(name)
        assert sound.dtype == np.int16 and 10 < len(sound) / 48000 < 60 and np.abs(sound).max() < 20000
    for month, first in ((12, "jingle_bells"), (7, "ode_to_joy")):
        monkeypatch.setattr(songs.time, "localtime", lambda: SimpleNamespace(tm_mon=month))
        assert songs.lately()[0] == first and "birthday" not in songs.lately()


def test_a_move_that_goes_wrong_leaves_his_story_alone():
    """Both had one name: he was told that he had gone on with t, h, e ..."""
    async def run():
        talk = ElevenTalk(Brain(), ROUTE, Account(ROUTE))
        told, talk.loop, talk.rest = [], asyncio.get_running_loop(), "the kettle sang all night"
        talk.body = SimpleNamespace(now=lambda: None)
        talk.hub.last_stop_t = NEVER
        talk._tell = lambda text, answer, about="": asyncio.sleep(0, told.append(text))
        talk._begin = lambda move, count, then: {"ok": True}
        talk.went_wrong("bow: did not begin. my left knee is too hot", "bow", ["bow", "wave"])
        await soon(lambda: told)
        assert told[-1].endswith("too hot. You have gone on with: wave.</senses>") and talk.rest == "the kettle sang all night"
    asyncio.run(run())


def test_from_the_floor_he_gets_up_first_and_knows_it():
    """He said "Up." after two seconds and stood after fifteen (2026-12-23)."""
    state = SimpleNamespace(kneeling=False, sitting=True, lying=False, goals=())
    talk = ElevenTalk(Brain(), ROUTE, Account(ROUTE))
    talk.body = SimpleNamespace(tonyd=SimpleNamespace(job=lambda job: {"state": "done"}), now=lambda: state,
                                call_tool=lambda tool, args: {
        "ok": True, "job": 7, "doing": args["move"], "takes_about_s": 1.3})
    for state.lying in (False, True):
        state.sitting = not state.lying
        got = talk._act("stand", 0, [])
        assert got["doing"] == "getting up from the floor" and "takes_about_s" not in got
        assert talk._act("bow", 0, [])["doing"] == "getting up from the floor, and then bow"
    assert talk._act("lie_down", 0, [])["takes_about_s"] == 1.3  # he lies already
    state.lying = False
    assert talk._act("bow", 0, [])["doing"] == "bow"


def test_he_says_what_came_of_a_daydream(house, monkeypatch):
    """The first move that came of it, or that none did. He used to keep quiet then, and his human waited."""
    kinds = {"crouch": "crouch N cm down", "sway": "sway N cm to both sides"}

    def lab(self, op, about=None, **_):
        if op == "dream" and about not in kinds:
            raise BodyError(f"he can dream about: {', '.join(kinds)}")
        return {"moves": {"moves": []}, "dreams": {"about": kinds}, "dream": {"asked": True}}[op]
    monkeypatch.setattr("tonypi.core.client.LabClient.call", lab)

    async def run():
        async with house() as h:
            async def dream(e, meanwhile="Very well.", about="crouch"):
                h.eleven.got.clear()
                assert (await e.calls("daydream", about=about))["result"]["thinking_about"] == "crouch"
                await e.speaks(meanwhile)

            async def news(*came: str, over: list[str] | None) -> list[tuple[str, str]]:
                for name in came:
                    effect, _, far = name.rpartition("_")
                    bus.publish("dreamed", {"name": name, "effect": effect, "value": float(far[0]), "says": ""}, src="lab")
                bus.publish("dreaming", {"state": "thinking", "about": "crouch"}, src="lab")
                if over is not None:
                    for about in ("left_foot_up", "crouch"):  # somebody else has asked for the one
                        bus.publish("dreaming", {"state": "over", "about": about, "found": over}, src="lab")
                bus.publish("home", {"text": "The door opened."})
                await soon(lambda: any("door" in m.get("text", "") for m in h.eleven.got))
                await h.hub.pause()  # he does not speak up in the middle of a sentence
                await asyncio.sleep(0.1)
                return [(m["type"], m["text"]) for m in h.eleven.got if "daydream" in m.get("text", "")]

            async def had(e):
                assert "`act`" in (await e.calls("daydream", about="wave_left"))["result"]["why"]
                assert "crouch, sway" in (await e.calls("daydream", about="crouch, then sway"))["result"]["why"]  # which one?
            await ask(h, "Teddy, dream up a wave.", had)
            assert "For `daydream`: crouch, sway." in h.eleven.prompt and not h.hub.live.busy()

            await ask(h, "Then a new way to crouch.", partial(dream, about="a new crouch"))
            told = await news("left_foot_up_7cm", "crouch_4cm", "crouch_3cm", over=None)
            assert sorted(kind for kind, _ in told) == ["contextual_update", "user_message"]  # he speaks up once ...
            assert all(("crouch_4cm" in text) == ("offer" in text) == (kind == "user_message") for kind, text in told)
            assert h.hub.live.busy()  # ... and the conversation stays open until he is through with it
            assert {"left_foot_up_7cm", "crouch_4cm"} <= h.hub.live.talk.learns  # his body has never done them
            h.eleven.got.clear()
            (kind, text), = await news("crouch_5cm", over=["crouch_4cm", "crouch_3cm", "crouch_5cm"])
            assert kind == "user_message" and "crouch_5cm" in text and not h.hub.live.busy()  # and once more for a better one

            await ask(h, "Try again.", dream)
            (kind, text), = await news(over=[])
            assert kind == "user_message" and "Nothing came of it" in text and NOT_TWICE not in text
            await ask(h, "Again, and a joke.", partial(dream, meanwhile="A robot goes to the doctor. " * 3))
            (kind, text), = await news(over=[])
            assert text.endswith(f"what I can do already.{NOT_TWICE}</senses>")  # else he tells the joke once more
            await ask(h, "Again, and a story.", partial(dream, meanwhile="On a rock in the sea there was a light, and..."))
            (kind, text), = await news(over=[])
            assert text.endswith(f"what I can do already.{FINISH}</senses>")
            await ask(h, "And again.", dream)
            (kind, text), = await news(over=["crouch_4cm"])  # not new, but better
            assert kind == "user_message" and "better than before: crouch_4cm" in text
            h.eleven.got.clear()
            assert not await news("crouch_6cm", over=["crouch_6cm"])  # nobody has asked

            async def two(e):
                h.eleven.got.clear()
                assert "instead_of" not in (await e.calls("daydream", about="crouch"))["result"]
                assert (await e.calls("daydream", about="sway"))["result"]["instead_of"] == "crouch"
            await ask(h, "Think about crouching and about swaying.", two)
            assert not await news(over=[])  # the one he has dropped
    asyncio.run(run())


def test_a_pose_set_by_hand_is_kept_at_once_and_nothing_moves(house, monkeypatch):
    def keep(self):
        if self.now().tilt > 90:
            raise BodyError("I am not on my feet")
        return {"tilt_deg": 2.7, "changed": {"joint": "left_knee", "deg": 38}}
    monkeypatch.setattr(BodyClient, "keep_stance", keep, raising=False)
    monkeypatch.setattr(BodyClient, "forget_stance", lambda self: {}, raising=False)

    async def run():
        async with house() as h:
            bus.publish("felt.limb_moved", {"text": "Someone is moving my left leg."}, src="tonyd")
            await soon(lambda: h.hub.engine.handled())

            async def save(e):
                moved = h.tony.moves()
                assert (await e.calls("keep_stance"))["result"] == {
                    "ok": True, "tilt_deg": 2.7, "changed": {"joint": "left_knee", "deg": 38},
                    "you_stand": "like this from now on, after every move",
                    "now": "If they want no answer, end your turn without a word. Else one word. When they say it again, "
                           "save it again: their hands may have moved you by then."}
                bus.publish("felt.limb_moved", {"text": "Someone is moving my right leg."}, src="tonyd")
                again = await soon(lambda: [m for m in h.eleven.got if "another pose" in m.get("text", "")])
                assert len(again) == 1 and again[0]["type"] == "contextual_update"  # he knows it, and says nothing
                assert (await e.calls("keep_stance", undo=True))["result"]["you_stand"].endswith("before")
                hands = h.hub.live.talk.hands
                assert not await hands._gesture("wave_left") and h.tony.moves() == moved  # no gesture undoes it
                monkeypatch.setattr(BodyClient, "now", lambda self: SimpleNamespace(tilt=100))
                assert (await e.calls("keep_stance"))["result"] == {"ok": False, "why": "I am not on my feet"}
                done.set()
            done = asyncio.Event()
            await h.somebody_says("Fine. Keep this one, please.", save)
            await asyncio.wait_for(done.wait(), 5)
    asyncio.run(run())


def test_he_talks_as_loud_as_he_is_told_to(house, capsys):
    async def run():
        async with house() as h:
            async def softer(e):
                async def volume(**how):
                    return (await e.calls("volume", **how))["result"]
                assert await volume(to="softer") == {
                    "ok": True, "you_talk_at": "30 percent", "now": "A word, so that they hear it."}
                assert (await volume(to="whisper"))["you_talk_at"] == "10 percent"
                assert (await volume(percent=1))["you_talk_at"] == "5 percent"
                assert await volume(to="softer") == {
                    "ok": False, "why": "you talk at 5 percent already, softer nobody would hear you"}
                assert "stop" in (await volume(percent=100))["music"]
                assert "louder you cannot" in (await volume(to="louder"))["why"]
                assert (await volume(to="normal"))["you_talk_at"] == "50 percent, as loud as usual"
                assert (await volume(percent=60))["you_talk_at"] == "60 percent"
            await ask(h, "Not so loud, please.", softer)

        async with house() as h:  # he was switched off and on again
            assert h.hub.audio.speaker.percent == 60
            assert [await asyncio.to_thread(cli.main, ["volume", how]) for how in ("normal", "20%", "quiet")] == [0, 0, 1]
            assert h.hub.audio.speaker.percent == 20
            assert capsys.readouterr().out == "50 percent, before 60\n20 percent, before 50\n"
    asyncio.run(run())


def test_he_practises_and_tells_how_it_went(house, monkeypatch):
    dreamed = []
    monkeypatch.setattr("tonypi.core.client.LabClient.call", lambda self, op, **a: {
        "moves": {"moves": []}, "dreams": {"about": {"crouch": "crouch N cm down"}},
        "practise": {"moves": len(dreamed), "minutes": a.get("minutes")}}[op])

    async def run():
        async with house() as h:
            async def nothing(e):
                assert "daydream" in (await e.calls("practise"))["result"]["why"]
                dreamed.append("crouch_4cm")
                got = (await e.calls("practise", minutes=3))["result"]
                assert (got["ok"], got["will_try"], got["for_minutes_at_most"], got["finished"]) == (True, 1, 3, False)
                asked.set()
            asked = asyncio.Event()
            await h.somebody_says("Teddy, practise a little.", nothing)
            await asyncio.wait_for(asked.wait(), 5)
            await asyncio.sleep(0.1)
            assert h.hub.live.busy()  # the conversation stays open meanwhile
            bus.publish("practising", {"state": "begins", "moves": 1})
            bus.publish("practised", {"name": "crouch_4cm", "says": "", "worked": True, "why": "", "gone": False, "n": 1, "of": 1})
            await soon(lambda: any("crouch 4cm: it worked" in m.get("text", "") for m in h.eleven.got))
            bus.publish("practising", {"state": "over", "worked": 1, "tried": 1, "why": "that was all of it"})
            told = await soon(lambda: [m for m in h.eleven.got if "1 of 1 dreamed moves worked" in m.get("text", "")])
            assert told[0]["type"] == "user_message" and not h.hub.live.busy()  # now he speaks up
    asyncio.run(run())


def test_stop_does_not_wait_for_a_model_and_a_new_request_lifts_it(house):
    async def run():
        async with house() as h:
            async def wave(e):
                assert (await e.calls("act", move="wave", count=5))["result"]["ok"]
            await h.somebody_says("Teddy, wave.", wave)
            await soon(lambda: h.hub.body_now().busy)
            await asyncio.sleep(0.6)

            async def wave_again(e):  # whatever the model thinks
                assert "stopped" in (await e.calls("act", move="wave"))["result"]["why"].lower()
                refused.set()
            refused, t0 = asyncio.Event(), time.monotonic()
            said = asyncio.create_task(h.somebody_says("Stop that right now, please.", wave_again, seconds=1.5))
            await soon(lambda: h.hub.body_now().latched and not h.hub.body_now().busy)
            assert time.monotonic() - t0 < 0.8 and not said.done()  # in the middle of the sentence
            await soon(lambda: any("You were told to stop" in m.get("text", "") for m in h.eleven.got))
            await asyncio.wait_for(refused.wait(), 5)
            assert h.hub.body_now().latched

            h.hub.engine.stop_t -= 40  # long after the first words were replayed
            await h.eleven.hears("Teddy, wave again.")
            assert (await h.eleven.calls("act", move="wave"))["result"]["ok"]
    asyncio.run(run())


@pytest.mark.parametrize("stop, ago_s", [("Hold on.", 0), ("Stop.", 0), ("Stop.", 6)])
def test_what_is_said_so_long_after_a_stop_is_a_sentence_of_its_own(house, stop, ago_s):
    """ElevenLabs can wait for more after "Hold on.", and takes whatever comes for the rest of it."""
    async def run():
        async with house() as h:
            async def says(text, seconds=0.8):
                h.eleven.saying, h.level = text, 6000
                await asyncio.sleep(seconds)
                h.level = 200

            async def squats(text):
                h.eleven.patience_s = 0.4
                assert (await ask(h, text, lambda e: e.calls("act", move="squat", count=5)))["result"]["ok"]
                h.eleven.patience_s = 99
                await soon(lambda: h.hub.body_now().busy and time.monotonic() - h.hub.words_t > 2)
            await squats("Teddy, do five squats.")
            await says(stop)
            await soon(lambda: h.hub.body_now().latched)
            await asyncio.sleep(2.5)
            await says("Go on.")
            await soon(lambda: len(h.hub.read) == 2 and not h.hub.read_t)
            for t in ("stop_t", "early_stop_t"):  # it was a while ago
                setattr(h.hub.engine, t, getattr(h.hub.engine, t) - ago_s)
            h.hub.read[0] = (h.hub.read[0][0] - ago_s, h.hub.read[0][1])
            t = h.hub.last_stop_t
            await h.eleven.hears(f"{stop} Go on.")
            await soon(lambda: not h.hub.body_now().latched)
            assert h.hub.last_stop_t == t and not h.hub.read

            await squats("Do five more.")
            await says("Stop.", 0.6)
            await asyncio.sleep(0.4)
            await says("Go home.")
            await soon(lambda: len(h.hub.read) == 2 and not h.hub.read_t)
            await h.eleven.hears("Stop. Go home.")  # that was one breath, and he stays where he is
            await asyncio.sleep(0.5)
            assert h.hub.body_now().latched
    asyncio.run(run())


def said() -> list[str]:
    return [e["text"] for e in memory().events(("said",))]


def test_a_single_word_does_not_make_him_wait(house):
    async def run():
        async with house() as h:
            h.eleven.patience_s = 6

            async def waits(e):
                await e.speaks("I am waiting.")
            await h.somebody_says("Wait.", waits)
            t0 = time.monotonic()
            await soon(said)
            assert time.monotonic() - t0 > 0.7  # there might have been more
            await h.somebody_says("Teddy, could you please", waits, seconds=1.2)
            await asyncio.sleep(2)
            assert len(said()) == 1
    asyncio.run(run())


def test_a_whole_sentence_does_not_make_him_wait(house):
    async def run():
        async with house() as h:
            await h.somebody_says("Teddy, hello.", lambda e: e.speaks("Evening."))
            await soon(said)
            h.eleven.patience_s = 1.9

            async def waits(text: str) -> float:
                t0, n = time.monotonic(), len(said())
                await soon(lambda: len(said()) > n, 5)
                return time.monotonic() - t0
            await h.somebody_says("That looks better.", lambda e: e.speaks("Good."), seconds=1.2)
            assert 0.7 < await waits("Good.") < 1.7  # there might have been more
            await h.somebody_says("Can you see the", lambda e: e.speaks("See what?"), seconds=1.4)
            assert await waits("See what?") > 1.9  # something is to come
            h.hub.live.talk.whom.others = True
            await h.somebody_says("That looks better.", lambda e: e.speaks("Does it?"), seconds=1.2)
            assert await waits("Does it?") > 1.9  # they talk to each other
    asyncio.run(run())


@pytest.mark.parametrize("then", ["it is over", "it is his arms"])
def test_a_noise_does_not_keep_a_single_word_from_him(house, monkeypatch, then):
    async def run():
        async with house() as h:
            await h.somebody_says("Teddy, hello.", lambda e: e.speaks("Evening.", 0.3))
            await soon(lambda: said() == ["Evening."])
            h.eleven.patience_s, noise = 6, True
            monkeypatch.setattr(Hearing, "speaking", property(lambda _: noise))
            await h.somebody_says("Wait.", lambda e: e.speaks("I am waiting."))
            await asyncio.sleep(1.5)
            assert len(said()) == 1  # somebody may be going on
            if then == "it is over":
                noise = False
            else:
                monkeypatch.setattr(h.hub, "_whirrs", lambda: True)
            await soon(lambda: len(said()) == 2, 2)
    asyncio.run(run())


def test_told_to_sleep_he_wakes_for_nothing_but_his_name(house, monkeypatch):
    from tonypi.voice import service

    monkeypatch.setattr(service, "GOODNIGHT_S", 0.6)
    monkeypatch.setattr(service, "NAME_S", 0.8)

    async def run():
        async with house() as h:
            store.set_autonomy(wander_until=time.time() + 600)

            async def goodnight(e):
                assert "asleep" in (await e.calls("sleep"))["result"]["now"]
                await e.speaks("Goodnight.", 0.5)
            await h.somebody_says("Teddy, go to sleep until I call you.", goodnight)
            await soon(lambda: said() == ["Goodnight."] and h.hub.voice == "off", 5)
            assert store.autonomy_state()["wander_until"] == 0  # nor does he work on something of his own

            bus.publish("warn", {"text": "My battery is low. Please charge me."})
            for words in ("Sarah, did you take the keys?", "Tony is asleep now.", "Goodnight, Teddy."):
                heard = len(h.eleven.ears)
                await h.somebody_says(words, seconds=len(words.split()) * 0.3 + 0.3)
                await soon(lambda: len(h.eleven.ears) > heard)
                await soon(h.hub._listens.done)
            h.hub.engine.fx.notice("Somebody came in.")
            await asyncio.sleep(0.3)
            assert h.hub.voice == "off" and h.hub.untold and said() == ["Goodnight."]

        async with house() as h:  # he was switched off and on again
            assert h.hub.status()["asleep_since"] and not h.eleven.prompt
            await h.somebody_says("Hey, Teddy.", lambda e: e.speaks("Yes?"), 0.8)
            await soon(lambda: said() == ["Goodnight.", "Yes?"])
            assert "called you by your name. You slept since" in h.eleven.prompt
            assert not h.hub.asleep
        async with house() as h:
            assert not h.hub.asleep
    asyncio.run(run())


def test_what_he_dreamed_and_found_out_he_knows_at_the_next_talk(house, monkeypatch):
    from tonypi.voice import service

    monkeypatch.setattr(service.LabClient, "dreams", lambda self, since=None: {"lately": {"tried": 1200, "new": [
        {"name": "one_leg", "says": "stand on one leg", "holds_up": 0.97}]}})

    async def run():
        async with house() as h:
            bus.publish("learned", {"text": "My left knee is softer than my right one."})
            await soon(lambda: h.hub.news and h.hub.dreamed)
            await h.somebody_says("Teddy, is there any news from your knees?")
            await soon(lambda: h.hub.voice == "on" and h.eleven.prompt)
            for words in ("tried out 1,200 movements", "one_leg (stand on one leg)", "My left knee is softer"):
                assert words in h.eleven.prompt
            assert not h.hub.news
    asyncio.run(run())


def test_he_looks_up_at_whoever_talks_to_him(house):
    async def run():
        async with house() as h:
            def tilt() -> float:
                return h.hub.body_now().head[1]

            async def looks_up():
                await soon(lambda: tilt() > 8 and not h.tony.d.head.neck.moving, 6)  # without a camera he dares three steps
                await asyncio.sleep(0.2)
            await h.somebody_says("Teddy, hello.")
            await looks_up()
            await h.hub.sleep_voice("a test")
            await soon(lambda: abs(tilt()) < 1, 8)

            await h.somebody_says("Teddy, hello.")
            await looks_up()
            h.tony.d.head.neck.angle["tilt"] = -30.0  # he was asked to look down
            await h.somebody_says("Teddy, what is there?")
            await h.hub.sleep_voice("a test")
            await soon(lambda: not h.hub.looks_up)
            await asyncio.sleep(1)
            assert tilt() == -30
    asyncio.run(run())


def test_what_is_wrong_with_him_waits_until_somebody_is_there(house):
    async def run():
        async with house() as h:
            for volts in (10.9, 10.8):
                bus.publish("warn", {"text": f"My battery is low, at {volts} volts. Please charge me."})
            bus.publish("warn", {"text": "I am plugged in, but it goes down.", "kind": "charger"})
            await soon(lambda: len(h.hub.untold) == 2)
            await asyncio.sleep(0.3)
            assert h.hub.voice == "off" and not h.eleven.prompt  # nothing is said into an empty room

            await h.somebody_says("Teddy, hello.", lambda e: e.speaks("Evening.", 0.4))
            await soon(lambda: h.hub.live.talk and h.hub.live.talk.saying)
            assert h.hub.untold  # not into the greeting
            told = await soon(lambda: [m["text"] for m in h.eleven.got if m["type"] == "user_message"], 5)
            low, plugged = told[0].splitlines()  # each by itself, and who is to hear it
            assert "10.8 volts" in low and "10.9" not in told[0] and 'tell your human: "I am plugged in' in plugged
            assert not h.hub.untold

            bus.publish("warn", {"text": "Camera disconnected.", "kind": "camera"})  # somebody is there now
            await soon(lambda: "Camera" in h.eleven.got[-1].get("text", ""), 4)
    asyncio.run(run())


def test_a_sign_in_his_words_is_for_his_arms(house, monkeypatch):
    monkeypatch.setattr("tonypi.voice.hands.CHANCE", (0.0,))  # no small gestures

    async def run():
        async with house() as h:
            body = h.tony.d
            monkeypatch.setattr(body.touch, "feed", lambda *a: [])
            body.touch.held = False
            t0 = []

            async def answer(e):
                await e.speaks("Good. You rather need it. 👋 Goodnight.", 2.0)
                t0.append(time.monotonic())
            await h.somebody_says("Teddy, I am going to bed.", answer)
            await soon(lambda: body.current)
            assert body.latest.skill in ("wave_left", "wave_right")
            assert 1.0 < time.monotonic() - t0[0] < 2.0  # not before he gets there
            await soon(lambda: said() == ["Good. You rather need it. Goodnight."])
            assert "👋 hello" in h.eleven.prompt

            await soon(h.hub.live.talk.hands._chosen.done, 8)
            nods, act = [], body.head.gesture
            monkeypatch.setattr(body.head, "gesture", lambda name, *a, **k: nods.append(name) or act(name, *a, **k))
            await h.somebody_says("Teddy, are you there?", lambda e: e.speaks("👍 Yes.", 0.5))
            await soon(lambda: nods == ["nod"])

            async def asked(e):
                await e.calls("act", move="nod")
                await e.speaks("Nodding. 👍 There.", 2.0)
            await h.somebody_says("Nod for me.", asked)
            await soon(lambda: said()[-1] == "Nodding. There.", 6)
            assert nods == ["nod"] * 2  # the sign beside it would have been another one
    asyncio.run(run())


async def tells_a_story(h, seconds: float = 8.0) -> str:
    """He is in the middle of a long sentence, and nobody answers him any more."""
    story = "I would like to tell you a very long story about a kettle and a bear who lived in a small house by the sea"
    await h.somebody_says("Teddy, hello.", lambda e: e.speaks(story, seconds))
    await soon(lambda: h.hub.live.talk and h.hub.live.talk.saying and h.hub.audio.talking)
    await soon(lambda: h.eleven.ears)
    await asyncio.sleep(1.2)
    assert h.hub.audio.talking and h.hub.audio.speaker.queue and h.eleven.heard_s < 1
    return story


def test_a_story_without_an_end_goes_on(house):
    async def run():
        async with house() as h:
            def told():
                return sum(m.get("text", "").startswith(GO_ON) for m in h.eleven.got)
            await h.somebody_says("Teddy, tell me a story.", lambda e: e.speaks(
                "There was a bear who lived on a hill, and every morning he walked down to...", 1.0))
            await soon(lambda: h.hub.live.talk and h.hub.live.talk.saying)
            assert not told()  # not before he has said it
            await soon(told)
            assert 'The last they heard of you was "hill, and every morning he walked down to".' in h.eleven.got[-1]["text"]
            await h.eleven.speaks("the river, and there...", 0.5)
            await soon(lambda: told() == 2)
            await h.eleven.speaks("he fished. That is all.", 0.5)
            await soon(lambda: said()[-1] == "he fished. That is all.")
            await h.somebody_says("And then?", lambda e: e.speaks("Well...", 0.5))
            await soon(lambda: said()[-1] == "Well...")
            await asyncio.sleep(0.5)
            assert told() == 2  # that was all he had to say
            wait = "I am looking around the whole room for your shoes, and that takes me a while..."

            async def looks(e):
                await e.calls("look", to="up")
                await e.speaks(wait, 0.5)
            await h.somebody_says("Where are my shoes?", looks)
            await soon(lambda: said()[-1] == wait)
            await asyncio.sleep(0.5)
            await h.hub.live.talk.news("A picture of a shelf.")
            seen = "There is a shelf with ten books, a cactus, a photo frame and..."
            await h.eleven.speaks(seen, 0.5)
            await soon(lambda: said()[-1] == seen)
            await asyncio.sleep(0.5)
            assert told() == 2  # more he would have to make up

            async def nods(e):
                await e.calls("act", move="nod")
                await e.speaks(f"{seen[:-4]} one day the shelf fell over, and everybody in the house woke up and...", 0.5)
            await h.somebody_says("Nod, and tell me about it.", nods)
            await soon(lambda: told() == 3)  # that is a story, whatever he does beside it
    asyncio.run(run())


def test_somebody_talks_over_him_and_he_listens(house):
    async def run():
        async with house() as h:
            story = await tells_a_story(h)
            before, t0 = h.eleven.heard_s, time.monotonic()
            question = asyncio.create_task(h.somebody_says("Teddy, what time is it?", lambda e: e.speaks("Late."), 1.5))
            await soon(lambda: not h.hub.audio.speaker.queue)
            assert time.monotonic() - t0 < 1.2 and not question.done()  # two words are enough
            await h.eleven.send("audio", audio_base_64=PCM, event_id=1)  # of the story, still on its way
            await soon(lambda: said()[1:] == ["Late."])
            assert h.eleven.got[-1] == {"type": "user_message", "text": "Teddy, what time is it?"}
            assert h.eleven.heard_s - before < 0.1  # in words, and not once more as a sound
            await question
            await h.somebody_says("And the day?", lambda e: e.speaks("Wednesday."))  # his ears are open again
            await soon(lambda: said()[2:] == ["Wednesday."] and h.eleven.heard_s - before > 0.4)
            assert [e["text"] for e in memory().events(("heard",))][1:] == ["Teddy, what time is it?", "And the day?"]
            assert said()[0].endswith("...") and story.startswith(said()[0][:-4]) and len(said()[0]) < 40
            assert len(h.played) == 3  # the story, "Late." and "Wednesday."
    asyncio.run(run())


@pytest.mark.parametrize("words_first", [False, True])
def test_told_to_stop_in_a_story_he_knows_how_far_he_got(house, words_first):
    async def run():
        async with house() as h:
            h.eleven.words_first = words_first
            story = await tells_a_story(h)
            await h.somebody_says("Teddy, stop.", lambda e: e.speaks("Stopped."))
            await soon(lambda: said()[1:] == ["Stopped."])
            last = " ".join(said()[0].split()[-9:-1])
            assert h.eleven.got[-1] == {"type": "user_message", "text": "Teddy, stop. <senses>You are quiet now: a word, or none. "
                                                                        f'The last they heard of you was "{last}".</senses>'}
            assert not any("You were told to stop" in m.get("text", "") for m in h.eleven.got)
            assert [e["text"] for e in memory().events(("heard",))][-1] == "Teddy, stop."
            rest = " ".join(story.split()[len(said()[0].split()) - 1:])  # that he had not said yet, for "go on"
            await soon(lambda: f'nobody has heard it: "{rest}"' in h.eleven.got[-1].get("text", ""))
            assert h.eleven.got[-1]["type"] == "contextual_update"  # and he does not begin with it by himself
            await h.somebody_says("Go on.", lambda e: e.speaks("The kettle was..."))
            await soon(lambda: GO_ON in h.eleven.got[-1].get("text", ""))  # such a short piece is no story
    asyncio.run(run())


def test_asked_to_go_on_at_once_he_knows_what_is_left_and_when_that_is_over(house):
    async def run():
        async with house() as h:
            def told(what):
                return [m["text"] for m in h.eleven.got if what in m.get("text", "")]
            await tells_a_story(h)
            await h.somebody_says("Wait.", lambda e: e.speaks("Waiting.", 0.5))
            await soon(lambda: said()[1:] == ["Waiting."] and not h.hub.audio.talking)
            assert not told("nobody has heard it")  # with that he might have gone on

            async def goes_on(e):
                rest, = told("nobody has heard it")
                await e.speaks(f"...{rest.split('"')[1]}", 1.0)
            await ask(h, "Go on.", goes_on)
            await soon(lambda: said()[-1].endswith("by the sea"))
            await asyncio.sleep(1)
            assert not told(GO_ON)  # there is no more of it
    asyncio.run(run())


def test_of_a_long_story_he_is_told_the_next_sentences_and_of_an_older_one_nothing(monkeypatch):
    monkeypatch.setattr("tonypi.voice.talk.REST_S", 0.1)
    line, told, quiet = "The old lighthouse stood on a rock, far out in the grey sea.", [], True
    audio = SimpleNamespace(speaker=SimpleNamespace(cut=lambda: None), talking=False)
    hub = SimpleNamespace(audio=audio, talks=lambda: not quiet, engine=SimpleNamespace(on_tony_spoke=lambda text: None),
                          last_stop_t=0.0)

    async def run():
        nonlocal quiet
        talk = Talk(LiveBrain(hub), ROUTE)

        async def tell(text, answer=True, about=""):
            told.append((text, answer, about))
        talk.tell = tell

        def tells(text, heard):
            talk.saying = text
            talk.cut_off(" ".join([*text.split()[:heard], "..."]))
        tells(" ".join([line] * 9), 3)
        await soon(lambda: told)
        rest = " ".join(line.split()[3:]) + f" {line} {line}"
        assert told == [(REST.format(rest, "", ""), False, "rest")]
        told.clear()
        tells(" ".join([line] * 6), 3)  # there is little left: all of it, or he stopped where the piece did
        await soon(lambda: told)
        assert told == [(REST.format(" ".join(line.split()[3:] + [line] * 5), "", ""), False, "rest")]
        for hub.last_stop_t, body in ((time.monotonic() - 9, ("", "")),  # he has begun another move instead
                                      (time.monotonic(), (UNDONE[0].format("squat 4, bow"), UNDONE[1]))):
            told.clear()
            talk.undone = time.monotonic(), ["squat 4", "bow"]
            tells(" ".join([line] * 9), 3)
            await soon(lambda: told)
            assert told == [(REST.format(rest, *body), False, "rest")]
        quiet = False
        tells(" ".join([line] * 9), 3)
        tells("Waiting.", 1)  # that is no story
        await asyncio.sleep(0)
        assert talk.rest
        tells(f"{line} {line}", 20)
        quiet = True
        await asyncio.sleep(0.4)
        assert len(told) == 1
    asyncio.run(run())


@pytest.mark.parametrize("first, words_first", [
    ("", False), ("", True), ("Waiting.", False), ("Waiting.", True), ("I am waiting right here, until you ask me.", False)])
def test_told_to_wait_he_does_not_tell_on(house, first, words_first):
    rest = "Its keeper was a quiet man who painted the tower white every spring, and he kept the lamp turning all winter."

    async def run():
        async with house() as h:
            await tells_a_story(h)
            h.eleven.words_first = words_first
            await h.somebody_says("Hold on.", lambda e: e.speaks(f"{first}\n{rest}".strip(), 0.8, rest_s=6))
            await soon(lambda: h.eleven.number > 1)
            t0 = time.monotonic()
            await soon(lambda: not h.hub.audio.talking, 4)  # and not for 7 s
            assert (len(first) > 20) == (1.5 < time.monotonic() - t0 < 3)  # a longer sentence is not cut off
            await h.eleven.send("audio", audio_base_64=PCM, event_id=h.eleven.number)  # more of it
            await soon(lambda: any(f'nobody has heard it: "{rest}"' in m.get("text", "") for m in h.eleven.got))
            assert not h.hub.audio.talking and said()[1:] == [first] * bool(first)
            story = f"{rest} That is all."
            await h.somebody_says("Okay, go on.", lambda e: e.speaks(story, 0.5))
            await soon(lambda: said()[-1] == story)  # now they want to hear it
    asyncio.run(run())


@pytest.mark.parametrize("words_first", [False, True])
def test_what_he_says_after_a_call_is_counted_by_itself(house, words_first):
    seen = "There is a shelf with ten books on it, and a cactus, and beside them stands a photo of somebody with a hat."

    async def looks(e):
        await e.speaks("Let me have a look at it.", 0.3, event_id=7)
        await e.calls("feel")
        await e.speaks(seen, 7, event_id=7)

    async def run():
        async with house() as h:
            h.eleven.words_first = words_first
            await h.somebody_says("Teddy, what is there?", looks)
            talk = h.hub.live.talk
            await soon(lambda: talk.saying == seen and talk._n_heard() == 4, 4)
            await h.somebody_says("Wait.", lambda e: e.speaks("Waiting."))
            await soon(lambda: said()[2:] == ["Waiting."], 4)
            n = len(said()[1].split()) - 1
            assert 4 <= n < 8 and seen.startswith(said()[1][:-4])
            rest = " ".join(seen.split()[n:])
            await soon(lambda: any(f'nobody has heard it: "{rest}"' in m.get("text", "") for m in h.eleven.got))
    asyncio.run(run())


@pytest.mark.parametrize("words_first", [False, True])
def test_what_he_is_told_in_passing_he_does_not_read_out(house, words_first):
    told = "<contextual_update>\n<context_id>clock</context_id>\n</contextual_update>"

    async def run():
        async with house() as h:
            h.eleven.words_first = words_first
            await h.somebody_says("Teddy, hello.", lambda e: e.speaks(f"Hello there.\n\n{told}\n\nIt is late.", 1.0, rest_s=7))
            await soon(lambda: h.hub.audio.talking)
            t0 = time.monotonic()
            await soon(lambda: said() == ["Hello there."])
            assert not h.hub.audio.talking and time.monotonic() - t0 < 2
    asyncio.run(run())


@pytest.mark.parametrize("words_first", [False, True])
def test_when_he_has_only_copied_a_line_he_gets_the_words_once_more(house, words_first):
    async def run():
        async with house() as h:
            h.eleven.words_first = words_first

            def got(text):
                return sum(m.get("text") == text for m in h.eleven.got)
            await h.somebody_says("Teddy, what time is it?", lambda e: e.speaks("<clock> is nine fifty-three.", 0.5))
            await soon(lambda: got(ONCE_MORE) == got("Teddy, what time is it?") == 1)
            await h.eleven.speaks("<clock> is nine fifty-three.", 0.5)
            await asyncio.sleep(1)
            assert got("Teddy, what time is it?") == 1 and not said()  # not for ever
            await h.somebody_says("What time is it?", lambda e: e.speaks("It is nine fifty-three.", 0.5))
            await soon(lambda: said() == ["It is nine fifty-three."])
            assert not got("What time is it?")
    asyncio.run(run())


def test_told_to_wait_he_may_say_a_little_more_than_a_word(house):
    async def run():
        async with house() as h:
            await tells_a_story(h)
            await h.somebody_says("Wait.", lambda e: e.speaks("I stopped. Go on when you're ready.", 0.4))
            await soon(lambda: said()[1:] == ["I stopped. Go on when you're ready."])
    asyncio.run(run())


def test_a_question_that_begins_with_wait_gets_an_answer(house):
    async def run():
        async with house() as h:
            await tells_a_story(h)
            await h.somebody_says("Wait, why?", lambda e: e.speaks("The sea was too loud."))
            await soon(lambda: said()[1:] == ["The sea was too loud."])
            assert {"type": "user_message", "text": "Wait, why?"} in h.eleven.got
    asyncio.run(run())


def test_asked_to_go_on_he_does_not_only_end_the_sentence(house):
    async def run():
        async with house() as h:
            def told():
                return sum(m.get("text", "").startswith(GO_ON) for m in h.eleven.got)
            await tells_a_story(h)
            await h.somebody_says("Wait.", lambda e: e.speaks("Waiting."))
            await soon(lambda: said()[1:] == ["Waiting."])
            await h.somebody_says("Go on, please.", lambda e: e.speaks("...by its sound, before it came into view.", 0.4))
            await soon(told)
            await h.eleven.speaks("...One night it did not come at all.", 0.4)
            await soon(lambda: said()[-1].endswith("at all."))
            await asyncio.sleep(0.5)
            assert told() == 1
    asyncio.run(run())


def test_talked_over_before_his_story_is_written_he_knows_how_far_he_got(house):
    story = "The kettle had been on the stove since the morning, and the bear waited for it to boil, because the whole house " \
            "was cold and he had promised everybody some tea. Nobody came."

    async def run():
        async with house() as h:
            await h.somebody_says("Teddy, a story.", lambda e: e.speaks(story, 7.0, rest_s=2, written_s=2.5))
            await soon(lambda: h.hub.audio.talking)
            talk = h.hub.live.talk
            await soon(lambda: talk._n_heard() == 5, 3)
            begun = talk.saying
            assert story.startswith(begun) and begun.endswith("he had pro") and talk.near().startswith("The kettle")
            await h.somebody_says("Wait.", lambda e: e.speaks("Waiting."))
            await soon(lambda: said()[1:] == ["Waiting."], 4)  # and not all of the story, when its words come
            n = len(said()[0].split()) - 1
            assert 5 <= n < 9 and story.startswith(said()[0][:-4])
            assert any(f'The last they heard of you was "{" ".join(story.split()[:n][-8:])}"' in m.get("text", "")
                       for m in h.eleven.got)
            rest = " ".join(story.split()[n:])
            await soon(lambda: [m["text"].split('"')[1] for m in h.eleven.got if "nobody has heard it" in m.get("text", "")]
                       == [rest], 4)
    asyncio.run(run())


def test_one_word_waits_until_he_has_finished(house):
    async def run():
        async with house() as h:
            story = await tells_a_story(h, 2.2)
            before, h.eleven.patience_s = h.eleven.heard_s, 6
            await h.somebody_says("Yes.", lambda e: e.speaks("Good."))
            assert h.hub.audio.speaker.queue and h.eleven.heard_s == before
            await soon(lambda: said() == [story, "Good."])  # he was not interrupted, and does not wait for more
            assert h.eleven.got[-1] == {"type": "user_message", "text": "Yes."} and h.eleven.heard_s == before
    asyncio.run(run())


def test_a_quick_answer_is_told_to_him(house):
    async def run():
        async with house() as h:
            await h.somebody_says("Teddy, hello.", lambda e: e.speaks("Shall I wave?", 1.5))
            await soon(lambda: h.hub.reading and h.hub.audio.talking and time.monotonic() > h.hub.audio.voice_until)
            before = h.eleven.heard_s
            await h.somebody_says("Yes, please.", lambda e: e.speaks("Good."), 0.8)  # before the microphone is open again
            await soon(lambda: h.eleven.got[-1:] == [{"type": "user_message", "text": "Yes, please."}])
            assert h.eleven.heard_s - before < 0.1
            await h.eleven.send("audio", audio_base_64=PCM, event_id=1)  # a rest of the question
            await soon(lambda: said() == ["Shall I wave?", "Good."])
            assert len(h.played) == 2  # and that is heard, although nothing was interrupted
    asyncio.run(run())


@pytest.mark.parametrize("words, seconds, before_s, late_s", [
    ("Can you wave at me?", 1.6, 0.55, 0), ("Why?", 0.4, 0.3, 0.7),  # begun over his last word, and read long after it
    ("Why?", 0.4, -0.1, 0), ("Why?", 0.4, -0.3, 0)])  # begun after it: his microphone opens in the middle of the word
def test_a_quick_answer_reaches_him_whole(house, words, seconds, before_s, late_s):
    async def run():
        async with house() as h:
            await h.somebody_says("Teddy, hello.", lambda e: e.speaks("Shall I wave?", 2.0))
            audio, h.eleven.reads_after_s, h.eleven.patience_s = h.hub.audio, late_s, 1
            await soon(lambda: h.hub.reading and audio.talking and audio.voice_until - time.monotonic() < before_s, 5)
            await h.somebody_says(words, lambda e: e.speaks("Good."), seconds)
            await soon(lambda: [m["text"] for m in h.eleven.got if m["type"] == "user_message"] == [words])
            await soon(lambda: said() == ["Shall I wave?", "Good."])
    asyncio.run(run())


def test_half_a_sentence_waits_for_its_other_half(house):
    async def run():
        async with house() as h:
            await h.somebody_says("Teddy, hello.", lambda e: e.speaks("Shall I wave?", 1.5))
            await soon(lambda: h.hub.reading and h.hub.audio.talking and time.monotonic() > h.hub.audio.voice_until)
            await h.somebody_says("Yes, and after that", seconds=1.4)
            await asyncio.sleep(0.6)
            await h.somebody_says("bow.", seconds=0.6)
            await soon(lambda: [m["text"] for m in h.eleven.got if m["type"] == "user_message"])
            assert h.eleven.got[-1]["text"] == "Yes, and after that bow."
    asyncio.run(run())


@pytest.mark.parametrize("words, after_s, in_words", [("Go on.", 0.05, True), ("Why?", 0.3, True),
                                                      ("Can you wave at me?", 1.2, False)])
def test_while_his_motors_run_no_scrap_of_a_quick_answer_reaches_him(house, monkeypatch, words, after_s, in_words):
    """The end of a word makes the agent wait 7 s for the rest of it, whatever it is told meanwhile."""
    async def run():
        async with house() as h:
            await h.somebody_says("Teddy, hello.", lambda e: e.speaks("Shall I wave?", 1.5))
            audio = h.hub.audio
            await soon(lambda: h.hub.reading and audio.talking)
            monkeypatch.setattr(h.hub, "_whirrs", lambda: True)
            await soon(lambda: time.monotonic() > audio.voice_until + after_s)
            before = h.eleven.heard_s
            await h.somebody_says(words, lambda e: e.speaks("Good."), 0.5 if in_words else 1.6)
            await soon(lambda: said() == ["Shall I wave?", "Good."])
            told = [m["text"] for m in h.eleven.got if m["type"] == "user_message"]
            assert told == ([words] if in_words else [])
            assert h.eleven.heard_s - before < 0.05 if in_words else h.eleven.heard_s - before > 1.4
    asyncio.run(run())


@pytest.mark.parametrize("stopped", [False, True])
def test_without_the_second_pair_of_ears_he_hears_a_quick_answer_from_its_first_word(house, stopped):
    async def run():
        async with house() as h:
            await h.somebody_says("Teddy, hello.", lambda e: e.speaks("Shall I wave?", 1.5))
            await soon(lambda: h.hub.audio.talking and time.monotonic() > h.hub.audio.voice_until)
            h.hub.reading = False
            if stopped:  # what was said before a stop must not come after it, and lift its latch
                h.hub.engine.stop_t = time.monotonic()
            before = h.eleven.heard_s
            # over before the room has been quiet for long, also on a busy computer
            await h.somebody_says("Yes.", lambda e: e.speaks("Good."), 0.25 if stopped else 0.4)
            await asyncio.sleep(0.3)
            heard = h.eleven.heard_s - before
            assert heard < 0.1 if stopped else 0.35 < heard < 0.6
            if not stopped:
                await soon(lambda: said() == ["Shall I wave?", "Good."])
    asyncio.run(run())


@pytest.mark.parametrize("name", ["skip_turn", "`skip_turn`", "Skip turn.", "skip_..."])
def test_the_name_of_his_silence_is_not_said_aloud(house, name):
    async def run():
        async with house() as h:
            await h.somebody_says("Teddy, hello.", lambda e: e.speaks("Hello.", 0.3))
            await soon(lambda: said() == ["Hello."])
            await h.somebody_says("And the yellow one is for Anna.", lambda e: e.speaks(name, 0.5, rest_s=2))
            await soon(lambda: h.eleven.number == 2)
            await asyncio.sleep(0.1)
            assert not h.hub.audio.speaker.queue and not h.hub.live.talk.saying and len(h.played) == 2
            await h.somebody_says("Teddy, what time is it?", lambda e: e.speaks("Skip the small hand. It is late.", 0.3))
            await soon(lambda: said()[1:] == ["Skip the small hand. It is late."])
            assert len(h.played) == 3
    asyncio.run(run())


def test_a_short_answer_does_not_bring_the_question_back(house):
    async def run():
        async with house() as h:
            await h.somebody_says("Teddy, are you there?", lambda e: e.speaks("Yes.", 0.3))
            await soon(lambda: h.hub.audio.talking)
            before = h.eleven.heard_s
            await soon(lambda: said() == ["Yes."])
            await asyncio.sleep(1)
            assert h.eleven.heard_s == before
    asyncio.run(run())


@pytest.mark.parametrize("before", ["his ears", "his answer", "his next word"])
def test_his_line_breaks_and_nobody_has_to_ask_twice(house, before):
    async def run():
        async with house() as h:
            async def breaks(e):
                if before == "his next word":  # he has done what they wanted
                    await e.calls("act", move="wave")
                await e.ws.close()

            async def answers(e):
                await e.hears("Wave, please.")
                await e.speaks("There.")
            await h.somebody_says("Teddy, hello.", lambda e: e.speaks("Hello."))
            await soon(lambda: h.hub.audio.voice_until > 0 and not h.hub.talks())
            await asyncio.sleep(0.5)
            if before == "his ears":  # nobody knows what was said
                h.eleven.answers.append(lambda e: e.ws.close())
                h.level = 6000
                await asyncio.sleep(0.5)
                h.level = 200
            else:
                await h.somebody_says("Wave, please.", breaks)
            await soon(lambda: not h.hub.live.voice_on)
            h.eleven.heard_s = 0.0
            h.eleven.answers.append(answers)
            await soon(lambda: h.hub.live.voice_on, 5)
            if before == "his next word":
                await asyncio.sleep(1)
                return [h.eleven.heard_s, *h.eleven.answers] == [0, answers] or pytest.fail("he was asked again")
            await soon(lambda: [e["text"] for e in memory().events(("said",))] == ["Hello.", "There."])
            assert 0.4 < h.eleven.heard_s < 0.7  # that alone, and not the hello before it
    asyncio.run(run())


def test_his_line_breaks_for_longer_and_he_says_so(house):
    async def run():
        async with house() as h:
            async def breaks(e):
                e.down, h.hub.last_wake_t = True, NEVER  # they began to talk a while ago
                await e.ws.close()

            async def answers(e):
                await e.hears("Wave, please.")
                await e.speaks("There.")
            await h.somebody_says("Teddy, hello.", lambda e: e.speaks("Hello."))
            await soon(lambda: h.hub.audio.voice_until > 0 and not h.hub.talks())
            await h.somebody_says("Wave, please.", breaks)
            await soon(lambda: h.played.count(eleven.recorded(eleven.CANNOT)) == 1, 5)
            h.eleven.heard_s, h.eleven.down, h.hub.next_retry_t = 0.0, False, NEVER
            h.eleven.answers.append(answers)
            await soon(lambda: [e["text"] for e in memory().events(("said",))] == ["Hello.", "There."], 5)
            assert 0.4 < h.eleven.heard_s < 0.7
    asyncio.run(run())


def test_which_words_are_his_own():
    talk = LiveBrain(SimpleNamespace(audio=SimpleNamespace(voice_until=time.monotonic() + 9)))
    talk.last_lines.append("The captain waited for forty years, and then the clock on the wall stopped.")
    for text, whole in ("The captain waited", False), ("For 40 years.", True), ("and the clock on the w", False):
        assert talk.own_words(text, whole)
    for text, whole in ("And then bow.", False), ("and the clock bow", True), ("Hello.", True), ("Stop.", False):
        assert not talk.own_words(text, whole)
    assert talk.own_words("And then")
    talk.audio.voice_until = time.monotonic() - 0.5  # now somebody else can say that, but not what he said last
    assert not talk.own_words("And then") and talk.own_words("the wall") and talk.own_words("for forty years")
    talk.last_lines.append("I do not know where they were.")
    assert not talk.own_words("There?") and talk.own_words("They were.")


def test_what_he_is_saying_just_now_is_recognised_when_his_ears_make_something_else_of_it():
    now = time.monotonic()
    audio = SimpleNamespace(voice_t=now - 10, voice_until=now + 10)
    brain = LiveBrain(SimpleNamespace(audio=audio))
    brain.talk = Talk(brain, Route("eleven", "m"))
    story = " ".join(f"word{i}" for i in range(20)) + " and the captain reduced the wind by one half " + " ".join(["more"] * 20)
    brain.talk.saying = story
    assert brain.talk.near().startswith("word15") and brain.talk.near().endswith("by one half")
    assert brain.own_words("the kept in produce the win", True) and not brain.own_words("can you sit down please", True)
    audio.voice_t, audio.voice_until = now - 1, now + 19  # he comes to that only later
    assert not brain.own_words("the kept in produce the win", True)
    brain.talk.saying = f"{story} And on the hill the bear still waits."
    assert not brain.own_words("Wait.")
    audio.voice_t, audio.voice_until = now - 19, now + 1
    assert brain.own_words("Wait.") and not brain.own_words("Hold on.")


@pytest.mark.parametrize("written, said", [
    ("It is a pan and tilt camera. [Maker's page](https://example.com/a_(b)/faq)", "It is a pan and tilt camera."),
    ("It costs 30 euros. ([Shop](https://example.com/1), [Test](https://example.com/2)).", "It costs 30 euros."),
    ("The [guide](https://example.com) says **no**.", "The guide says no."),
    ("Look at https://www.example.com/page then. It is new (https://a.com/new).", "Look at example.com then. It is new."),
    ("It is at https://example.com/a/b.", "It is at example.com."),
    ("# Two things\n- The `turn_left` move.\n- 3 * 4 is _twelve_.", "Two things\nThe turn left move.\n3 * 4 is twelve."),
    ("Nothing [sic] to see (yet).", "Nothing [sic] to see (yet).")])
def test_a_printed_page_is_not_read_aloud(written, said):
    assert aloud(written) == said


@pytest.mark.parametrize("words", ["Sarah, did you take the keys?",  # to somebody else
                                   "tell you a fairy long story"])  # himself, as his own ears make it out
def test_what_does_not_interrupt_him(house, words):
    async def run():
        async with house() as h:
            await tells_a_story(h, 5)
            h.hub.engine.social = type(h.hub.engine.social)()
            before = h.eleven.heard_s
            await h.somebody_says(words, seconds=1.8)
            await asyncio.sleep(0.5)
            assert h.hub.audio.speaker.queue and h.eleven.heard_s == before and not h.hub.audio.replaying
    asyncio.run(run())


def test_he_talks_with_his_hands_and_they_come_down_when_he_is_interrupted(house, monkeypatch):
    monkeypatch.setattr("tonypi.voice.hands.CHANCE", (1.0,))
    monkeypatch.setattr(BodyClient, "asides", lambda self: ["talk_beat_left", "talk_beat_right"])  # the longest: 2.1 s

    async def run():
        async with house() as h:
            body = h.tony.d
            monkeypatch.setattr(body.touch, "feed", lambda *a: [])  # joints that jump to their place feel like hands
            body.touch.held = False
            await tells_a_story(h)
            await soon(lambda: body.current is None)
            await soon(lambda: body.current)  # the next gesture begins
            await soon(lambda: h.hub.audio.whirrs)  # that noise is his own
            assert not h.hub.body_now().busy  # it is by the way: he can be asked for a move at any time
            await h.somebody_says("Teddy, what time is it?", lambda e: e.speaks("Late."), 1.5)
            await soon(lambda: said()[1:] == ["Late."] and body.current is None)
            arms = {sid: Calibration().to_pulse(sid, deg) for sid, deg in standing().items() if sid in (8, 16)}
            assert body.latest.skill == "stand" and {s: goal for s, goal, _ in h.tony.moves() if s in arms} == arms
            assert not any("stand" in m.get("text", "") for m in h.eleven.got)  # and nobody makes words about it
    asyncio.run(run())


@pytest.mark.parametrize("word", ["Stop.", "Wait."])
def test_stop_and_wait_are_heard_while_he_talks(house, word):
    async def run():
        async with house() as h:
            await tells_a_story(h)
            await asyncio.to_thread(h.tony.c.call, "act", move="wave", count=5)
            await soon(lambda: h.hub.body_now().busy)
            t0, said = time.monotonic(), asyncio.create_task(h.somebody_says(word, seconds=0.8))
            await soon(lambda: h.hub.body_now().latched and not h.hub.audio.speaker.queue)
            assert time.monotonic() - t0 < 0.8 and not said.done()
            await said
            await soon(lambda: h.eleven.got[-1].get("text", "").startswith(f"{word} <senses>You are quiet now"))
            await asyncio.sleep(0.3)
            assert h.hub.body_now().latched
            await h.somebody_says("Teddy, go on with that.")
            await soon(lambda: not h.hub.body_now().latched)  # the next thing that is said lifts it
    asyncio.run(run())


def test_a_shout_pauses_him_while_he_talks(house):
    async def run():
        async with house() as h:
            await tells_a_story(h)
            await asyncio.to_thread(h.tony.c.call, "act", move="wave", count=5)
            await soon(lambda: h.hub.body_now().busy)
            h.hub.engine.hearing.floor, h.level = 20.0, 9000
            await soon(lambda: not h.hub.body_now().busy, 1)
            h.level = 200
            assert not h.hub.body_now().latched
    asyncio.run(run())


def test_he_plays_the_tune_of_a_dance(house):
    """He hears remarks and a stop through it, and it is over with the move. Each dance that he makes up has its own."""
    async def run():
        async with house() as h:
            speaker, played, tunes = h.hub.audio.speaker, [SILENCE], h.hub.tunes
            following, speaker.next = speaker.next, lambda: played.append(following()) or played[-1]
            await soon(lambda: tunes.get("dance_disco") is not None)
            h.hub.tunes = {"wave_right": np.full(60 * 48_000, 8000, np.int16)}
            for count, word in ((2, ""), (5, "Stop.")):
                await h.somebody_says("Teddy, wave.", lambda e, n=count: e.calls("act", move="wave", count=n))
                await soon(lambda: len(speaker.tune) and h.hub.body_now().busy)
                assert len(speaker.tune) < 60 * 48_000  # from where he is by now
                await soon(lambda: 2400 in np.frombuffer(played[-1], np.int16))
                before = h.eleven.heard_s
                if not word:
                    for text in ("That looks very nice.", "And who taught you that?"):
                        await h.somebody_says(text, lambda e, text=text: e.speaks(f"{len(text)} letters.", 0.3), 1.3)
                        await soon(lambda: said()[-1:] == [f"{len(text)} letters."])
                        assert h.eleven.got[-1] == {"type": "user_message", "text": text}
                    assert any(1190 < x < 2390 for x in np.frombuffer(b"".join(played), np.int16)[::480])  # softer beside words
                else:
                    await h.somebody_says(word, seconds=0.8)
                    assert h.hub.body_now().latched
                await soon(lambda: not len(speaker.tune), 20)
                assert h.eleven.heard_s - before < 0.1 and h.hub.body_now().latched == bool(word)
                await soon(lambda: not h.hub.audio.sounds and not h.hub.body_now().busy)
            async def dances(move):
                bus.publish("moving", {"move": move, "job": 9})
                await asyncio.sleep(0.2)
                return len(speaker.tune)
            assert not await dances("bow")

            h.hub.tunes, dreams = tunes, json.loads(GIVEN.read_text())["dreams"]
            for move in [d["move"] for d in dreams if d["effect"] == "dance"][:2]:  # the second is livelier, say
                keep(user_dir() / "lab/moves/dance_6.json", {"move": move})
                assert not await dances("dance_6")
                bus.publish("dreamed", {"name": "dance_6", "effect": "dance"})
                await soon(lambda: tunes.get("dance_6") is not None)
                assert await dances("dance_6") and np.array_equal(speaker.tune[-9600:], tune_to(move)[-9600:])
    asyncio.run(run())


def test_a_quick_word_after_a_stop_is_told_to_him(house):
    async def run():
        async with house() as h:
            await tells_a_story(h)
            await asyncio.to_thread(h.tony.c.call, "act", move="wave", count=5)
            await soon(lambda: h.hub.body_now().busy)

            async def obeys(e):
                await e.send("interruption", event_id=2)
                await e.speaks("Very well.", 1.2, 2)
            await h.somebody_says("Stop.", obeys, 0.8)
            await soon(lambda: h.eleven.got[-1].get("text", "").startswith("Stop. <senses>You are quiet now"))
            await soon(lambda: h.hub.live.talk.saying == "Very well." and time.monotonic() > h.hub.audio.voice_until)
            before = h.eleven.heard_s
            await h.somebody_says("And then bow.", seconds=0.6)
            assert h.hub.body_now().latched
            await soon(lambda: h.eleven.got[-1] == {"type": "user_message", "text": "And then bow."})
            assert h.eleven.heard_s - before < 0.1
            await soon(lambda: not h.hub.body_now().latched)
            await soon(lambda: not h.hub.audio.talking)
            await h.somebody_says("Thank you.")
            await soon(lambda: h.eleven.heard_s - before > 0.3)  # and he hears again
    asyncio.run(run())


def test_words_for_somebody_else_are_doubted_while_they_are_said(house):
    async def run():
        async with house() as h:
            await h.somebody_says("Teddy, hello.")
            await soon(lambda: h.hub.voice == "on" and memory().events(("heard",)))
            h.hub.engine.social = type(h.hub.engine.social)()
            await asyncio.sleep(0.6)
            said = asyncio.create_task(h.somebody_says("Sarah, did you take the keys?", seconds=1.8))
            doubt = await soon(lambda: [m for m in h.eleven.got if "probably not for you" in m.get("text", "")])
            assert doubt[0]["type"] == "contextual_update" and "talking to Sarah" in doubt[0]["text"] and not said.done()
            await soon(lambda: memory().events(("heard",))[-1]["data"] == {"to_me": False})
    asyncio.run(run())


def test_the_second_pair_of_ears_is_there_when_he_moves_without_a_conversation(house, monkeypatch):
    from tonypi.voice import service

    monkeypatch.setattr(service, "EARS_STAY_S", 0.5)

    async def run():
        async with house() as h:
            await asyncio.sleep(0.3)
            assert not h.eleven.ears  # nobody listens in while he sits still and nobody talks to him
            await asyncio.to_thread(h.tony.c.call, "act", move="wave", count=5)
            await soon(lambda: h.eleven.ears)
            await h.eleven.ears[0].close(1011)  # they break off ...
            await soon(lambda: len(h.eleven.ears) == 2)  # ... and come back
    asyncio.run(run())


@pytest.mark.parametrize("needed_s", [0.2, 9])
def test_his_second_pair_of_ears_hangs_up_and_gets_no_goodbye(monkeypatch, needed_s):
    """ElevenLabs does not always answer it. That is no failure, unless he still needs them."""
    monkeypatch.setenv("ELEVENLABS_API_KEY", "k")

    async def run():
        async def ears(ws):
            await ws.send(json.dumps({"message_type": "session_started"}))
            ws.transport.pause_reading()  # whatever comes, there is no answer
            await asyncio.sleep(0.4 if needed_s > 1 else 5)
            ws.transport.abort()

        async with serve(ears, "127.0.0.1", 0) as server:
            monkeypatch.setattr(eleven, "API", f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
            audio, hears, t0 = SimpleNamespace(open_ring=[], open_listeners=[]), [], time.monotonic()
            reading = asyncio.create_task(eleven.read_along(
                audio, print, lambda: time.monotonic() < t0 + needed_s, lambda yes: hears.append((yes, time.monotonic() - t0))))
            while not reading.done():
                for listener in audio.open_listeners:
                    listener(bytes(2 * MIC_CHUNK))
                await asyncio.sleep(0.02)
            assert hears[0][0] and not hears[1][0] and hears[1][1] < 0.7 and time.monotonic() - t0 < 2
            assert isinstance(reading.exception(), ConnectionClosedError) == (needed_s > 1)
    asyncio.run(run())


def test_he_feels_a_hand_and_says_so(house):
    async def run():
        async with house() as h:
            bus.publish("felt.lifted", {"text": "Someone picked me up or is shaking me."}, src="tonyd")
            felt = await soon(lambda: [m for m in h.eleven.got if "picked me up" in m.get("text", "")])
            assert felt[0]["type"] == "user_message" and h.hub.voice == "on"  # it woke him, and he may answer
    asyncio.run(run())


def test_requests_and_words_through_the_socket(house):
    from tonypi.voice.client import VoiceClient

    async def run():
        async with house() as h:
            c = VoiceClient(h.sock)
            await asyncio.to_thread(c.say, "Dinner is ready.")
            await soon(lambda: h.eleven.read_out == ["Dinner is ready."])  # in his voice, without a conversation
            assert h.hub.voice == "off"
            assert "eleven" in (await asyncio.to_thread(c.text, "What is new?"))["told"]
            got = await soon(lambda: [m for m in h.eleven.got if m["type"] == "user_message"])
            assert "What is new?" in got[0]["text"] and "written to you" in got[0]["text"]
            said = [e["text"] for e in memory().events(("said", "heard"))]
            assert said == ["Dinner is ready.", "What is new?"]
            st = await asyncio.to_thread(c.status)
            assert st["session"] == "on" and st["deep_brain"] is False and json.dumps(st)
    asyncio.run(run())


def test_he_only_claims_to_have_said_what_he_said(house, monkeypatch):
    from tonypi.voice import live
    from tonypi.voice.client import VoiceClient

    async def run():
        async with house() as h:
            c, hub = VoiceClient(h.sock), h.hub
            assert await asyncio.to_thread(c.say, "Good morning.") is True
            with monkeypatch.context() as m:
                m.setattr(live, "SAY_ANSWER_S", 0.2)
                hub.audio.speaker.until = time.monotonic() + 0.6  # he is still talking
                assert await asyncio.to_thread(c.say, "Breakfast.") is False  # not yet
            await soon(lambda: h.eleven.read_out == ["Good morning.", "Breakfast."])

            with monkeypatch.context() as m, pytest.raises(RuntimeError, match="loudspeaker is gone"):
                m.setattr("tonypi.voice.audio.Speaker.gone", True)
                await asyncio.to_thread(c.say, "Unplugged.")

            h.eleven.down, hub.live._account._next = True, ("", NEVER)
            monkeypatch.setattr(hub.engine, "someone_near", lambda s: True)
            with pytest.raises(RuntimeError, match="no voice works"):
                await asyncio.to_thread(c.say, "Offline.")
            assert not await asyncio.to_thread(hub.remind, promise("Your tea."))  # the mind keeps it ...
            h.eleven.down, hub.no_voice_until = False, NEVER
            assert await asyncio.to_thread(hub.remind, promise("Your tea."))  # ... until he could say it
            said = ["Good morning.", "Breakfast.", "Your tea."]
            await soon(lambda: [e["text"] for e in memory().events(("said",))] == said)
    asyncio.run(run())


def test_a_reminder_that_nobody_seems_to_hear(house, monkeypatch):
    monkeypatch.setattr("tonypi.voice.service.HEARD_S", 0.4)

    async def run():
        async with house() as h:
            hub, noticed = h.hub, [False]
            monkeypatch.setattr(hub.engine, "someone_near", lambda s: noticed[0])

            async def asked(seconds, every=""):  # the mind asks him again and again
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    if await asyncio.to_thread(hub.remind, promise("It is seven.", every)):
                        return True
                    await asyncio.sleep(0.02)
                return False

            assert not await asked(1.0) and h.eleven.read_out == ["It is seven."] * 2  # at once, after 1 and after 3 "minutes"
            assert not await asked(0.6) and len(h.eleven.read_out) == 3
            noticed[0] = True  # somebody stirs right after the call: they have heard it
            assert await asked(0.2) and len(h.eleven.read_out) == 3
            assert await asked(0.2) and len(h.eleven.read_out) == 4 and not hub.calls  # and whoever is there hears it once
            for day, up, said in (range(24), False, 5), ((), False, 5), ((), True, 6):  # that one is said once, and at night
                monkeypatch.setattr("tonypi.voice.service.DAY", day)  # only to somebody who is up
                noticed[0] = up
                assert await asked(0.2, "2 hours") and len(h.eleven.read_out) == said and not hub.calls
    asyncio.run(run())


def test_ten_more_minutes_said_to_an_alarm_mean_that_alarm(house):
    async def run():
        async with house() as h:
            hub = h.hub
            await asyncio.to_thread(hub.remind, promise("It is seven.", wake=True))
            await soon(lambda: not hub.talks())
            await h.somebody_says("Teddy, ten more minutes.")  # their words open the conversation
            await soon(lambda: hub.voice == "on")
            now = h.eleven.prompt.partition("# Now")[2]
            assert 'you woke them: "It is seven." That is over now.' in now and "`remember` and wake=true before" in now
            await asyncio.to_thread(hub.remind, promise("Your eggs are done."))  # in the middle of one he is told in passing
            await soon(lambda: [m["type"] for m in h.eleven.got if 'you reminded them: "Your eggs' in m.get("text", "")] == [
                "contextual_update"])
            hub.rang = time.monotonic() - 3600, hub.rang[1]
            assert "Your eggs" not in hub.lately()  # an hour later nobody means that one
    asyncio.run(run())


def test_he_wakes_somebody(house, monkeypatch):
    monkeypatch.setattr("tonypi.voice.service.WAKE_S", 0.2)

    async def run():
        async with house() as h:
            hub, loud = h.hub, []
            monkeypatch.setattr(hub.engine, "someone_near", lambda s: True)  # he sees them lie there
            say = hub.live.say
            monkeypatch.setattr(hub.live, "say", lambda text: loud.append(hub.audio.speaker.percent) or say(text))
            hub.volume("whisper")
            hub.asleep = time.time()
            p, t0 = promise("It is seven.", "day", wake=True), time.monotonic()
            while len(loud) < 4:
                assert not await asyncio.to_thread(hub.remind, p) and time.monotonic() - t0 < 5
                await asyncio.sleep(0.02)
            assert loud == [50, 65, 80, 95] and time.monotonic() - t0 > 1.4 and hub.audio.speaker.percent == 10
            assert not hub.asleep  # nor need they call him by his name
            hub.engine.social.typed_t = hub.engine.clock()  # they do something
            assert await asyncio.to_thread(hub.remind, p) and len(loud) == 4 and not hub.calls
            assert await asyncio.to_thread(hub.remind, promise("Half past.", wake=True)) and len(loud) == 5  # up already: once
            again = promise("One more minute is up.", wake=True) | {"t": time.time() - 5}
            assert not await asyncio.to_thread(hub.remind, again) and len(loud) == 6  # that they asked for it is no sign of it
            await asyncio.to_thread(hub.remind, promise("It is seven. Up you get.", wake=True, late=600))
            assert h.eleven.read_out[-1] == when.with_time("Up you get.", time.time())  # not seven any more
    asyncio.run(run())


def test_when_a_model_is_gone_the_next_one_thinks_in_the_same_voice(house, monkeypatch):
    monkeypatch.setenv("TONYPI_MODEL_VOICE", "eleven:gone, eleven:gemini-helium:minimal")

    async def run():
        async with house() as h:  # found out before anybody talks
            await h.somebody_says("Teddy, hello.")
            await soon(lambda: h.hub.voice == "on")
            assert h.hub.status()["voice"] == "eleven:gemini-helium:minimal" and h.hub.wake_failures == 0
            assert [a["conversation_config"]["agent"]["prompt"]["llm"] for a in h.eleven.agents.values()] == ["gemini-helium"]
    asyncio.run(run())


def test_a_conversation_goes_on_while_his_deep_half_cannot_start(house, monkeypatch):
    monkeypatch.setattr("tonypi.voice.service.RETRY_S", 0.2)

    async def run():
        async with house() as h:
            await h.somebody_says("Teddy, hello.", lambda e: e.speaks("Hello."))
            await soon(lambda: said() == ["Hello."])
            talk, failures = h.hub.live.talk, h.hub.brain_failures
            await soon(lambda: h.hub.brain_failures > failures + 1)
            assert h.hub.live.voice_on and h.hub.live.talk is talk
    asyncio.run(run())


def test_an_alarm_rings_without_the_internet(house):
    memory().note("Wake Sam at seven.", "promise", due=time.time() + 3600, say="It is seven.", wake=True)

    async def run():
        async with house() as h:
            sound = eleven.recorded("It is seven.")
            assert sound and not h.played
            h.eleven.down = True
            models.health.failed(ROUTE, "no internet")
            assert not await asyncio.to_thread(h.hub.remind, promise("It is seven.", wake=True))  # nobody has stirred yet
            assert h.played == [sound] and not h.eleven.read_out
            hub, hub.calls = h.hub, {}
            assert not await asyncio.to_thread(hub.remind, promise("It is seven.", wake=True, late=600))
            assert h.played == [sound] * 2 and not h.eleven.read_out  # better the wrong time than none
    asyncio.run(run())


def test_without_any_voice_he_does_not_break(house):
    async def run():
        async with house() as h:
            h.eleven.down = True
            h.hub.live._account._next = ("", NEVER)
            for failed in (1, 2):
                await h.somebody_says("Teddy, are you there?")
                await soon(lambda n=failed: h.hub.wake_failures == n)
                assert h.hub.voice == "off" and not h.hub.audio.replaying
                await asyncio.sleep(0.8)  # until these words count as over
            assert h.played.count(eleven.recorded(eleven.CANNOT)) == 1  # he says so, and does not go on about it
            h.eleven.down = False
            await h.somebody_says("Teddy, hello?")
            await soon(lambda: h.hub.voice == "on")
    asyncio.run(run())
