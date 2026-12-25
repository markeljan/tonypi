"""The voice service and the deep brain behind GPT-Live, without audio, Codex, tonyd or the brain store (fakes only).
Voices with a head of their own: test_voice_talk.py. Microphone and speaker: test_voice_audio.py."""
import asyncio
import base64
import importlib.util
import json
import logging
import re
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tonypi.companion.attention import STOP_WORDS, Social
from tonypi.companion.hearing import Segment
from tonypi.core import bus
from tonypi.mind import models
from tonypi.mind.memory import memory
from tonypi.tonyd.pulse import LOOSE
from tonypi.voice import codex, eleven, live, service
from tonypi.voice.audio import MIC_CHUNK, NEVER, Audio


class FakeStore:
    def __init__(self):
        self.calls = []
        self.state = {}

    def __getattr__(self, name):
        def call(*a, **kw):
            self.calls.append((name, a, kw))
            if name == "memory_snapshot":
                return "MEMORY-SNAPSHOT"
            if name == "autonomy_state":
                return dict(self.state)
            if name == "set_autonomy":
                self.state.update(kw)
        return call


class FakeAutonomy:
    def __init__(self):
        self.session, self.calls = None, []

    async def on_user_activity(self):
        self.calls.append("user")

    async def on_stop(self):
        self.calls.append("stop")


class FakeHub:
    """The voice service as the brain sees it."""

    def __init__(self):
        self.audio, self.voice = Audio(), "off"
        self.engine = SimpleNamespace(social=Social(), on_tony_spoke=lambda text: None)
        self.last_wake_t = self.last_heard_t = NEVER
        self.last_stop_latched = True
        self.switch_brain, self.on_transcript, self.on_live_delegation = (lambda text: None,) * 3
        self.body_now = lambda: None
        self.woke, self.when_up, self.news, self.asleep = [], [], [], 0.0

    async def wake(self, why, hold=True):
        self.woke.append((why, hold))
        return False

    async def say_when_up(self, text):
        self.when_up.append(text)
        return True


@pytest.fixture(autouse=True)
def gpt_live(monkeypatch):
    """These tests are about GPT-Live, whatever voices this machine has keys for."""
    monkeypatch.setenv("TONYPI_MODEL_VOICE", "codex:gpt-live-1.2")
    monkeypatch.setattr(models, "health", models._Health())
    monkeypatch.setattr(models, "missing", lambda via: "")


@pytest.fixture
def mk(monkeypatch):
    """make a LiveBrain whose Codex RPCs, speech and memory are recorded."""
    store = FakeStore()
    monkeypatch.setattr(live, "_brain_store", lambda: store)
    monkeypatch.setattr(models, "ask", lambda task, job="ask", system="", tools=False, **_:
                        f"Without Codex{', away' if 'is away: ' in system else ''}: {task} ({job})"
                        if tools and "It is " in system else "")

    def make(results=None):
        brain = live.LiveBrain(FakeHub())
        brain.tid, brain.calls, brain.spoken, brain.store = "L", [], [], store

        async def rpc(method, params=None, timeout=None):
            brain.calls.append((method, params))
            if results and method in results:
                return results[method](params)
            if method in ("thread/start", "thread/fork"):
                return {"thread": {"id": f"thread{len(brain.calls)}"}}
            return {"turn": {"id": f"turn{len(brain.calls)}"}}
        brain._rpc = rpc

        async def say(text):
            brain.spoken.append(text)
            return True
        brain.say, brain.speak = say, brain.spoken.append
        brain.append = lambda item, text, speak=True: brain.spoken.append(text) or True
        return brain
    return make


def methods(brain):
    return [m for m, _ in brain.calls]


def test_getting_up_is_news_after_a_fall_but_not_on_the_way_to_a_move(mk):
    async def run():
        brain, told = mk(), []

        async def tell(text, answer):
            told.append((text, answer))
        brain.tell_voice = tell
        brain.talk = SimpleNamespace(asking=[], turning=False, whole_t=NEVER, jobs={7}, refused={6}, moved=lambda *_: ("", []),
                                     how_often=lambda ev: "")
        for topic, data in (("recovered", {"tries": 1}),  # asked to dance while he sat
                            ("moved", {"job": 6, "move": "squat", "result": "failed"}),  # the answer has told him
                            ("moved", {"job": 7, "move": "dance", "result": "done", "got_up_first": True}),
                            ("fell", {"tilt": 80, "text": "I fell forward."}), ("recovered", {"tries": 2})):
            brain.happened(bus.Event(topic, data, "tonyd", 0.0, 0.0))
        await asyncio.sleep(0)
        assert told == [("<senses>dance: done (got up from the floor first).</senses>", False),
                        ("<senses>I fell forward.</senses>", False), ("<senses>Got up again after 2 tries.</senses>", True)]
    asyncio.run(run())


def test_gpt_live_hands_everything_to_the_brain_without_filler(mk):
    params = mk().realtime_params("test-sdp")
    assert params["clientManagedHandoffs"] is False and params["delegationAckFiller"] is False
    assert params["prompt"] and params["transport"]["sdp"] == "test-sdp" and params["threadId"] == "L"


def test_realtime_reader_distinguishes_requested_closure_from_errors(caplog):
    async def run(method, params):
        session = codex.Codex(FakeHub())
        stream = asyncio.StreamReader()
        stream.feed_data((json.dumps({"method": method, "params": params}) + "\n").encode())
        stream.feed_eof()
        session.proc = type("Proc", (), {"stdout": stream})()
        await session._reader(asyncio.Queue())
        assert session.voice_closed.is_set()
        assert session.closed.is_set()

    caplog.set_level(logging.INFO, logger=codex.log.name)
    asyncio.run(run("thread/realtime/closed", {"reason": "requested"}))
    assert caplog.records[-1].levelno == logging.INFO
    asyncio.run(run("thread/realtime/closed", {"reason": "disconnected"}))
    assert caplog.records[-1].levelno == logging.WARNING
    asyncio.run(run("thread/realtime/error", {"reason": "requested"}))
    assert caplog.records[-1].levelno == logging.WARNING


def _body(monkeypatch, hub):
    """A body the test sets by hand, and what the service asks of tonyd."""
    body = SimpleNamespace(busy=False, latched=False, held=False, lying=False, head=(0.0, 0.0), move="", tilt=0.0,
                           asked=[])

    class Tonyd:
        def stop(self, latch=False):
            body.asked.append(("stop", latch))

        def unlatch(self):
            body.asked.append(("unlatch",))

        def close(self):
            pass
    monkeypatch.setattr(service, "TonydClient", Tonyd)
    hub.body_now = lambda: body
    return body


def test_switch_to_local_starts_the_agent_and_switch_to_live_only_acks(monkeypatch):
    switched, said = [], []
    monkeypatch.setattr(service.switch, "parse_switch",
                        lambda t: "off" if "local" in t else "live" if "live" in t else "pi" if "pie" in t else None)
    monkeypatch.setattr(service.switch, "request_switch", switched.append)

    async def run():
        hub = service.Hub()
        hub.say = said.append
        hub.heard("Ciao, switch to the pie")  # retired harnesses are not targets any more
        hub.on_live_delegation("switch to live")
        hub.last_switch_t = NEVER
        assert hub.heard("switch to local please") is None  # words for the service, not for him
        hub.on_live_delegation("switch to local please")  # the same words, once more
        await asyncio.sleep(3.2)
    asyncio.run(run())
    assert switched == ["local"]
    assert said == ["I am already here.", "Switching to the local agent."]


def test_stop_is_an_engine_intent_not_a_keyword_override(monkeypatch):
    """No model in the stop path: a stop at the start of an utterance stops a moving body on the words so far; while
    nothing moves, a stop meant for Tony stops (and latches) once the utterance ends; background talk doesn't."""
    async def run():
        hub = service.Hub()
        body = _body(monkeypatch, hub)
        body.busy = True
        hub.on_transcript(" Stop")  # moving: stopped on the partial transcript
        await asyncio.sleep(0.05)
        assert body.asked == [("stop", True)]
        hub._pause_timer.cancel()
        hub._utterance_done()  # the same utterance ending doesn't stop twice
        await asyncio.sleep(0.05)
        assert len(body.asked) == 1
        body.busy = False
        hub.engine.stop_t = hub.last_stop_t = NEVER
        hub.heard("hey Sarah, stop it, you're blocking the TV, and then let us talk about something else entirely")
        await asyncio.sleep(0.05)
        assert len(body.asked) == 1  # idle, and talking to someone else: not a stop for Tony
        hub.heard_locally("Tony, stop")  # local ears: meant for Tony
        await asyncio.sleep(0.05)
        assert body.asked[1:] == [("stop", True)]
    asyncio.run(run())


def test_the_replay_of_a_stop_does_not_stop_again(monkeypatch):
    async def run():
        hub = service.Hub()
        stops, body = [], _body(monkeypatch, hub)
        hub.stop_body = lambda why, latch: stops.append(why)
        body.busy = True

        def says(text):
            hub.on_transcript(text)
            hub._pause_timer.cancel()
            hub._utterance_done()
        says("Stop.")
        assert len(stops) == 1
        says("Stop.")  # the replayed words, 0.5 s later: the engine already stopped
        assert len(stops) == 1
        hub.engine.stop_t -= 3.0
        says("Stop!")  # said again later: stops again
        assert len(stops) == 2
    asyncio.run(run())


def test_a_pause_does_not_hold_back_the_stop_that_latches(monkeypatch):
    async def run():
        hub = service.Hub()
        body = _body(monkeypatch, hub)
        for why, latch in (("startled", False), ("held", False), ("heard 'Stop'", True), ("heard 'Stop.'", True)):
            hub.stop_body(why, latch)
            await asyncio.sleep(0.05)
        assert body.asked == [("stop", False), ("stop", True)]
    asyncio.run(run())


def test_nothing_but_the_owner_asking_again_lifts_the_latch(monkeypatch):
    async def run():
        hub = service.Hub()
        body = _body(monkeypatch, hub)
        body.latched = True
        hub.heard("please stop that")  # a stop word: still latched
        hub.last_stop_t = hub.engine.stop_t = NEVER
        hub.heard("the weather is nice today")  # not for him
        hub.unlatch("he said: don't stop now")  # whatever the engine makes of it, a stop word never unlatches
        await asyncio.sleep(0.05)
        assert ("unlatch",) not in body.asked
        hub.heard("Teddy, walk forward")
        hub.wait_unlatched()  # what `act` does before a move
        assert body.asked[-1] == ("unlatch",)
    asyncio.run(run())


def test_the_socket():
    async def run():
        hub = service.Hub()
        assert await hub.handle({"op": "ping"}) == {"pong": True}
        st = await hub.handle({"op": "status"})
        assert (st["mode"], st["session"], st["voice"], st["deep_brain"]) == ("live", "off", "", False)
        assert json.dumps(st)
        assert "voice" in [j["job"] for j in (await hub.handle({"op": "models"}))["jobs"]]
        for op in ("attach", "reply", "ask"):
            with pytest.raises(ValueError):
                await hub.handle({"op": op})
    asyncio.run(run())


def test_phone_mic_requests_are_dropped_when_tonys_own_mic_heard_the_user(mk, monkeypatch):
    """A companion phone and Tony's mic often hear the same words; the voice already has its copy. Requests the phone
    alone heard go to the brain labelled, also when they steer a running turn."""
    monkeypatch.setattr(live, "PHONE_WAIT_S", 0.0)
    brain = mk()

    async def go():
        brain.last_user_speech_t = time.monotonic() - 1.0  # Tony's mic heard speech a second ago
        r = await brain.send_text("tony walk forward to steps", "phone_mic")
        assert "dropped" in r and not brain.calls

        brain.last_user_speech_t = time.monotonic() - 60.0  # only the phone heard it
        assert (await brain.send_text("tony wave", "phone_mic"))["turn"]
        method, params = brain.calls[-1]
        assert method == "turn/start" and "phone" in params["additionalContext"]["source"]["value"]

        brain.l_turn = "T1"  # a running turn is steered, with the same label
        assert await brain.send_text("the other arm", "phone_mic") == {"turn": "T1"}
        method, params = brain.calls[-1]
        assert method == "turn/steer" and "phone" in params["additionalContext"]["source"]["value"]
    asyncio.run(go())
    assert [(e["kind"], e["src"], e["text"]) for e in memory().events()] == [
        ("heard", "phone_mic", "tony wave"), ("heard", "phone_mic", "the other arm")]


def test_fragments_are_merged_into_one_bridged_request(mk, monkeypatch):
    monkeypatch.setattr(live, "BRIDGE_QUIET_S", 0.4)
    brain = mk()
    brain.voice_started_t = time.monotonic()  # the session was just woken: speech now is for Tony

    async def go():
        brain.last_user_speech_t = time.monotonic()
        brain.utterance_done("Here's what I want you to do.")
        await asyncio.sleep(0.2)
        brain.last_user_speech_t = time.monotonic()
        brain.utterance_done("Walk to the door")
        await asyncio.sleep(1.0)
    asyncio.run(go())
    turns = [p for m, p in brain.calls if m == "turn/start"]
    assert len(turns) == 1 and "Here's what I want you to do. Walk to the door" in turns[0]["input"][0]["text"]


def test_no_bridge_when_delegated_or_too_short(mk, monkeypatch):
    monkeypatch.setattr(live, "BRIDGE_QUIET_S", 0.2)
    brain = mk()

    async def go():
        brain.utterance_done("wave your hand please")
        brain.last_delegation_t = time.monotonic()  # GPT-Live handed it off after all
        await asyncio.sleep(0.6)
        brain.utterance_done("The first")  # a 2-word fragment
        await asyncio.sleep(0.6)
    asyncio.run(go())
    assert not brain.calls


def test_speech_not_addressed_to_tony_is_not_bridged(mk, monkeypatch):
    monkeypatch.setattr(live, "BRIDGE_QUIET_S", 0.2)
    brain = mk()  # no wake, delegation, typed request or speech of Tony's for minutes: a TV talking

    async def go():
        brain.utterance_done("and the weather tomorrow looks dry")
        await asyncio.sleep(0.6)
        assert not brain.calls
        brain.utterance_done("Tony walk to the kitchen")  # names him: bridged
        await asyncio.sleep(0.6)
    asyncio.run(go())
    assert [m for m, _ in brain.calls] == ["turn/start"]


def test_what_is_said_goes_to_the_memory_and_the_bus_once():
    c = live.Conversation()
    with bus.subscribe("heard", "said") as heard:
        assert c.add("user", "Hey, are you there?")
        assert not c.add("user", "hey are you there", source="bridge")  # a bridge and a delegation of the same words
        assert c.add("assistant", "Hey, are you there?")
        assert c.add("user", "Pass me the salt.", to_me=False)
        got = [heard.get(1) for _ in range(3)]
    assert [(r["role"], r["text"]) for r in c.tail(10)] == [
        ("user", "Hey, are you there?"), ("assistant", "Hey, are you there?"), ("user", "Pass me the salt.")]
    assert [(e.topic, e.data.get("to_me", True)) for e in got] == [("heard", True), ("said", True), ("heard", False)]
    assert memory().events()[-1]["data"] == {"to_me": False}
    c.was_to_me()  # he has answered it
    assert memory().events()[-1]["data"] == {}
    c.add("user", "What a day.")
    c.was_to_others()  # ... and that was a mistake
    assert memory().events()[-1]["data"] == {"to_me": False}
    c.was_to_me()
    assert not memory().events()[-1]["data"]


def test_task_ids_survive_restarts(mk):
    a = mk()
    assert re.fullmatch(r"\d{4}-t1", a._next_task_id()) and a._next_task_id().endswith("-t2")
    assert mk()._next_task_id().endswith("-t3")


def test_worker_result_is_spoken_once_logged_and_remembered(mk):
    brain = mk()
    brain.workers["1030-t1"] = {"thread": "w1", "turn": "x", "title": "Tune walk", "brief": "b", "status": "running",
                                "started": time.monotonic(), "t_start": 1, "uses_body": True, "goal": "",
                                "goal_id": "g3", "source": "owner"}
    brain.by_thread["w1"] = "1030-t1"
    brain.last_message["w1"] = json.dumps({
        "status": "done", "spoken_sentence": "Walking is 20 percent faster.", "details": "5 trials each",
        "lesson": "Shorter steps fall less.", "commits": ["abc"], "needs_voice_restart": False, "question": None})
    brain.thread_tokens["w1"] = 1234

    async def go():
        brain.on_notification("turn/completed", {"threadId": "w1", "turn": {"id": "x", "status": "completed"}})
        await asyncio.sleep(0.05)
        await brain._worker_done("1030-t1", {})  # a second report changes nothing
    asyncio.run(go())
    assert brain.spoken == ["Walking is 20 percent faster."]
    task = memory().events(("task",))[-1]
    assert task["text"] == "Tune walk (done): Walking is 20 percent faster." and task["data"]["details"] == "5 trials each"
    assert (task["data"]["id"], task["data"]["goal"], task["data"]["tokens"]) == ("1030-t1", "g3", 1234)
    assert [n["text"] for n in memory().notes(("lesson",))] == ["Shorter steps fall less."]
    inject = [p for m, p in brain.calls if m == "thread/inject_items"][-1]
    assert "do not repeat" in inject["items"][0]["content"][0]["text"]

    brain.hub.asleep = 1.0  # told to sleep until he is called
    brain.workers["1030-t1"].update(status="running", done=False)
    asyncio.run(brain._worker_done("1030-t1", {"status": "completed"}))
    assert len(brain.spoken) == 1 and "Walking is 20 percent faster." in brain.hub.news[0]


@pytest.mark.parametrize("fork", [False, True])
def test_goal_worker_keeps_going_then_reports_without_token_cap(mk, fork):
    brain = mk()

    async def go():
        r = await brain._start_task({"title": "Walk 1 m", "brief": "walk", "uses_body": True, "tier": "astra",
                                     "goal": "1 m straight, 3/3 without falling", "goal_id": "g3",
                                     "full_context": fork})
        task_id = r.split()[1].rstrip(";")
        start, goal, turn = brain.calls[0][1], brain.calls[1], brain.calls[2][1]
        assert brain.calls[0][0] == ("thread/fork" if fork else "thread/start")
        assert start["ephemeral"] is False
        if not fork:
            assert start["serviceName"] == "tonypi-task"
        assert start["model"] == live.TIERS["astra"].model
        assert goal[0] == "thread/goal/set" and "3/3" in goal[1]["objective"]
        assert "tokenBudget" not in goal[1]
        assert "outputSchema" not in turn and "MEMORY-SNAPSHOT" in turn["additionalContext"]["memory"]["value"]
        thread = brain.workers[task_id]["thread"]
        brain.thread_tokens[thread] = 500_000  # usage accounting must not stop the worker
        brain.on_notification("turn/completed", {"threadId": thread, "turn": {"id": "turn3", "status": "completed"}})
        await asyncio.sleep(0.05)
        assert brain.workers[task_id]["status"] == "running" and not brain.spoken  # Codex continues the goal
        brain.on_notification("thread/goal/updated", {"threadId": thread, "goal": {"status": "complete"}})
        await asyncio.sleep(0.05)
        report = [p for m, p in brain.calls if m == "turn/start"][-1]
        assert report["outputSchema"] is live.WORKER_SCHEMA
        brain.last_message[thread] = '```json\n{"status": "done", "spoken_sentence": "I walked one meter."}\n```'
        brain.on_notification("turn/completed", {"threadId": thread, "turn": {"id": "r", "status": "completed"}})
        await asyncio.sleep(0.05)
        assert brain.spoken == ["I walked one meter."] and brain.workers[task_id]["status"] == "completed"
    asyncio.run(go())


def test_autonomy_host_session_lifecycle(mk, monkeypatch):
    brain = mk()
    stopped = []
    monkeypatch.setattr(live.LiveBrain, "_stop_body", staticmethod(lambda: stopped.append(1)))

    async def go():
        assert not brain.session_running() and not brain.l_busy() and not brain.body_task_running()
        assert brain.quiet_s() < 5  # a fresh start isn't "quiet" yet
        thread = await brain.start_session({"id": "g5", "title": "Map the home"}, "Goal g5 ...", False, 400_000)
        start = brain.calls[0][1]
        assert start["serviceName"] == "tonypi-autonomy" and start["ephemeral"] is False
        assert start["config"]["model_reasoning_effort"] == "medium"
        assert "run_skill" in start["config"]["mcp_servers.tonypi.disabled_tools"]
        assert "MEMORY-SNAPSHOT" in start["developerInstructions"]
        assert brain.calls[1] == ("thread/goal/set", {"threadId": thread, "objective": "Goal g5 ...",
                                                      "tokenBudget": 400_000})
        assert brain.session_running()
        brain.on_notification("thread/tokenUsage/updated", {"threadId": thread, "tokenUsage": {
            "total": {"totalTokens": 5000}, "last": {"inputTokens": 4000}}})
        assert brain.tokens_used_today() == 5000
        brain.on_notification("thread/goal/updated", {"threadId": thread, "goal": {"status": "complete"}})
        assert not brain.session_running()
        brain.calls.clear()
        await brain.end_session("finished")  # the scheduler cleans up a session that finished by itself
        assert "thread/goal/set" not in methods(brain)  # complete: nothing to pause; its last turn is interrupted
        assert "turn/interrupt" in methods(brain)
        await asyncio.sleep(0.05)
        task = memory().events(("task",))[-1]
        assert task["src"] == "autonomy" and task["data"]["goal"] == "g5" and task["data"]["tokens"] == 5000
        assert "goal complete" in task["text"]

        brain.calls.clear()  # an idle session with a still-active goal: paused, so Codex can't continue it untracked
        thread = await brain.start_session({"id": "g5", "title": "Map the home"}, "Goal g5 ...", False, 400_000)
        brain.on_notification("turn/completed", {"threadId": thread, "turn": {"id": "t", "status": "completed"}})
        brain.auto["last"] -= live.IDLE_END_S + 1
        assert not brain.session_running()
        await brain.end_session("finished")
        assert ("thread/goal/set", {"threadId": thread, "status": "paused"}) in brain.calls
        assert stopped == []  # no body this session

        brain.calls.clear()  # a body session ended because the owner spoke
        thread = await brain.start_session({"id": "g3", "title": "Walk"}, "Goal g3", True, 100_000)
        assert brain.calls[0][1]["config"]["mcp_servers.tonypi.disabled_tools"] == ["update_myself"]  # a human asks for it
        t_end = time.time()
        await brain.end_session("owner spoke")
        assert ("thread/goal/set", {"threadId": thread, "status": "paused"}) in brain.calls
        assert "turn/interrupt" in methods(brain) and stopped == [1] and not brain.session_running()
        from tonypi.brain import preempt_file

        assert float(preempt_file().read_text()) >= t_end - 1  # the session's learning batch stops at its next move

        brain.calls.clear()  # L already serves the owner: no tonyd stop (it could cut L's move off)
        await brain.start_session({"id": "g3", "title": "Walk"}, "Goal g3", True, 100_000)
        brain.l_turn, brain.l_turn_started = "LT", time.monotonic() - 5
        await brain.end_session("owner spoke")
        assert stopped == [1] and float(preempt_file().read_text()) < time.time() - 4  # marked when L's turn began
    asyncio.run(go())


def test_owner_speech_while_the_next_session_starts(mk):
    """The previous session's (closed, ending) dict must not hide the owner from the scheduler."""
    brain = mk()
    brain.autonomy = FakeAutonomy()
    brain.auto = {"thread": "old", "closed": True, "ending": True}
    brain.autonomy.session = {"goal_id": "g1", "starting": True}

    async def go():
        brain.on_dc_event({"type": "input_transcript.added", "item": {"text": "Tony, wave"}})
        await asyncio.sleep(0.01)
        assert brain.autonomy.calls == ["user"]
    asyncio.run(go())


def test_watchdog_survives_a_failed_rpc(mk, monkeypatch):
    async def boom(method, params=None, timeout=None):
        raise RuntimeError(f"{method}: turn already active")

    brain = mk()
    brain._rpc = boom
    brain.l_turn, brain.l_turn_started, brain.last_delegation = "T", time.monotonic() - 60, ("i1", "wave")
    brain.workers["w1"] = {"status": "running", "goal": "x", "turn": None, "idle_t": time.monotonic() - 999,
                           "thread": "W", "title": "x", "uses_body": False}
    reported = []

    async def report(task_id):
        reported.append(task_id)
    brain._report = report

    async def go():
        await brain._watch_once()  # interrupt and the re-run both fail: no exception escapes
        assert brain.l_turn is None and reported == ["w1"]
    asyncio.run(go())


def test_phone_mic_hearing_tonys_own_voice_is_dropped(mk, monkeypatch):
    monkeypatch.setattr(live, "PHONE_WAIT_S", 0.0)
    brain = mk()
    brain.autonomy = FakeAutonomy()
    brain.autonomy.session = {"goal_id": "g1"}
    brain.last_user_speech_t = time.monotonic() - 60.0  # Tony's mic heard nobody

    async def go():
        brain.audio.speaker.until = time.monotonic() + 2  # Tony is talking
        r = await brain.send_text("tony I'm going to try walking", "phone_mic")
        assert "talking" in r["dropped"]
        brain.audio.speaker.until = time.monotonic() - 30
        brain.convo.add("assistant", "Yeah, I'm Tony, a small humanoid robot.", source="voice")
        r = await brain.send_text("Tony small humanoid robot", "phone_mic")
        assert "matches" in r["dropped"]
        await asyncio.sleep(0.01)
        assert not brain.calls and brain.autonomy.calls == []  # autonomy not ended, nothing reached L
        assert (await brain.send_text("tony wave", "phone_mic"))["turn"]
    asyncio.run(go())


def test_owner_speech_and_stop_reach_autonomy(mk):
    brain = mk()
    brain.autonomy = FakeAutonomy()

    async def go():
        brain.autonomy.session = {"goal_id": "g1"}
        brain.audio.speaker.until = time.monotonic() + 5  # Tony is talking: his own echo isn't the owner
        brain.on_dc_event({"type": "input_transcript.added", "item": {"text": "hello"}})
        brain.audio.speaker.until = NEVER
        brain.on_dc_event({"type": "input_transcript.added", "item": {"text": "Tony"}})
        await asyncio.sleep(0.01)
        assert brain.autonomy.calls == ["user"]
        await brain.interrupt_all(body_only=True)
        await asyncio.sleep(0.01)
        assert brain.autonomy.calls == ["user", "stop"]
    asyncio.run(go())


def test_a_move_request_clears_the_body_pause(mk):
    brain = mk()
    brain.store.state["body_paused_until"] = time.time() + 1000
    brain._move_asked("ok, now walk forward")
    assert brain.store.state["body_paused_until"] == 0
    for text in ("thanks, that's all", "Don't move.", "What did you learn today?", "stand still", "turn off the light",
                 "no, stay there"):
        brain.store.state["body_paused_until"] = time.time() + 1000
        brain._move_asked(text)
        assert brain.store.state["body_paused_until"] > time.time(), text
    brain._move_asked("Tony, turn left and wave")
    assert brain.store.state["body_paused_until"] == 0


def test_parse_result_tolerates_wrapping():
    assert live.parse_result('noise {"status": "done"} tail') == {"status": "done"}
    assert live.parse_result("plain text") is None


# ---- the voice comes when somebody talks and goes when nobody does ---------------------------------------------------


def _chunk(level: int) -> bytes:
    return np.full(MIC_CHUNK, level, np.int16).tobytes()


class FakeVoiceLive:
    def __init__(self, hub):
        self.hub, self.starts, self.stops, self.is_busy, self.on = hub, 0, 0, False, False
        self.talk, self.wake_reason, self.up = None, "", True
        self.t = time.monotonic()
        self.heard = 0.0
        self.activity = []
        self.fail = 0  # the next N starts fail
        self.body_work = False
        self.spoken = []

    async def start_voice(self):
        self.starts += 1
        if self.fail:
            self.fail -= 1
            raise ConnectionError("no session")
        self.on, self.t = True, time.monotonic()

    async def stop_voice(self):
        self.stops += 1
        self.on = False
        self.hub.audio.drop_hold()

    async def get_ready(self):
        pass

    async def interrupt_all(self, body_only=False):
        pass

    async def attention(self, verdict, early):
        pass

    def replay(self):
        return {"lead": 0, "speed": 1.5}

    def utterance_done(self, text, verdict=None):
        pass

    @property
    def voice_on(self):
        return self.on

    def busy(self):
        return self.is_busy

    def last_activity(self):
        return self.t

    def heard_t(self):
        return self.heard

    async def say_in_talk(self, text):
        if self.on:
            self.spoken.append(text)
        return self.on

    def body_work_active(self):
        return self.body_work

    def _user_activity(self):
        self.activity.append(time.monotonic())


def _voice_hub(monkeypatch, idle=0.3):
    """A Hub with a fake voice session, a body that lies still and recorded words from Piper."""
    monkeypatch.setattr(service, "VOICE_IDLE_S", idle)
    hub = service.Hub()
    hub.senses, hub.said, hub.still = True, [], _body(monkeypatch, hub)

    async def say_local(text):
        hub.said.append(text)
        return True
    hub.say_local = say_local
    hub.live = FakeVoiceLive(hub)
    return hub


def test_voice_disconnects_when_idle_and_someone_talking_brings_it_back(monkeypatch):
    async def run():
        hub = _voice_hub(monkeypatch)
        fake = hub.live
        assert await hub.wake("service start", hold=False) and hub.voice == "on"
        keeper = asyncio.create_task(hub.keep_voice())
        fake.is_busy = True  # a brain turn or a background task: stays awake
        await asyncio.sleep(1.5)
        assert hub.voice == "on" and fake.stops == 0
        fake.is_busy = False
        await asyncio.sleep(1.2)
        assert hub.voice == "off" and fake.stops == 1
        for _ in range(100):  # 2 s of quiet room, then someone talks: no wake word
            hub._hear(_chunk(300))
        for _ in range(20):
            hub._hear(_chunk(6000))
        await asyncio.sleep(0.05)
        assert hub.voice == "on" and fake.starts == 2 and fake.activity  # an autonomy session was told
        assert hub.audio.hold is None or hub.audio.hold_released  # the words were held and replayed
        hub.audio.speaker.until = time.monotonic()  # he has answered
        fake.on = False  # dropped while working: reconnects
        fake.is_busy = True
        await asyncio.sleep(1.2)
        assert fake.starts == 3 and hub.voice == "on"
        fake.is_busy = False
        await asyncio.sleep(1.2)
        assert hub.voice == "off" and fake.starts == 3
        fake.is_busy = True  # a turn Codex starts by itself after a sleep: no wake for it
        await asyncio.sleep(1.2)
        assert hub.voice == "off" and fake.starts == 3
        keeper.cancel()
    asyncio.run(run())


def test_he_finishes_his_story_before_the_news_and_does_not_wait_for_his_own_motors(monkeypatch):
    async def run():
        hub = _voice_hub(monkeypatch)
        t0 = time.monotonic()
        hub.audio.speaker.until = t0 + 0.6
        assert await hub.pause(0.2) and time.monotonic() - t0 > 0.6
        t0 = time.monotonic()
        hub.audio.speaker.until = t0 + 5
        assert not await hub.pause(unless=lambda: time.monotonic() > t0 + 0.1) and time.monotonic() - t0 < 0.5
        hub.audio.speaker.until = 0.0
        hub.engine.hearing.segment = Segment(t0)
        assert hub.talks() and not await hub.pause(0.2)  # somebody talks on and on
        hub.still.busy = True
        assert not hub.talks() and await hub.pause(0.2)  # or is it his motors?
        hub.live.own_words = lambda *_: False
        hub.reads("And what is", paused=False)
        assert hub.talks()  # it is somebody
        hub.reads("And what is that?", paused=True)
        assert not hub.talks()
    asyncio.run(run())


def test_background_talk_is_habituated_and_does_not_keep_waking_the_voice(monkeypatch):
    async def run():
        hub = _voice_hub(monkeypatch)
        fake = hub.live
        eng = hub.engine
        for _ in range(100):
            hub._hear(_chunk(300))
        for _ in range(20):  # a TV starts talking: the first onset wakes the voice
            hub._hear(_chunk(3000))
        for _ in range(40):
            hub._hear(_chunk(300))
        await asyncio.sleep(0.05)
        assert fake.starts == 1
        v = eng.on_utterance("and in tonight's weather the storm moves east across the region with heavy rain "
                             "expected through the weekend and into early next week for most of the coastal areas "
                             "so keep your umbrellas handy", "mic")
        assert v.addressed == "no" and eng.hearing.ambient_db is not None
        await hub.sleep_voice("test")
        eng.social = type(eng.social)()  # nobody engaged with Tony
        for _ in range(20):  # the TV again, as loud as before: ignored
            hub._hear(_chunk(3000))
        for _ in range(40):
            hub._hear(_chunk(300))
        await asyncio.sleep(0.05)
        assert fake.starts == 1
        for _ in range(20):  # someone close by, much louder than the TV: wakes it
            hub._hear(_chunk(12000))
        await asyncio.sleep(0.05)
        assert fake.starts == 2
    asyncio.run(run())


def test_stop_words_tolerate_fillers_and_punctuation():
    for text in ("Stop.", "Hey, Tony. Stop.", "OK Tony stop", "Whoa, whoa, stop!", "tony, freeze", "No, stop it"):
        assert STOP_WORDS.match(text), text
    for text in ("don't stop", "Tony, walk until I say stop", "stopwatch"):
        assert not STOP_WORDS.match(text), text


def test_the_latch_lifts_only_when_the_owner_talks_to_tony_again(monkeypatch):
    async def run():
        hub = _voice_hub(monkeypatch)
        unlatched = []
        hub.unlatch = unlatched.append
        hub.still.latched = True
        hub.engine.on_utterance("please stop that", "mic")  # a stop word: still latched
        hub.engine.on_utterance("the weather is nice today", "mic")  # not for Tony
        hub.engine.on_utterance("Tony, walk forward", "mic", replayed_stop=True)  # the replay around the stop
        hub.engine.on_utterance("Tony, walk forward", "phone_mic")  # the phone's ears never unlatch
        assert unlatched == []
        hub.engine.on_utterance("Tony, walk forward", "mic")
        assert len(unlatched) == 1
    asyncio.run(run())


def test_someone_talking_while_a_session_starts_holds_the_mic(monkeypatch):
    async def run():
        hub = _voice_hub(monkeypatch)
        gate = asyncio.Event()
        fake = hub.live

        async def slow_start():
            fake.starts += 1
            await gate.wait()
            fake.on = True
        fake.start_voice = slow_start
        hub.audio.ring.append(_chunk(5000))
        t = asyncio.create_task(hub.wake("typed request", hold=False))
        await asyncio.sleep(0.01)
        assert hub.voice == "starting" and hub.audio.hold is None
        hub.wake_voice("someone started talking")  # "Tony, also wave" while it starts
        assert hub.audio.hold is not None and fake.activity and fake.starts == 1
        gate.set()
        assert await t and hub.audio.hold_released  # replayed into the session
    asyncio.run(run())


def test_words_for_a_voice_that_has_to_come_first(monkeypatch):
    """GPT-Live only speaks in a conversation: one is started for a result; when none comes, Piper says it."""
    async def run():
        hub = _voice_hub(monkeypatch)
        assert await hub.say_when_up("Task done.")
        assert hub.live.spoken == ["Task done."] and hub.live.starts == 1
        assert await hub.say_when_up("Another one.")  # it is still there
        assert hub.live.spoken[1:] == ["Another one."] and hub.live.starts == 1
        await hub.sleep_voice("test")
        hub.live.fail = 1
        await hub.say_when_up("Second task done.")
        assert "Second task done." in hub.said and hub.voice == "off"
    asyncio.run(run())


def test_speech_without_a_session_waits_for_one(mk):
    brain = mk()
    del brain.say, brain.speak  # the real ones

    async def go():
        assert await brain.say("Hello.") is True
        brain.speak("Me again.")
        await asyncio.sleep(0.01)
        assert brain.hub.when_up == ["Hello.", "Me again."]
    asyncio.run(go())


def _fallback(monkeypatch, hub):
    """local models "fallback" with fake local ears."""
    monkeypatch.setenv("TONYPI_LOCAL_MODELS", "fallback")

    async def start_local():
        hub.listener = object()
    hub.start_local = start_local


def test_failed_reconnects_are_retried_then_the_local_ears_take_over(monkeypatch):
    async def run():
        hub = _voice_hub(monkeypatch)
        _fallback(monkeypatch, hub)
        fake = hub.live
        assert await hub.wake("service start", hold=False)
        keeper = asyncio.create_task(hub.keep_voice())
        fake.is_busy, fake.fail = True, 1
        fake.on = False  # dropped mid-work; the first reconnect fails, the retry (after backoff) works
        await asyncio.sleep(1.3)
        assert hub.voice == "off" and hub.wake_failures == 1
        hub.next_retry_t = 0.0
        await asyncio.sleep(1.2)
        assert hub.voice == "on" and hub.wake_failures == 0
        fake.fail = 2  # GPT-Live is down: after two failed starts the local ears stand in, the brain stays
        fake.on = False
        await asyncio.sleep(1.2)
        hub.next_retry_t = 0.0
        await asyncio.sleep(1.2)
        assert hub.mode == "local" and any("own ears" in t for t in hub.said)
        hub.next_retry_t = 0.0  # the retry brings GPT-Live back
        await asyncio.sleep(1.3)
        assert hub.mode == "live" and hub.voice == "on"
        keeper.cancel()
    asyncio.run(run())


def test_speech_that_leads_nowhere_keeps_the_voice_awake_only_for_a_while(monkeypatch):
    monkeypatch.setattr(service, "HEARD_AWAKE_S", 0.6)

    async def run():
        hub = _voice_hub(monkeypatch)
        fake = hub.live
        assert await hub.wake("service start", hold=False)
        keeper = asyncio.create_task(hub.keep_voice())

        async def tv():
            while True:
                fake.heard = time.monotonic()
                await asyncio.sleep(0.1)
        talk = asyncio.create_task(tv())
        await asyncio.sleep(0.8)
        assert hub.voice == "on"  # heard speech counts ...
        await asyncio.sleep(1.5)
        assert hub.voice == "off"  # ... for HEARD_AWAKE_S past the last real exchange
        talk.cancel()
        keeper.cancel()
    asyncio.run(run())


def test_speaking_counts_as_activity_so_a_result_is_not_cut_off(mk):
    brain, sent = mk(), []
    del brain.speak  # the real one
    brain.dc, brain.voice_closed = SimpleNamespace(readyState="open", send=sent.append), asyncio.Event()
    brain.hub.voice = "on"
    assert time.monotonic() - brain.last_activity() > 1000
    brain.speak("Background task done.")
    assert "Background task done." in sent[0]
    assert time.monotonic() - brain.last_activity() < 1


def test_when_chatgpt_shuts_him_out_he_renews_it_or_says_so_and_claude_thinks_at_once(mk, monkeypatch, tmp_path):
    login, helper, refused, says, asked = tmp_path / "auth.json", tmp_path / "renew.py", {"first"}, [], []

    def signed_in(token):
        login.write_text(json.dumps({"tokens": {"access_token": token}}))
    held = ["first"]  # what the app-server goes on with
    signed_in("first")

    def limits(_):
        if held[0] in refused:
            raise RuntimeError("failed to fetch codex rate limits: GET https://chatgpt.com/backend-api/wham/usage failed: "
                               "401 Unauthorized; body=token_expired")
        if held[0] == "away":
            raise RuntimeError("GET https://chatgpt.com/backend-api/wham/usage failed: 503 Service Unavailable")
        return {}

    def read(params):
        held[0] = live.sign_in()
        raise RuntimeError("selected workspace missing from routing discovery")
    monkeypatch.setattr(models, "codex_home", lambda: tmp_path)
    monkeypatch.setattr(live, "LOGIN_S", 0.02)
    monkeypatch.setattr(live, "RENEW", helper)
    monkeypatch.setattr(live.bus, "publish", lambda topic, data, **_: says.append((topic, data["text"])))
    helper.write_text(f"import sys\nassert sys.argv[1:] == ['--refused']\n"
                      f"open({str(login)!r}, 'w').write('{{\"tokens\": {{\"access_token\": \"second\"}}}}')\n")

    async def run():
        async def soon(what):
            async with asyncio.timeout(5):
                while not what():
                    await asyncio.sleep(0.005)
        brain = mk({"account/rateLimits/read": lambda p: asked.append(held[0]) or limits(p), "account/read": read})
        brain.login = live.sign_in()
        watching = asyncio.create_task(brain.watch_login())
        await soon(lambda: "second" in asked)  # he has renewed it, and nobody has noticed
        assert not brain.shut_out and not says and str(models.pick("deep")) == "codex:gpt-6.2-sol:low"

        refused.add("second")  # so soon he does not renew it again
        await soon(lambda: brain.shut_out)
        await brain.think("How far is the moon?")
        await soon(lambda: brain.spoken == ["Without Codex, away: How far is the moon? (deep)"])
        assert "turn/start" not in methods(brain)
        knows = partial(service.Hub.lately, SimpleNamespace(live=brain, dreamed="", news=["It rained."], rang=(0, "")))
        assert knows().startswith("It rained. ChatGPT does not accept your sign-in any more")
        n = len(asked)
        await soon(lambda: len(asked) > n + 3)
        signed_in("away")  # that says nothing
        await soon(lambda: asked[-1] == "away")
        assert brain.shut_out and [topic for topic, _ in says] == ["warn"] and "sign me in again" in says[0][1]  # once
        signed_in("third")  # his human has done it
        await soon(lambda: not brain.shut_out)
        assert knows() == "It rained." and str(models.pick("deep")) == "codex:gpt-6.2-sol:low"
        watching.cancel()
    asyncio.run(run())


def test_a_sign_in_that_chatgpt_refuses_is_renewed_once(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("share", Path(__file__).parents[1] / "tools/share_chatgpt_login.py")
    share = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(share)

    def token(n, days=8):
        claims = {"exp": time.time() + days * 86400, "n": n, "https://api.openai.com/auth": {"chatgpt_account_id": "me"}}
        return f"a.{base64.urlsafe_b64encode(json.dumps(claims).encode()).decode()}.c"
    hermes, homes, asked = tmp_path / "hermes.json", [tmp_path / "voice", tmp_path / "live"], []

    def has(tok):
        hermes.write_text(json.dumps({"credential_pool": {"openai-codex": [{"access_token": tok}]}}))

    def refresh(cmd, **_):
        asked.append(cmd[1:])
        has(token(len(asked)))
        return SimpleNamespace(returncode=0, stdout="refreshed", stderr="")
    monkeypatch.setattr(share, "HERMES", hermes)
    monkeypatch.setattr(share, "CODEX_HOMES", homes)
    monkeypatch.setattr(share.subprocess, "run", refresh)
    has(token(0))
    assert share.main() == 0 and not asked  # it is good for days
    first = share.shared()
    assert share.main(refused=True) == 0 and asked == [["auth", "refresh", "openai-codex"]]
    assert len(set(share.shared())) == 1 and share.shared() != first
    has(token("newer"))  # Hermes has renewed it by itself: that will do
    assert share.main(refused=True) == 0 and len(asked) == 1 and share.claims(share.shared()[0])["n"] == "newer"
    has(token("old", days=1))
    assert share.main() == 0 and len(asked) == 2


def test_a_hold_started_while_the_session_stops_survives(mk):
    async def run():
        brain = mk()
        a, brain._codex_session_up = brain.audio, True

        async def rpc(method, params=None, timeout=None):
            a.ring.append(_chunk(7))
            a.start_hold()  # "Tony, ..." heard during thread/realtime/stop
            return {}
        brain._rpc = rpc
        a.start_hold()
        a.release_hold()  # the old session's replay, unfinished
        await brain.stop_voice()
        assert a.hold is not None and not a.hold_released
    asyncio.run(run())


def test_pending_rpcs_fail_when_the_app_server_exits():
    async def run():
        live = codex.Codex(FakeHub())
        live.proc = type("P", (), {"stdout": _aiter([]), "stdin": type("W", (), {
            "write": lambda self, b: None, "drain": lambda self: _done()})()})()
        fut = asyncio.get_running_loop().create_future()
        live._pending[1] = fut
        await live._reader(asyncio.Queue())
        assert live.closed.is_set() and isinstance(fut.exception(), ConnectionError)
        with pytest.raises(ConnectionError):
            await live._rpc("thread/realtime/start")
    asyncio.run(run())


async def _done():
    return None


async def _aiter(items):
    for x in items:
        yield x


def test_l_answers_are_spoken_without_a_session_and_stale_delegations_are_not_answered(mk):
    brain = mk()
    brain.hub.voice = "off"
    brain.on_notification("turn/started", {"threadId": "L", "turn": {"id": "t0"}})  # Codex's own (no request)
    brain.on_notification("item/completed", {"threadId": "L", "turnId": "t0", "item": {
        "type": "agentMessage", "text": "[FINAL] Noted."}})
    assert brain.spoken == []
    brain.last_typed_t = time.monotonic()  # a typed request's turn: its answer is said
    brain.on_notification("turn/started", {"threadId": "L", "turn": {"id": "t1"}})
    brain.on_notification("item/completed", {"threadId": "L", "turnId": "t1", "item": {
        "type": "agentMessage", "text": "[FINAL] My battery is fine."}})
    brain.on_notification("item/completed", {"threadId": "L", "turnId": "t1", "item": {
        "type": "agentMessage", "text": "[COMMENTARY] Checking."}})
    assert brain.spoken == ["My battery is fine."]
    brain.dc, brain.voice_closed, brain.voice_gen = SimpleNamespace(readyState="open"), asyncio.Event(), 3
    brain.bridged["t2"] = ("item-old", 2)  # from a session that has gone
    brain.on_notification("item/completed", {"threadId": "L", "turnId": "t2", "item": {
        "type": "agentMessage", "text": "[FINAL] Done."}})
    assert brain.spoken[-1] == "Done."
    brain.on_notification("item/completed", {"threadId": "L", "turnId": "t3", "item": {
        "type": "agentMessage", "text": "[FINAL] Codex says this one itself."}})
    assert brain.spoken[-1] == "Done."  # the session is up and the turn isn't bridged: Codex speaks it


def test_watchdog_reruns_only_the_stuck_turns_own_request(mk):
    brain = mk()

    async def go():
        brain.l_turn, brain.l_turn_started, brain.l_last_item = "t1", time.monotonic() - 40, 0
        brain.last_delegation, brain.last_delegation_t = ("old", "walk forward"), time.monotonic() - 600
        await brain._watch_once()
        assert methods(brain) == ["turn/interrupt"]
        brain.calls.clear()
        brain.l_turn, brain.l_turn_started = "t2", time.monotonic() - 40
        brain.last_delegation, brain.last_delegation_t = ("new", "wave"), brain.l_turn_started + 0.5
        await brain._watch_once()
        assert methods(brain) == ["turn/interrupt", "turn/start"]
    asyncio.run(go())


@pytest.mark.parametrize("trouble", ["no turn", "the turn fails", "the turn is stuck"])
def test_when_codex_cannot_think_the_next_mind_answers(mk, trouble):
    def limit(params):
        raise RuntimeError("turn/start: usage limit")

    async def go():
        brain = mk({"turn/start": limit} if trouble == "no turn" else None)
        assert (await brain.think("Will it rain?"))["started"]
        await asyncio.sleep(0.01)
        if trouble != "no turn":
            (turn, task), = brain.asked.items()
            assert task == "Will it rain?" and not brain.spoken
            brain.on_notification("turn/started", {"threadId": "L", "turn": {"id": turn}})
        if trouble == "the turn fails":
            brain.on_notification("turn/completed", {"threadId": "L", "turn": {
                "id": turn, "status": "failed", "error": {"message": "You have hit your usage limit."}}})
        if trouble == "the turn is stuck":
            brain.l_turn_started = time.monotonic() - live.STUCK_S - 1
            await brain._watch_once()
        await asyncio.sleep(0.2)
        assert brain.spoken == ["Without Codex, away: Will it rain? (deep)"] and not brain.asked and not brain.l_turn
        asked = methods(brain).count("turn/start")
        await brain.think("And tomorrow?")  # Codex rests: nobody waits for it again
        await asyncio.sleep(0.2)
        assert brain.spoken[1:] == ["Without Codex, away: And tomorrow? (deep)"]
        assert methods(brain).count("turn/start") == asked
    asyncio.run(go())


def test_an_answered_or_stopped_question_is_not_asked_again(mk):
    async def go():
        brain = mk()
        for ending in ("completed", "interrupted"):
            await brain.think("Will it rain?")
            await asyncio.sleep(0.01)
            turn, = brain.asked
            brain.on_notification("turn/started", {"threadId": "L", "turn": {"id": turn}})
            if ending == "completed":
                brain.on_notification("item/completed", {"threadId": "L", "turnId": turn, "item": {
                    "type": "agentMessage", "text": "[FINAL] No."}})
            brain.on_notification("turn/completed", {"threadId": "L", "turn": {"id": turn, "status": ending}})
        await asyncio.sleep(0.1)
        assert brain.spoken == ["No."] and not brain.asked and models.pick("deep") == live.DEEP
    asyncio.run(go())


def test_his_own_list_for_the_deep_half_needs_no_codex(mk, monkeypatch):
    monkeypatch.setenv("TONYPI_MODEL_DEEP", "claude:claude-opus-5-6:medium")
    assert live._codex_route("deep") == models.JOBS["deep"][0]  # for his workers

    async def go():
        brain = mk()
        await brain.think("Will it rain?")
        await asyncio.sleep(0.1)
        assert brain.spoken == ["Without Codex: Will it rain? (deep)"] and not brain.calls
    asyncio.run(go())


def test_without_any_deeper_mind_he_knows_it_at_once(mk, monkeypatch):
    monkeypatch.setattr(models, "pick", lambda job: None)
    brain = mk()
    assert asyncio.run(brain.think("Will it rain?"))["ok"]  # Codex is there, and may be better already
    monkeypatch.setattr(type(brain), "up", False)
    assert not asyncio.run(brain.think("Will it rain?"))["ok"] and not brain.spoken


def test_a_tool_at_work_is_not_a_stuck_turn(mk):
    async def go():
        brain = mk()
        brain.on_notification("turn/started", {"threadId": "L", "turn": {"id": "t1"}})
        for item in ({"id": "i1", "type": "reasoning"}, {"id": "i2", "type": "commandExecution"}):
            brain.on_notification("item/started", {"threadId": "L", "turnId": "t1", "item": item})
        brain.l_turn_started = brain.l_last_item = time.monotonic() - 60  # the tests are still running
        await brain._watch_once()
        assert brain.l_turn == "t1" and not brain.calls
        brain.on_notification("item/completed", {"threadId": "L", "turnId": "t1", "item": {
            "id": "i2", "type": "commandExecution"}})
        brain.l_last_item = time.monotonic() - 60  # done, and then nothing more came
        await brain._watch_once()
        assert brain.l_turn is None and methods(brain) == ["turn/interrupt"]
    asyncio.run(go())


def test_phone_mic_is_dropped_when_a_wake_word_holds_the_same_words(mk, monkeypatch):
    monkeypatch.setattr(live, "PHONE_WAIT_S", 0.01)
    brain = mk()
    brain.hub.last_wake_t = time.monotonic()
    out = asyncio.run(brain.send_text("wave", "phone_mic"))
    assert "dropped" in out and not brain.calls


def test_brain_is_busy_while_it_works(mk):
    brain = mk()
    assert not brain.busy()
    brain.l_turn = "t1"
    assert brain.busy()
    brain.l_turn = None
    brain.workers["x"] = {"status": "running"}
    assert brain.busy()
    brain.workers["x"]["status"] = "completed"
    assert not brain.busy()


def test_typed_requests_wake_the_voice_without_holding_up_the_turn(mk):
    brain = mk()
    woke = []
    gate = asyncio.Event()

    async def wake(why, hold=True):
        woke.append((why, hold))
        await gate.wait()  # a slow (or failing) start
        return True
    brain.hub.wake = wake
    brain._move_asked = lambda text: None

    async def go():
        await asyncio.wait_for(brain.send_text("what are you doing", "typed"), 1)
        await asyncio.sleep(0)
        assert woke == [("typed request", False)] and methods(brain) == ["turn/start"]
        gate.set()
    asyncio.run(go())


def test_voice_stays_awake_while_held_words_are_replayed(monkeypatch):
    monkeypatch.setattr(service, "VOICE_IDLE_S", 0.2)

    async def run():
        hub = service.Hub()
        hub.senses = True
        hub.live = fake = FakeVoiceLive(hub)
        await hub.wake("test", hold=False)
        hub.audio.start_hold()
        hub.audio.release_hold()
        hub.audio.hold.extend([_chunk(9000)] * 50)
        keeper = asyncio.create_task(hub.keep_voice())
        await asyncio.sleep(1.3)
        assert hub.voice == "on" and fake.stops == 0
        hub.audio.drop_hold()
        await asyncio.sleep(1.2)
        assert hub.voice == "off"
        keeper.cancel()
    asyncio.run(run())


def test_a_repeated_delegation_codex_already_took_is_not_bridged_again(mk):
    brain = mk()
    ensured = []
    brain._ensure_taken = lambda item_id, text, since: ensured.append(item_id) or _done()

    async def go():
        ev = lambda i: {"type": "delegation.created", "item": {"id": i, "content": [
            {"type": "input_text", "text": "Hey Tony, what time is it"}]}}
        brain.on_dc_event(ev("d1"))
        brain.codex_took = time.monotonic()  # Codex took it
        brain.on_dc_event(ev("d2"))  # GPT-Live's copy, 3 s later
        await asyncio.sleep(3.2)
        assert ensured == ["d1"]
    asyncio.run(go())


def test_the_fallback_is_announced_once_however_many_retries_fail(monkeypatch):
    async def run():
        hub = _voice_hub(monkeypatch)
        _fallback(monkeypatch, hub)
        fake = hub.live
        fake.fail = 10
        keeper = asyncio.create_task(hub.keep_voice())
        for _ in range(2):
            assert not await hub.wake("someone started talking")
        assert hub.mode == "local" and hub.local_fallback
        for _ in range(2):  # retries from keep_voice fail too
            hub.next_retry_t = 0.0
            await asyncio.sleep(1.2)
        assert sum("own ears" in t for t in hub.said) == 1 and hub.mode == "local"
        fake.fail = 0
        hub.next_retry_t = 0.0
        await asyncio.sleep(1.2)
        assert hub.mode == "live" and not hub.local_fallback
        keeper.cancel()
    asyncio.run(run())


@pytest.mark.parametrize("cable", ["", LOOSE])  # out: whoever talks to him can help
def test_a_failed_start_tells_someone_talking_that_joined_it(monkeypatch, cable):
    monkeypatch.setattr(service, "cut_off", lambda: cable)

    async def run():
        hub = _voice_hub(monkeypatch)
        fake = hub.live
        gate = asyncio.Event()

        async def failing_start():
            fake.starts += 1
            await gate.wait()
            raise ConnectionError("no session")
        fake.start_voice = failing_start
        t = asyncio.create_task(hub.wake("typed request", hold=False))
        await asyncio.sleep(0.01)
        hub.wake_voice("someone started talking")  # joins the typed request's start
        gate.set()
        assert not await t
        assert hub.said == [cable or eleven.CANNOT]
    asyncio.run(run())


def test_a_late_reply_to_a_timed_out_rpc_does_not_kill_the_reader():
    async def run():
        live = codex.Codex(FakeHub())
        lines = []
        live.proc = type("P", (), {"stdin": type("W", (), {"write": lambda self, b: lines.append(b),
                                                           "drain": lambda self: _done()})()})()
        with pytest.raises(asyncio.TimeoutError):
            await live._rpc("thread/realtime/start", timeout=0.01)
        assert not live._pending
        await live._dispatch({"id": 1, "result": {}}, asyncio.Queue())  # the late reply: ignored
        q = asyncio.Queue()
        await live._dispatch({"method": "thread/realtime/sdp", "params": {"sdp": "x"}}, q)
        assert q.get_nowait() == "x"
    asyncio.run(run())


def test_late_closed_of_a_stopped_session_does_not_close_the_next(caplog):
    async def run():
        live = codex.Codex(FakeHub())
        live._stops_pending = 1  # a stop was sent; its closed (requested) comes late, after the new start
        live.voice_closed = asyncio.Event()
        await live._dispatch({"method": "thread/realtime/closed", "params": {"reason": "requested"}}, asyncio.Queue())
        assert not live.voice_closed.is_set() and live._stops_pending == 0
        await live._dispatch({"method": "thread/realtime/closed", "params": {"reason": "transport_closed"}},
                             asyncio.Queue())
        assert live.voice_closed.is_set()
    asyncio.run(run())


def test_a_stuck_turn_from_an_older_session_is_rerun_and_its_answer_spoken(mk):
    brain = mk()

    async def go():
        brain.voice_gen = 6  # the link dropped and came back
        brain.l_turn, brain.l_turn_started, brain.l_last_item = "t1", time.monotonic() - 40, 0
        brain.last_delegation, brain.last_delegation_t = ("d5", "walk to the door"), brain.l_turn_started + 0.5
        brain.last_delegation_gen = 5
        await brain._watch_once()
        assert methods(brain) == ["turn/interrupt", "turn/start"]
        turn = next(iter(brain.bridged))
        assert brain.bridged[turn] == ("d5", 5)
        brain.on_notification("item/completed", {"threadId": "L", "turnId": turn, "item": {
            "type": "agentMessage", "text": "[FINAL] I'm at the door."}})
        assert brain.spoken == ["I'm at the door."]  # spoken as Tony, not into the dead delegation
    asyncio.run(go())


def test_a_typed_request_steering_a_running_turn_gets_its_answer_spoken(mk):
    brain = mk()
    brain.hub.voice = "off"
    brain._move_asked = lambda text: None
    brain.on_notification("turn/started", {"threadId": "L", "turn": {"id": "t0"}})  # Codex's own turn
    assert not brain.l_turn_owner
    asyncio.run(brain.send_text("what time is it", "local_asr"))
    assert methods(brain)[-1] == "turn/steer" and brain.l_turn_owner
    brain.on_notification("item/completed", {"threadId": "L", "turnId": "t0", "item": {
        "type": "agentMessage", "text": "[FINAL] It's noon."}})
    assert brain.spoken == ["It's noon."]


def test_local_models_off_never_takes_the_local_ears_or_piper(monkeypatch):
    monkeypatch.setenv("TONYPI_LOCAL_MODELS", "off")

    async def run():
        hub = _voice_hub(monkeypatch)
        loaded = []

        async def start_local():
            loaded.append(1)
        hub.start_local = start_local
        hub.live.fail = 10
        for _ in range(3):
            assert not await hub.wake("someone started talking")
        assert hub.mode == "live" and not hub.local_fallback and loaded == []
        del hub.say_local  # the real one: refuses to load Piper
        hub.piper = None
        assert await service.Hub.say_local(hub, "hello") is False and hub.piper is None
    asyncio.run(run())
