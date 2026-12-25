import pytest

from tonypi.agent.brain import STOP_RE, Plan, postprocess
from tonypi.agent.speech import command_from_words
from tonypi.tonyd.client import Refused, TonydError


def test_wake_phrase_removed():
    w = lambda s, t0=0.0: [(x, t0 + 0.3 * i) for i, x in enumerate(s.split())]
    # real case: "hey tony" heard as "eight only", spotter fired 1 s after it
    assert command_from_words(w("EIGHT ONLY NOD YOUR HEAD"), 1.4) == "nod your head"
    assert command_from_words(w("WE ATE LUNCH HAY TONY LOOK TO THE LEFT"), 2.0) == "look to the left"
    assert command_from_words(w("HAYTONY DANCE"), 0.5) == "dance"
    assert command_from_words(w("ATHONY NOD YOUR HEAD"), 0.5) == "nod your head"
    assert command_from_words(w("ATHONY"), 0.5) == ""  # paused after the wake phrase: listen again
    assert command_from_words(w("HEY DANCE FOR US"), 0.5) == "dance for us"  # "tony" not transcribed at all
    assert command_from_words(w("DANCE FOR US"), None) == "dance for us"  # second segment after a pause


def test_stop_rule():
    assert STOP_RE.match("stop")
    assert STOP_RE.match("Stop it now!")
    assert not STOP_RE.match("don't stop dancing")


def test_postprocess_dedupes_and_validates():
    p = postprocess("wave at us", Plan([("wave", 1), ("wave", 1), ("fly", 1), ("bow", 9)], "*Hi*"))
    assert p.actions == [("wave", 1), ("bow", 5)]
    assert p.say == "Hi"


def test_postprocess_adds_named_moves_and_vision():
    assert ("dance", 1) in postprocess("danced for us", Plan()).actions
    for heard in ("show me some confoo", "show me some come foo", "show me some can foo", "kung fu"):
        assert ("kung_fu", 1) in postprocess(heard, Plan()).actions
    p = postprocess("what do you see", Plan([("look_left", 1), ("look_right", 1)], "Let me look."))
    assert p.actions == [("describe_view", 1)]


def test_status_questions_use_real_sensors():
    p = postprocess("how's your battery?", Plan([], "My battery is full."))
    assert p.actions == [("report_status", 1)] and p.say == ""


def test_sleep_and_wake_words():
    assert ("sleep", 1) in postprocess("go to sleep", Plan()).actions
    assert ("sleep", 1) in postprocess("power down for a while", Plan()).actions
    assert ("get_up", 1) in postprocess("wake up", Plan()).actions
    assert ("lie_down", 1) in postprocess("lie down", Plan()).actions


class _FakeBoard:
    battery_mv = 11500

    def __init__(self): self.calls = []
    def rgb(self, pixels): self.calls.append("rgb")


class _FakeMotor:
    halted, playing = False, None

    def __init__(self, senses): self.senses, self.played, self.limp_count = senses, [], 0
    def ready(self): pass
    def halt(self, freeze=True): pass
    def limp(self): self.limp_count += 1

    def play(self, motion):
        self.played.append(motion.name)
        if motion.name == "lie_down":
            self.senses.lie(-0.97)
        return True


def _body(lying, asleep=False):
    import tempfile
    import threading
    from pathlib import Path
    from types import SimpleNamespace

    from conftest import FakeSenses

    from tonypi.motion.library import Frame, Motion
    from tonypi.tonyd.body import Body
    from tonypi.tonyd.studio import Studio
    b = Body.__new__(Body)
    b.senses, b.board, b.cancelled, b.abort_reason = FakeSenses(), _FakeBoard(), threading.Event(), None
    b._tripping, b._guard, b._everyday, b.asleep = threading.Lock(), None, False, asleep
    b.motor = _FakeMotor(b.senses)
    b.notify, b.job = lambda topic, **data: None, 0
    if lying:
        b.senses.lie(-0.97)
    b.studio = Studio(Path(tempfile.mkdtemp()))
    b.studio.skills = lambda: {"wave": {"motions": ["wave"]}}
    # Routing tests need named synthetic data, never the owner's factory recordings.
    b.studio.load_motion = lambda name: Motion(name, [Frame(20, {1: 510})])
    b.book = SimpleNamespace(resolve=lambda name, count=1: [Motion(name, [Frame(20, {1: 510})])] * count,
                             ends=lambda name: "lying" if name == "lie_down" else "standing",
                             is_way_down=lambda name: name == "lie_down",
                             near_the_floor=lambda name: name == "lie_down", degrees=lambda raw: b.senses.joints)
    return b


def test_sleep_and_wake():
    body = _body(lying=True)
    assert body.run("sleep", 1, lambda s: None) and body.asleep
    assert body.motor.limp_count == 1 and body.board.calls == ["rgb"]
    assert body.run("wave", 1, lambda s: None) and not body.asleep
    assert body.motor.played == ["wave"]  # tonyd doesn't get up by itself: falls and sleep are the brain's call


def test_voice_agent_moves_the_everyday_way():
    """With the moves of the library; tonyd gets him up first and after a fall. Only going to sleep is its own thing."""
    import threading
    from types import SimpleNamespace

    from tonypi.agent.body_link import BodyLink

    asked, said = [], []
    link = BodyLink.__new__(BodyLink)
    link.cancelled, link.tonyd = threading.Event(), SimpleNamespace(
        act=lambda move, count: asked.append((move, count)) or {"state": "done"},  # a look says no more than that
        run=lambda skill: asked.append(skill) or {"state": "failed", "error": "hot", "said": ["My knee is too hot."]})
    assert link.run("wave", 2, said.append) and not link.run("sleep", 1, said.append)
    assert asked == [("wave", 2), "sleep"] and said == ["My knee is too hot."]


@pytest.mark.parametrize("error, says", [(Refused("that is too far for my cables"), "That is too far for my cables"),
                                         (TonydError("connection to tonyd lost"), "I can't reach my body right now.")])
def test_voice_agent_says_why_he_does_not_move(error, says):
    import threading
    from types import SimpleNamespace

    from tonypi.agent.body_link import BodyLink

    def act(move, count):
        raise error

    link, said = BodyLink.__new__(BodyLink), []
    link.cancelled, link.tonyd = threading.Event(), SimpleNamespace(act=act)
    assert not link.run("walk_forward", 5, said.append) and said == [says]


def test_sleep_relaxes_even_if_lying_down_fails():
    body = _body(lying=False)
    body.motor.play = lambda motion: body.cancelled.set()  # "stop" during lie_down
    assert not body.run("sleep", 1, lambda s: None) and not body.asleep
    assert body.motor.limp_count == 1


def test_thermal_stop_relaxes_instead_of_standing():
    body = _body(lying=False)

    def heats_up(motion):
        body.senses.temp[1] = 84
        body._check()  # the next IMU sample
        return False

    body.motor.play, said = heats_up, []
    assert not body.run("wave", 1, said.append)
    assert body.motor.limp_count == 1 and "motors off" in said[0]


def test_settling_is_standing_but_never_getting_up():
    for lying, played in ((True, []), (False, ["ready"])):
        body = _body(lying)
        assert body.run("settle", 1, lambda s: None) and body.motor.played == played


def test_lfm_second_pass(monkeypatch):
    import io, json
    import numpy as np
    from tonypi.agent import speech

    def fake_urlopen(reply):
        class R(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): pass
        return lambda req, timeout=0: R(json.dumps({"choices": [{"message": {"content": reply}}]}).encode())

    audio = np.zeros(16000, np.float32)
    monkeypatch.setattr(speech.urllib.request, "urlopen", fake_urlopen("We ate. Hey Tony, show me some kung fu."))
    assert speech.lfm_transcribe(audio, "show me some confoo", True) == "show me some kung fu"
    monkeypatch.setattr(speech.urllib.request, "urlopen", fake_urlopen("Dance for us."))
    assert speech.lfm_transcribe(audio, "dense for us", False) == "Dance for us"   # second segment: no wake phrase
    assert speech.lfm_transcribe(audio, "dense for us", True) == "dense for us"    # wake phrase missing: fallback
    monkeypatch.setattr(speech.urllib.request, "urlopen", fake_urlopen("Hey Tony, dance for us."))
    assert speech.lfm_transcribe(audio, "dance for us", False) == "dance for us"   # wake phrase in the follow-up window

    def down(req, timeout=0):
        raise OSError("connection refused")
    monkeypatch.setattr(speech.urllib.request, "urlopen", down)
    assert speech.lfm_transcribe(audio, "wave", True) == "wave"


def _sse(text):
    import io, json
    chunks = [text[i:i + 7] for i in range(0, len(text), 7)]
    lines = [("data: " + json.dumps({"choices": [{"delta": {"content": c}}]}) + "\n").encode() for c in chunks]

    class R(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): pass
    return lambda req, timeout=0: R(b"".join(lines) + b"data: [DONE]\n")


def test_plan_stream_hands_out_moves_early(monkeypatch):
    from tonypi.agent import brain
    raw = '{"actions":[{"action":"kung_fu","count":1},{"action":"kung_fu","count":1},{"action":"bow","count":1}],"say":"Hi"}'
    monkeypatch.setattr(brain.urllib.request, "urlopen", _sse(raw))
    got = []
    p = brain.Brain().plan_stream("show me kung fu then bow", on_action=lambda n, c: got.append(n))
    assert got == ["kung_fu", "bow"]                       # repeat dropped, both handed out while streaming
    assert p.actions == [("kung_fu", 1), ("bow", 1)] and p.early == 2 and p.say == "Hi"


def test_plan_stream_vision_rule_overrides_looks(monkeypatch):
    from tonypi.agent import brain
    monkeypatch.setattr(brain.urllib.request, "urlopen", _sse('{"actions":[{"action":"look_left","count":1}],"say":"x"}'))
    got = []
    p = brain.Brain().plan_stream("what do you see?", on_action=lambda n, c: got.append(n))
    assert got == [] and p.actions == [("describe_view", 1)]


def test_execute_runs_moves_one_at_a_time_in_order():
    import queue, threading, time
    from tonypi.agent.brain import Plan
    from tonypi.agent.daemon import Agent

    log, running = [], []

    class Body:
        cancelled = threading.Event()
        def run(self, name, count, say):
            assert not running, "two moves at once"
            running.append(name); time.sleep(0.05); running.pop(); log.append(name)
            return True

    class Brain:
        def plan_stream(self, text, audio, on_action):
            on_action("wave", 1); time.sleep(0.02); on_action("bow", 1)
            p = Plan([("wave", 1), ("bow", 1), ("nod", 1)], "hello"); p.early = 2
            return p

    class Speaker:
        def say(self, s): log.append("say:" + s)

    a = Agent.__new__(Agent)
    a.body, a.brain, a.speaker, a.emit = Body(), Brain(), Speaker(), lambda *x, **k: None
    a._execute(1, "wave then bow")
    assert [x for x in log if not x.startswith("say")] == ["wave", "bow", "nod"]
    assert "say:hello" in log


def test_agent_ignores_commands_while_the_robot_lock_is_held(tmp_path, monkeypatch):
    import fcntl
    from tonypi.agent import daemon

    lock = tmp_path / "robot.lock"
    monkeypatch.setattr(daemon, "ROBOT_LOCK", str(lock))
    assert not daemon.robot_reserved()
    with open(lock, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert daemon.robot_reserved()
    assert not daemon.robot_reserved()


def test_switch_names_map_to_live_or_local_only():
    from tonypi.switch import parse_switch

    assert parse_switch("Tony, switch to local") == "local"
    assert parse_switch("switch back to default") == "local"
    assert parse_switch("which to alive") == "live"  # ASR mangles both words
    assert parse_switch("switch to our own") == "live"  # retired harness names mean live now
    assert parse_switch("use the codex brain") == "live"
    assert parse_switch("switch to Hermes") is None and parse_switch("switch to pi") is None
    assert parse_switch("walk to the chair") is None and parse_switch("switch off the light") is None


def test_agent_switch_to_live_starts_the_voice_and_local_only_acks(monkeypatch):
    import itertools
    from tonypi import switch
    from tonypi.agent import daemon

    started, said = [], []
    monkeypatch.setattr(switch.subprocess, "Popen", lambda cmd: started.append(cmd))
    monkeypatch.setattr(daemon, "request_switch", switch.request_switch)
    a = daemon.Agent.__new__(daemon.Agent)
    a.ids, a.debug, a.emit = itertools.count(1), False, lambda *x, **k: None
    a.speaker = type("S", (), {"say": lambda self, s: said.append(s)})()
    a.submit("switch to local", "text")
    a.submit("switch to live", "text")
    assert started == [["sudo", "systemctl", "start", "--no-block", "tonypi-voice.service"]]
    assert said == ["I'm already the local agent.", "Switching to live mode."]
