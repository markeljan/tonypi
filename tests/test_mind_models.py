"""Model routing (src/tonypi/mind/models.py) with stand-ins for the Claude and Codex command line tools."""

import asyncio
import json
import os
import signal
import stat
import sys
from types import SimpleNamespace

import pytest

from tonypi.mind import models

SCHEMA = {"type": "object", "properties": {"fell": {"type": "boolean"}}, "required": ["fell"],
          "additionalProperties": False}
PNG = b"\x89PNG....."
FAKE_CLAUDE = """
import json, os, sys
a = sys.argv[1:]
got = json.loads(sys.stdin.readline())
json.dump({"args": a, "content": got["message"]["content"], "key": os.environ.get("ANTHROPIC_API_KEY"),
           "cwd": os.getcwd()}, open(LOG, "w"))
print(json.dumps({"type": "system", "subtype": "init"}))
if os.path.exists(LOG + ".down"):
    print(json.dumps({"type": "result", "subtype": "success", "is_error": True, "result": "Not logged in"}))
    sys.exit(1)
r = {"type": "result", "subtype": "success", "is_error": False, "result": "No. "}
if "--json-schema" in a:
    r["structured_output"] = {"fell": False}
print(json.dumps(r))
"""
FAKE_CODEX = """
import json, os, sys
a = sys.argv[1:]
KNOWN = '''exec -c --config --enable --disable --strict-config -i --image -m --model -p --profile -s --sandbox -C --cd --add-dir
--skip-git-repo-check --ephemeral --ignore-user-config --ignore-rules --output-schema --color --json -o --output-last-message -'''
if strange := [x for x in a if x.startswith("-") and x not in KNOWN.split()]:  # as version 0.166.0 does, which the robot has
    sys.exit(f"error: unexpected argument '{strange[0]}' found")
out = a[a.index("--output-last-message") + 1]
json.dump({"args": a, "stdin": sys.stdin.read(), "key": os.environ.get("OPENAI_API_KEY"),
           "home": os.environ["CODEX_HOME"], "schema": "--output-schema" in a and json.load(open(a[a.index("--output-schema") + 1])),
           "images": [open(a[i + 1], "rb").read().decode("latin1") for i, x in enumerate(a) if x == "--image"]}, open(LOG, "w"))
open(out, "w").write('{"fell": true}' if "--output-schema" in a else "Yes.")
print("tokens used")
"""


@pytest.fixture
def tools(tmp_path, monkeypatch):
    """A PATH with fake `claude` and `codex`, both signed in, and API keys that must not leak into them."""
    bindir, home = tmp_path / "bin", tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    (home / ".claude/.credentials.json").write_text("{}")
    (home / "codex").mkdir()
    (home / "codex/auth.json").write_text("{}")
    bindir.mkdir()
    for name, code in (("claude", FAKE_CLAUDE), ("codex", FAKE_CODEX)):
        p = bindir / name
        p.write_text(f"#!{sys.executable}\nLOG = {str(tmp_path / name)!r}\n{code}")
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(models, "CODEX_HOME", home / "codex")
    monkeypatch.setattr(models, "health", models._Health())
    for k in ("GEMINI_API_KEY", "ELEVENLABS_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "made-up")
    monkeypatch.setenv("OPENAI_API_KEY", "made-up")
    return lambda name: json.loads((tmp_path / name).read_text())


def test_claude_on_the_subscription(tools):
    assert models.ask("Did he fall?", images=[PNG], schema=SCHEMA, job="judge", system="You watch a robot.") == {"fell": False}
    ran = tools("claude")
    assert ran["key"] is None  # the plan pays, not the key
    assert [c["type"] for c in ran["content"]] == ["image", "text"] and ran["content"][1]["text"] == "Did he fall?"
    assert ran["content"][0]["source"]["media_type"] == "image/png"
    a = ran["args"]
    assert a[a.index("--model") + 1] == "claude-opus-5-6" and a[a.index("--tools") + 1] == ""
    assert a[a.index("--system-prompt") + 1] == "You watch a robot."
    assert models.ask("Did he fall?") == "No."


OPEN_CLAUDE = """
import json, os, sys
print(json.dumps({"type": "system", "subtype": "init", "args": sys.argv[1:]}), flush=True)
for n, line in enumerate(sys.stdin, 1):
    text = json.loads(line)["message"]["content"][-1]["text"]
    if text == "leave":
        sys.exit()
    print(json.dumps({"type": "assistant"}), flush=True)
    print(json.dumps({"type": "result", "subtype": "success", "is_error": text == "fail", "result":
                      f"{n} {text} {os.environ.get('ANTHROPIC_API_KEY')} {os.getcwd()} "}), flush=True)
"""


def test_a_claude_that_stays_open_answers_one_question_after_the_other(tools, tmp_path):
    p = tmp_path / "bin/claude"
    p.write_text(f"#!{sys.executable}\n{OPEN_CLAUDE}")

    async def run():
        r = models.pick("ask")
        one, two = models.Open(r, "You judge."), models.Open(r, "You judge.")
        await one.start()
        await two.start()
        where = os.path.realpath(one.dir.name)
        assert await one.ask("first", 5) == f"1 first None {where}"  # the plan pays, not the key
        assert await one.ask("second", 5) == f"2 second None {where}" and one.asked == 2
        with pytest.raises(RuntimeError, match="3 fail"):
            await one.ask("fail", 5)
        with pytest.raises(RuntimeError, match="without a result"):
            await two.ask("leave", 5)
        one.close(), two.close()
        assert await one.p.wait() == -signal.SIGTERM and await two.p.wait() == 0
        assert not os.path.exists(where)
    asyncio.run(run())


def test_a_job_can_be_left_undone(monkeypatch):
    assert [str(r) for r in models.JOBS["whom"]] == ["claude:claude-opus-5-6:low"]
    monkeypatch.setenv("TONYPI_MODEL_WHOM", "none")
    assert models.routes("whom") == [] and models.pick("whom") is None


def test_it_may_look_things_up(tools, monkeypatch):
    monkeypatch.setenv("TONYPI_MODEL_DEEP", "claude:claude-opus-5-6:medium")
    models.ask("Will it rain tomorrow?", job="deep", tools=True)
    a = tools("claude")["args"]
    said = {flag: a[a.index(flag) + 1] for flag in ("--tools", "--mcp-config", "--allowedTools", "--disallowedTools")}
    assert said["--tools"] == "WebSearch,WebFetch"  # no shell and no files
    assert json.loads(said["--mcp-config"])["mcpServers"]["tonypi"] == {"type": "http", "url": "http://127.0.0.1:8765/mcp"}
    assert said["--allowedTools"] == "WebSearch,WebFetch,mcp__tonypi,mcp__phone" and "mcp__tonypi__say" in said["--disallowedTools"]
    assert "--strict-mcp-config" in a
    monkeypatch.setenv("TONYPI_MODEL_DEEP", "codex:gpt-6.2-sol:low")
    models.ask("Will it rain tomorrow?", job="deep", tools=True)
    assert 'web_search="live"' in tools("codex")["args"]
    models.ask("Did he fall?", job="deep")
    assert 'web_search="disabled"' in tools("codex")["args"]


def test_the_claude_code_inside_the_agent_sdk_will_do(tools, tmp_path, monkeypatch):
    monkeypatch.setattr(models, "find_spec", lambda name: SimpleNamespace(origin=str(tmp_path / "sdk/__init__.py")))
    (tmp_path / "sdk/_bundled").mkdir(parents=True)
    (tmp_path / "bin/claude").rename(tmp_path / "sdk/_bundled/claude")
    assert models.binary("claude") == str(tmp_path / "sdk/_bundled/claude")
    assert models.ask("Did he fall?") == "No."


def test_the_next_route_answers_when_one_is_down(tools, tmp_path):
    (tmp_path / "claude.down").touch()
    assert models.ask("Did he fall?", images=[b"\xff\xd8jpeg"], schema=SCHEMA, job="judge") == {"fell": True}
    ran = tools("codex")
    assert ran["key"] is None and ran["home"].endswith("codex") and ran["schema"] == SCHEMA
    assert ran["stdin"].endswith("Did he fall?") and ran["images"] == ["\xff\xd8jpeg"]
    assert {"read-only", "--ignore-user-config", "features.multi_agent=false"} <= set(ran["args"])
    # claude rests now: it is not tried again until its pause is over
    (tmp_path / "claude").unlink()
    models.ask("And now?", job="judge")
    assert not (tmp_path / "claude").exists()
    r = next(x for x in models.status() if x["job"] == "judge")["routes"]
    assert "Not logged in" in r[0]["resting"] and r[1]["seconds"] >= 0 and r[2]["missing"] == "no GEMINI_API_KEY"


def test_everything_down_says_why(tools, monkeypatch):
    monkeypatch.setenv("TONYPI_MODEL_NOTE", "gemini:gemini-helium, eleven:agent")
    with pytest.raises(models.NoModel, match="no GEMINI_API_KEY.*no ELEVENLABS_API_KEY"):
        models.ask("hello", job="note")


def test_an_owner_can_choose_the_model(tools, monkeypatch):
    monkeypatch.setenv("TONYPI_MODEL_LOOK", "codex:gpt-6.2-sol:medium")
    assert models.pick("look") == models.Route("codex", "gpt-6.2-sol", "medium")
    assert models.ask("What is there?", job="look") == "Yes."
    assert 'model_reasoning_effort="medium"' in tools("codex")["args"]


def test_a_route_reads_back_as_it_was_written(monkeypatch):
    for text in ("codex:gpt-live-1.2", "eleven:gpt-6-sol:none:fast", "eleven:gemini-helium::fast"):
        monkeypatch.setenv("TONYPI_MODEL_VOICE", text)
        assert [str(r) for r in models.routes("voice")] == [text]
    assert models.routes("voice")[0].tier == "fast"


def test_with_a_voice_of_his_own_nobody_else_speaks_for_him(tools, monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "x")
    assert len(models.routes("voice")) > 1 and {r.via for r in models.routes("voice")} == {"eleven"}
    monkeypatch.setenv("TONYPI_MODEL_VOICE", "codex:gpt-live-1.2")  # unless his owner says so
    assert [r.via for r in models.routes("voice")] == ["codex"]


def test_pick_skips_what_is_missing(tools):
    assert models.pick("voice").via == "codex"  # no ElevenLabs key in this test
    models.health.failed(models.Route("codex", "gpt-live-1.2"), "no network")
    assert models.pick("voice") is None


def test_every_job_has_a_subscription_or_needs_a_key():
    for job, routes in models.JOBS.items():
        assert routes and all(r.via in ("claude", "codex", "gemini", "anthropic", "eleven") for r in routes)
        vias = [r.via for r in routes]
        if "anthropic" in vias:
            assert vias.index("anthropic") == len(vias) - 1  # the paid key is the last way out
