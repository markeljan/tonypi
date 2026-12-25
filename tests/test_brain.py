"""The goal ledger and the `tony` CLI, on a temporary brain and live dir (no robot, no voice, no model)."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tonypi.brain import cli, store
from tonypi.mind.memory import memory


@pytest.fixture(autouse=True)
def brain(tmp_path, monkeypatch):
    monkeypatch.setenv("TONYPI_BRAIN_DIR", str(tmp_path / "brain"))
    monkeypatch.setenv("TONYPI_LIVE_DIR", str(tmp_path / "live"))
    (tmp_path / "live").mkdir()
    return tmp_path / "brain"


def did() -> list[str]:
    return [f"[{e['kind']}] {e['text']}" for e in memory().events()]


def python(*args: str, **env: str) -> str:
    """Python in a process of its own that knows nothing of these tests' folders."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("TONYPI_")} | env
    return subprocess.run([sys.executable, *args], env=env, capture_output=True, text=True, check=True, timeout=60).stdout


def test_a_tony_with_a_folder_of_his_own_has_a_memory_of_his_own(tmp_path):
    show = "import tonypi.brain as b; print(b.root(), b.live_dir(), b.JOBS_LOG, b.LEARN_DIR, sep='\\n')"
    real, own = tmp_path / ".local/share/tonypi", tmp_path / "simulated"
    names = ("brain", "live", "jobs.jsonl", "brain/learning")
    assert python("-c", show, HOME=str(tmp_path)).split() == [str(real / n) for n in names]
    assert python("-c", show, HOME=str(tmp_path), TONYPI_USER_DIR=str(own)).split() == [str(own / n) for n in names]
    assert python("-c", show, TONYPI_USER_DIR=str(own), TONYPI_BRAIN_DIR="/b", TONYPI_LIVE_DIR="/l",
               TONYPI_JOBS_LOG="/j").split() == ["/b", "/l", "/j", "/b/learning"]


def test_the_watch_tool_shows_what_goes_into_his_memory(brain, tmp_path):
    memory().event("heard", "Wave at me.", t=time.time() - 30)
    memory().event("did", "wave: done")
    memory().event("heard", "An hour ago.", t=time.time() - 3600)
    lines = python(str(Path(__file__).parents[1] / "tools/watch.py"), "--once", "--no-color", HOME=str(tmp_path),
                TONYPI_BRAIN_DIR=str(brain)).splitlines()
    assert [line.split(maxsplit=3)[1:] for line in lines] == [["memory", "heard", "Wave at me."],
                                                              ["memory", "did", "wave: done"]]


def test_ensure_seeds(brain):
    store.ensure()
    for name in ("goals.json", "inbox.md", "autonomy.json", "curriculum.json", "learning"):
        assert (brain / name).exists(), name
    goals = store.list_goals()
    assert [g["id"] for g in goals] == ["g1", "g2", "g3", "g4", "g5", "g6"]
    assert all(g["origin"] == "owner" and g["state"] == "active" for g in goals)
    assert goals[0]["needs_body"] and not goals[5]["needs_body"]
    assert json.loads((brain / "goals.json").read_text())["next"] == 7
    assert store.curriculum()[0]["id"] == "joint_map"


def test_goals_lifecycle(brain):
    gid = store.add_goal("Balance on one leg", why="fun", success="3 s hold", needs_body=True)
    assert gid == "g7" and store.get_goal(gid)["state"] == "proposed"
    assert store.add_goal("balance on ONE leg") == gid  # open duplicate by title
    store.note_goal(gid, "first try fell at 1.2 s")
    for i in range(12):
        store.note_goal(gid, f"n{i}")
    g = store.get_goal(gid)
    assert len(g["notes"]) == store.NOTES_MAX and g["notes"][-1]["text"] == "n11" and g["last_worked"]
    g = store.update_goal(gid, state="blocked", blocked_on="no phone", evidence="ep-1")
    assert g["state"] == "blocked" and g["evidence"] == ["ep-1"]
    with pytest.raises(ValueError):
        store.update_goal(gid, colour="red")
    with pytest.raises(ValueError):
        store.update_goal(gid, state="finished")
    with pytest.raises(KeyError):
        store.update_goal("g99", state="done")
    assert any("[goal] g7 proposed -> blocked: no phone" in x for x in did())
    # closing a goal with a rung marks the curriculum rung done
    store.update_goal("g1", state="done")
    assert store.curriculum()[0]["done"] and store.get_goal("g1")["closed"]


def test_next_goal_order(brain):
    assert store.next_goal(True)["id"] == "g1"
    assert store.next_goal(False)["id"] == "g6"  # the only non-body owner goal
    for i in range(1, 7):
        store.update_goal(f"g{i}", state="paused")
    assert store.next_goal(True) is None
    p = store.add_goal("proposed thing", priority=1)
    a = store.add_goal("active self thing", priority=4, state="active")
    assert store.next_goal(True)["id"] == a
    assert store.next_goal(True, exclude=[a])["id"] == p
    store.update_goal("g4", state="active")
    assert store.next_goal(True)["id"] == "g4"
    assert store.next_goal(False)["id"] == a


def test_next_rung_respects_prereqs_and_open_goals(brain):
    assert store.next_rung(True) is None  # joint_map taken by g1, everything else needs it
    store.update_goal("g1", state="done")
    assert store.next_rung(True)["id"] == "weight_shift"
    assert store.next_rung(False) is None


def test_inbox_and_autonomy_state(brain):
    assert store.inbox_add("I learned to wave") == 1
    assert store.inbox_add("I learned to wave") == 1
    assert store.inbox_add("battery was low") == 2
    assert store.inbox_take() == ["I learned to wave", "battery was low"]
    assert store.inbox_take() == []
    st = store.autonomy_state()
    assert st["paused_until"] == 0 and st["day"] == time.strftime("%Y-%m-%d")
    store.set_autonomy(tokens_today=500, day="2000-01-01")
    assert store.autonomy_state()["tokens_today"] == 0  # new day
    store.set_autonomy(tokens_today=500)
    assert store.autonomy_state()["tokens_today"] == 500


def test_memory_snapshot(brain):
    store.inbox_add("tell them")
    memory().note("Their name is Ada.", weight=5)
    memory().event("heard", "wave please")
    snap = store.memory_snapshot()
    assert "Their name is Ada." in snap and "human: wave please" in snap
    assert "## Goals" in snap and "g1 [active owner p1 body]" in snap and "Inbox: 1 thing" in snap
    for i in range(200):
        memory().note(f"Fact number {i} about something entirely different{i}.")
    small = store.memory_snapshot(3000)
    assert len(small) <= 3200 and "## Goals" in small and "Their name is Ada." in small


def test_journal_is_an_event(brain):
    store.journal("fall", "fell\nforward  during walk")
    assert did()[-1] == "[fall] fell forward during walk"


def run(capsys, *argv):
    rc = cli.main(list(argv))
    return rc, capsys.readouterr().out.strip()


def test_cli(brain, capsys):
    rc, out = run(capsys, "goal", "add", "Find", "the", "red", "ball", "--body", "--success", "ball in view")
    assert rc == 0 and out == "g7"
    rc, out = run(capsys, "goal", "list")
    assert "g7 [proposed self p3 body] Find the red ball" in out
    assert run(capsys, "goal", "note", "g7", "looked", "left")[0] == 0
    rc, out = run(capsys, "goal", "update", "g7", "--next-step", "look right", "--priority", "1", "--no-body")
    assert "p1" in out and "next: look right" in out
    rc, out = run(capsys, "goal", "show", "g7", "--json")
    g = json.loads(out)
    assert g["notes"][0]["text"] == "looked left" and g["needs_body"] is False
    rc, out = run(capsys, "goal", "block", "g7", "phone", "offline")
    assert "blocked on: phone offline" in out
    assert run(capsys, "goal", "done", "g7", "seen", "at", "3", "m")[0] == 0
    assert store.get_goal("g7")["evidence"] == ["seen at 3 m"]
    assert "g7" not in run(capsys, "goal", "list")[1] and "g7" in run(capsys, "goal", "list", "--all")[1]
    assert run(capsys, "goal", "update", "g99", "--why", "x")[0] == 1
    assert run(capsys, "journal", "--kind", "code", "fixed it")[1] == "ok"
    assert "[code] fixed it" in run(capsys, "history", "--today")[1]
    assert run(capsys, "inbox", "add", "hello")[1] == "1 queued"
    assert run(capsys, "inbox", "take")[1] == "- hello"
    assert "## Goals" in run(capsys, "memory")[1]
    rc, out = run(capsys, "autonomy", "pause", "10")
    assert "paused: 9 min" in out or "paused: 10 min" in out
    run(capsys, "autonomy", "now")
    st = store.autonomy_state()
    assert st["run_now"] and st["paused_until"] == 0
    run(capsys, "autonomy", "body-pause")
    assert store.autonomy_state()["body_paused_until"] > time.time() + 1700
    run(capsys, "autonomy", "resume")
    assert store.autonomy_state()["body_paused_until"] == 0
    rc, out = run(capsys, "recall", "fixed", "--json")
    assert json.loads(out)[0]["kind"] == "code"


def test_cli_memory(brain, capsys):
    assert run(capsys, "remember", "Their sister is called Wilhelmina.")[1] == "n1"
    assert run(capsys, "remember", "--kind", "lesson", "Guard 30 for new poses.")[1] == "n2"
    assert run(capsys, "remember", "--replaces", "n1", "--about", "Wilhelmina", "Wilhelmina is their cousin.")[1] == "n3"
    assert [n["id"] for n in memory().notes()] == ["n2", "n3"]
    assert "Wilhelmina is their cousin" in run(capsys, "recall", "Willhelmina")[1]
    rc, out = run(capsys, "remember", "--at", "2031-01-01T10:00", "--say", "The tea.", "Tea is ready.")
    assert rc == 0 and out.startswith("Noted as n4. You will remind them")
    assert run(capsys, "remember", "--at", "teatime", "Tea is ready.")[0] == 1
    assert run(capsys, "forget", "Wilhelmina")[1].startswith("Deleted for good: 2 notes")
    assert run(capsys, "recall", "Wilhelmina")[1] == "no matches"
    assert run(capsys, "diary")[1] == "empty"
    assert "deep   codex:gpt-6.2-sol:low" in run(capsys, "models")[1]


def test_cli_say_without_voice(brain, capsys):
    assert cli.main(["say", "hi"]) == cli.main(["volume", "softer"]) == 1
    assert "not reachable" in capsys.readouterr().err
