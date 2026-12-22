"""What Tony wants and what he still has to say: the goal ledger, the skill ladder, the inbox and the autonomy state.

Small JSON files in BRAIN_DIR, written by the voice service, autonomy sessions and the `tony` CLI, possibly at the same
time: every write holds an fcntl lock on BRAIN_DIR/.lock and replaces the file atomically. ensure() creates and seeds the
directory on first use. What he remembers is next to them in memory.sqlite (tonypi.mind.memory).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import threading
import time
from pathlib import Path

from tonypi.brain import root
from tonypi.mind.memory import memory, remember_event

NOTES_MAX = 10  # notes kept per goal (the memory has them all)
STATES = ("proposed", "active", "paused", "blocked", "done", "dropped")
OPEN = ("proposed", "active", "paused", "blocked")
GOAL_FIELDS = {"title", "why", "origin", "priority", "state", "success", "next_step", "notes", "attempts",
               "last_worked", "blocked_on", "evidence", "needs_body", "rung", "kind", "tier", "created", "closed"}
WANDER_MIN = 30  # `tony autonomy wander` without minutes
AUTONOMY_DEFAULTS = {"paused_until": 0, "body_paused_until": 0, "run_now": False, "wander_until": 0, "stop_at": 0,
                     "day": "", "tokens_today": 0,
                     "sessions_today": 0, "last_session_end": 0, "goal_sessions": {}}


# ---- locking and files ----------------------------------------------------------------------------------------------

_rlock = threading.RLock()
_depth = 0


@contextlib.contextmanager
def locked():
    """Exclusive lock for read-modify-write; re-entrant within the process (flock on a second fd would deadlock)."""
    global _depth
    with _rlock:
        if _depth:
            _depth += 1
            try:
                yield
            finally:
                _depth -= 1
            return
        ensure()
        with open(root() / ".lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            _depth = 1
            try:
                yield
            finally:
                _depth = 0
                fcntl.flock(f, fcntl.LOCK_UN)


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _write_json(path: Path, data) -> None:
    _write(path, json.dumps(data, indent=1, ensure_ascii=False) + "\n")


_ensured: set[str] = set()


def ensure() -> Path:
    """Create BRAIN_DIR with its seed files (idempotent, cheap after the first call per directory)."""
    d = root()
    if str(d) in _ensured and (d / "goals.json").exists():
        return d
    (d / "learning").mkdir(parents=True, exist_ok=True)
    if not (d / "inbox.md").exists():
        _write(d / "inbox.md", "# Inbox: tell the owner next time they talk\n")
    for name, data in (("goals.json", {"next": len(SEED_GOALS) + 1, "goals": _seed_goals()}),
                       ("autonomy.json", dict(AUTONOMY_DEFAULTS)), ("curriculum.json", SEED_CURRICULUM)):
        if not (d / name).exists():
            _write_json(d / name, data)
    _ensured.add(str(d))
    return d


def _oneline(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def journal(kind: str, text: str, t: float | None = None) -> None:
    """Something he did or that went on inside him (goal, task, autonomy, learn, code, note): an event in his memory."""
    remember_event(re.sub(r"\W", "", str(kind or "note").lower()) or "note", text, t=t)


# ---- goals ---------------------------------------------------------------------------------------------------------

def _load() -> dict:
    data = _read_json(ensure() / "goals.json", None)
    if not isinstance(data, dict) or not isinstance(data.get("goals"), list):
        data = {"next": 1, "goals": []}
    return data


def _save(data: dict) -> None:
    _write_json(root() / "goals.json", data)


def list_goals(states=None) -> list[dict]:
    """All goals (or those in `states`, a state name or a list), in ledger order."""
    if isinstance(states, str):
        states = [states]
    return [g for g in _load()["goals"] if not states or g.get("state") in states]


def get_goal(gid: str) -> dict | None:
    gid = _gid(gid)
    return next((g for g in _load()["goals"] if g.get("id") == gid), None)


def _gid(gid) -> str:
    gid = str(gid).strip()
    return gid if gid.startswith("g") else f"g{gid}"


def _check(fields: dict) -> None:
    bad = set(fields) - GOAL_FIELDS
    if bad:
        raise ValueError(f"unknown goal field(s): {', '.join(sorted(bad))}")
    if "state" in fields and fields["state"] not in STATES:
        raise ValueError(f"state must be one of {', '.join(STATES)}")
    if "priority" in fields:
        fields["priority"] = min(5, max(1, int(fields["priority"])))
    if "origin" in fields and fields["origin"] not in ("owner", "self"):
        raise ValueError("origin must be owner or self")


def add_goal(title: str, why: str = "", origin: str = "self", priority: int = 3, success: str = "",
             next_step: str = "", needs_body: bool = False, state: str | None = None, **extra) -> str:
    """Add a goal and return its id ("g12"). Owner goals start active, self goals proposed. An open goal with the same
    title is returned instead of a duplicate."""
    title = _oneline(title)
    if not title:
        raise ValueError("a goal needs a title")
    fields = {"why": _oneline(why), "origin": origin, "priority": priority, "success": _oneline(success),
              "next_step": _oneline(next_step), "needs_body": bool(needs_body),
              "state": state or ("active" if origin == "owner" else "proposed"), **extra}
    _check(fields)
    with locked():
        data = _load()
        for g in data["goals"]:
            if g.get("state") in OPEN and g.get("title", "").lower() == title.lower():
                return g["id"]
        gid = f"g{data['next']}"
        data["next"] += 1
        data["goals"].append(_goal(gid, title, **fields))
        _save(data)
        journal("goal", f"new {gid} ({fields['origin']}, p{fields['priority']}, {fields['state']}): {title}")
    return gid


def _goal(gid: str, title: str, **fields) -> dict:
    g = {"id": gid, "title": title, "why": "", "origin": "self", "priority": 3, "state": "proposed", "success": "",
         "next_step": "", "notes": [], "attempts": 0, "last_worked": 0, "blocked_on": "", "evidence": [],
         "needs_body": False, "created": round(time.time())}
    g.update(fields)
    return g


def update_goal(gid: str, **fields) -> dict:
    """Change goal fields (see GOAL_FIELDS; `evidence` given as a string is appended). Returns the goal. Closing a
    goal that carries a curriculum `rung` marks that rung done."""
    _check(fields)
    gid = _gid(gid)
    with locked():
        data = _load()
        g = next((x for x in data["goals"] if x.get("id") == gid), None)
        if g is None:
            raise KeyError(f"no goal {gid}")
        if isinstance(fields.get("evidence"), str):
            fields["evidence"] = (g.get("evidence") or []) + [fields["evidence"]]
        old = g.get("state")
        g.update(fields)
        if g.get("state") in ("done", "dropped") and old not in ("done", "dropped"):
            g["closed"] = round(time.time())
        _save(data)
        if g.get("state") != old:
            why = f": {g['blocked_on']}" if g["state"] == "blocked" and g.get("blocked_on") else ""
            journal("goal", f"{gid} {old} -> {g['state']}{why} ({g['title']})")
            if g["state"] == "done" and g.get("rung"):
                _rung_done(g["rung"], gid)
    return g


def note_goal(gid: str, text: str) -> dict:
    """Add a progress note (last NOTES_MAX kept; all of them go to the journal) and stamp last_worked."""
    text = _oneline(text)
    gid = _gid(gid)
    with locked():
        data = _load()
        g = next((x for x in data["goals"] if x.get("id") == gid), None)
        if g is None:
            raise KeyError(f"no goal {gid}")
        now = round(time.time())
        g["notes"] = ((g.get("notes") or []) + [{"t": now, "text": text}])[-NOTES_MAX:]
        g["last_worked"] = now
        _save(data)
        journal("goal", f"{gid}: {text}")
    return g


def next_goal(body_ok: bool, exclude=()) -> dict | None:
    """What to work on: owner active goals by priority, then self active, then self proposed. Goals marked
    needs_body are skipped when the body can't be used; ids in `exclude` are skipped."""
    order = [("owner", "active"), ("self", "active"), ("self", "proposed")]
    goals = [g for g in list_goals(("active", "proposed")) if g.get("id") not in exclude
             and (body_ok or not g.get("needs_body")) and (g.get("origin", "self"), g.get("state")) in order]
    if not goals:
        return None
    return min(goals, key=lambda g: (order.index((g.get("origin", "self"), g["state"])), g.get("priority", 3),
                                     _num(g["id"])))


def _num(gid: str) -> int:
    try:
        return int(gid.lstrip("g"))
    except ValueError:
        return 1 << 30


def goal_line(g: dict) -> str:
    """One-line digest: "g3 [active owner p2 body] Walk 1 m ... | next: ...". """
    tags = " ".join(x for x in (g.get("state"), g.get("origin"), f"p{g.get('priority', 3)}",
                                "body" if g.get("needs_body") else "") if x)
    s = f"{g['id']} [{tags}] {g.get('title', '')}"
    if g.get("state") == "blocked" and g.get("blocked_on"):
        s += f" | blocked on: {g['blocked_on']}"
    elif g.get("next_step"):
        s += f" | next: {g['next_step']}"
    return s


# ---- curriculum ----------------------------------------------------------------------------------------------------

def curriculum() -> list[dict]:
    data = _read_json(ensure() / "curriculum.json", SEED_CURRICULUM)
    return data.get("rungs", []) if isinstance(data, dict) else []


def next_rung(body_ok: bool) -> dict | None:
    """First rung not done whose prerequisites are done and that has no open goal yet."""
    rungs = curriculum()
    done = {r["id"] for r in rungs if r.get("done")}
    taken = {g.get("rung") for g in list_goals(OPEN)}
    for r in rungs:
        if (not r.get("done") and r["id"] not in taken and set(r.get("prereq", [])) <= done
                and (body_ok or not r.get("needs_body", True))):
            return r
    return None


def _rung_done(rid: str, gid: str) -> None:
    path = root() / "curriculum.json"
    data = _read_json(path, SEED_CURRICULUM)
    for r in data.get("rungs", []):
        if r["id"] == rid and not r.get("done"):
            r["done"], r["done_by"], r["done_t"] = True, gid, round(time.time())
            _write_json(path, data)
            journal("learn", f"curriculum rung {rid} done ({gid})")


# ---- inbox ---------------------------------------------------------------------------------------------------------

def _inbox_items(text: str) -> list[str]:
    return [x[2:].strip() for x in text.splitlines() if x.startswith("- ")]


def inbox_add(text: str) -> int:
    """Queue something to tell the owner next time he talks; returns the number of queued items."""
    text = _oneline(text)
    path = ensure() / "inbox.md"
    with locked():
        cur = path.read_text() if path.exists() else "# Inbox\n"
        if text and text not in _inbox_items(cur):
            cur = cur.rstrip("\n") + f"\n- {text}\n"
            _write(path, cur)
        return len(_inbox_items(cur))


def inbox_list() -> list[str]:
    try:
        return _inbox_items((ensure() / "inbox.md").read_text())
    except OSError:
        return []


def inbox_take() -> list[str]:
    """Return and clear the inbox."""
    path = ensure() / "inbox.md"
    with locked():
        text = path.read_text() if path.exists() else ""
        items = _inbox_items(text)
        if items:
            _write(path, "\n".join(x for x in text.splitlines() if not x.startswith("- ")).rstrip("\n") + "\n")
    return items


# ---- autonomy state ------------------------------------------------------------------------------------------------

def _today() -> str:
    return time.strftime("%Y-%m-%d")


def autonomy_state() -> dict:
    """autonomy.json with defaults; the per-day counters read as zero on a new day."""
    st = {**AUTONOMY_DEFAULTS, **_read_json(ensure() / "autonomy.json", {})}
    if st.get("day") != _today():
        st.update(day=_today(), tokens_today=0, sessions_today=0, goal_sessions={})
    return st


def set_autonomy(**kw) -> dict:
    """Merge fields into autonomy.json (unknown keys allowed, for the scheduler's own bookkeeping); returns it."""
    with locked():
        st = autonomy_state()
        st.update(kw)
        _write_json(root() / "autonomy.json", st)
    return st


# ---- snapshot ------------------------------------------------------------------------------------------------------

def memory_snapshot(max_chars: int = 8000) -> str:
    """What a fresh thread should know: what matters now from his memory, the top open goals and the inbox count."""
    goals = sorted(list_goals(("active", "proposed")),
                   key=lambda g: (g.get("origin") != "owner", g.get("priority", 3), g["state"] != "active",
                                  _num(g["id"])))
    tail = ["## Goals (tony goal list)"] + [f"- {goal_line(g)}" for g in goals[:6]]
    if len(goals) > 6:
        tail.append(f"- (+{len(goals) - 6} more)")
    if n := len(inbox_list()):
        tail.append(f"\nInbox: {n} thing(s) to tell your human (tony inbox).")
    goals_text = "\n".join(tail)
    return (memory().working(max(1000, max_chars - len(goals_text))) + "\n\n" + goals_text).strip()


# ---- seeds ---------------------------------------------------------------------------------------------------------

SEED_GOALS = [
    dict(title="Learn my body: a measured body model of all 16 servos", priority=1, needs_body=True, rung="joint_map",
         why="Every movement skill builds on knowing each joint's sign, range, speed and error.",
         success="learning/body_model.json has sign, range, speed and error for all 16 servos (body_sweep, lying "
                 "for legs, standing for arms)",
         next_step="body_sweep the leg joints lying on my back, then the arms standing"),
    dict(title="Reliable get_up, front and back, measured", priority=2, needs_body=True, rung="get_up",
         why="Falls are part of learning; getting up is what makes them cheap.",
         success=">= 9/10 get_up from front and >= 9/10 from back, upright tilt < 10 deg after, times in the ledger",
         next_step='trial(skill="get_up", setup="lie_down", objective="recover", trials=5) for the back; for the '
                   'front save a setup skill that ends face-down, then the same with that setup'),
    dict(title="Walk 1 m straight on the floor", priority=2, needs_body=True, rung="walk_forward",
         why="Walking is the base of every errand.",
         success="phone-measured forward >= 1.0 m, lateral drift < 15 cm, 3/3 trials without falling",
         next_step="place the phone in companion mode and baseline the factory walk with 3 measured trials"),
    dict(title="Turn 90 degrees left and right within 10 degrees", priority=3, needs_body=True, rung="turn",
         why="Turning precisely is needed to face targets and navigate.",
         success="IMU yaw 90 +/- 10 deg left and right, 3/3 trials each without falling",
         next_step="measure degrees per step of turn_left / turn_right with trial (gyro yaw)"),
    dict(title="Know the home: map rooms and objects", priority=4, needs_body=True,
         why="To go places and fetch things I must know where they are.",
         success="tony recall home gives the rooms, their connections and the main objects with where they are",
         next_step="look around with the head camera and the phone, note what I see (tony remember --kind home)"),
    dict(title="Answer faster and never miss a request", priority=3, needs_body=False,
         why="A companion who is slow or has to be told twice is not much of a companion.",
         success="tony history shows >= 9/10 spoken requests handled exactly once and the first motion after 'wave' < 2 s",
         next_step="compare what was heard with what was done (tony history --days 1); fix the top cause with a tested "
                   "commit"),
]


def _seed_goals() -> list[dict]:
    return [_goal(f"g{i}", g["title"], origin="owner", state="active",
                  **{k: v for k, v in g.items() if k != "title"}) for i, g in enumerate(SEED_GOALS, 1)]


def _rung(rid, title, prereq, target, how, needs_body=True):
    return {"id": rid, "title": title, "prereq": prereq, "target": target, "how": how, "needs_body": needs_body,
            "done": False}


SEED_CURRICULUM = {"note": "Skill ladder (docs/BODY_LEARNING.md). A rung unlocks when its prereqs are done; closing its "
                           "goal marks it done.", "rungs": [
    _rung("joint_map", "Joint map", [], "body_model.json: sign, range, speed, error for all 16 servos",
          "lie_down, body_sweep each leg joint +/-150 counts in 3 s ramps; arms the same while standing; get_up"),
    _rung("weight_shift", "Weight shift left/right", ["joint_map"],
          "max ankle/hip-roll shift held 3 s without passing a 30 deg guard, both sides",
          "trial a hold pose with growing roll offsets; record the largest stable shift"),
    _rung("single_leg", "Single-leg stand", ["weight_shift"], "hold 3 s on each leg, knee lift judged on phone frames",
          "shift weight, lift the other knee, hold; guard 30"),
    _rung("step_in_place", "Step in place", ["weight_shift"], "10 steps with drift < 5 cm (phone), 0 falls in 3 trials",
          "author a stepping motion from the weight shift; trial and compare"),
    _rung("turn", "Turn left/right", ["step_in_place"], "90 deg +/- 10 deg each way by IMU yaw, no fall in 10",
          "measure deg/step of turn skills, tune with gait transforms, compare"),
    _rung("walk_forward", "Walk forward 1 m", ["step_in_place"],
          "1 m straight, phone-measured, lateral drift < 15 cm, 3/3 without falling",
          "phone in companion mode far enough back; trial/compare walk candidates (time_scale, amplitude, offset)"),
    _rung("side_back", "Side step, then walk backward", ["walk_forward"], "0.3 m sideways and 0.5 m back, 3/3 no fall",
          "trial left_move/right_move and back motions; tune like walk"),
    _rung("get_up", "Get-up reliability, front and back", ["joint_map"], ">= 9/10 from each side, upright after",
          'trial get_up with setup="lie_down" (back) / a face-down setup skill (front), objective "recover"'),
    _rung("composite", "Composite tasks", ["walk_forward", "turn"],
          "step over the rug edge; walk to an object found by phone_find, 3/3",
          "combine skills; use the head camera looking down at the feet"),
]}
