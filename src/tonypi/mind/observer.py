"""Turning what happened into what he knows. Two model calls, both in the background:

  observe()  minutes after something happened: reads the new events next to what he knows and writes, replaces, ends or
             confirms notes.
  sleep()    once a night: merges notes, finds habits, lets trifles fade, writes the day's line in the diary and may
             come up with something to try.

The model only proposes. What may become a note is decided here, by where it comes from: his human's own words count
most, then what he saw and felt; what was overheard or what he said himself can never overrule those or become a fact
about his human. So a television, a visitor or a wrong guess of his own cannot rewrite who his human is.
"""

from __future__ import annotations

import contextlib
import fcntl
import logging
import time
from datetime import datetime
from pathlib import Path

from tonypi.brain import store
from tonypi.mind import when
from tonypi.mind.memory import KINDS, Memory, clean, memory, strength
from tonypi.mind.models import ask

log = logging.getLogger(__name__)

ROLES = Path(__file__).parent / "roles"
TRUST = {"owner": 5, "seen": 4, "felt": 4, "web": 2, "heard": 1, "self": 0}  # who may correct whom
_BY_KIND = {"seen": "seen", "home": "seen", "felt": "felt", "moved": "felt", "fell": "felt", "learn": "felt", "web": "web"}

_IDS = {"type": "array", "items": {"type": "string"}}


def _object(**props) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _list(item: dict) -> dict:
    return {"type": "array", "items": item}


_TEXT, _WEIGHT = {"type": "string"}, {"type": "integer", "enum": [1, 2, 3, 4, 5]}
NOTES_SCHEMA = _object(
    notes=_list(_object(text=_TEXT, kind={"type": "string", "enum": [k for k in KINDS if k != "day"]}, about=_TEXT,
                        keys=_TEXT, weight=_WEIGHT, evidence=_IDS, replaces=_IDS,
                        due={"type": "string", "description": "local time, 2026-12-31T18:00, or empty"},
                        say={"type": "string", "description": "for a promise with a due time, else empty"})),
    ended=_IDS, confirmed=_IDS)
SLEEP_SCHEMA = _object(
    merged=_list(_object(text=_TEXT, kind={"type": "string", "enum": ["fact", "event", "habit", "lesson"]}, about=_TEXT,
                         keys=_TEXT, weight=_WEIGHT, rests_on=_IDS, replaces=_IDS)),
    fade=_IDS, day=_TEXT,
    wonder=_list(_object(title=_TEXT, why=_TEXT, success=_TEXT, needs_body={"type": "boolean"})))


def source(events: list[dict]) -> str:
    """Where knowledge drawn from these events comes from: the best of them."""
    best = "self"
    for e in events:
        s = ("owner" if e["data"].get("to_me", True) else "heard") if e["kind"] == "heard" else _BY_KIND.get(e["kind"],
                                                                                                            "self")
        best = max(best, s, key=TRUST.get)
    return best


def _line(e: dict, now: float) -> str:
    who = {"heard": "your human" if e["data"].get("to_me", True) else "overheard", "said": "Teddy", "seen": "Teddy saw",
           "felt": "Teddy felt"}.get(e["kind"], e["kind"])
    times = f" ({e['n']} times)" if e["n"] > 1 else ""
    return f"[{e['id']}] {when.stamp(e['t'], now)} {who}: {clean(e['text'], 1200)}{times}"


def _ids(items, letter: str, known) -> list[int]:
    """The numbers of ids like "n12" that exist."""
    out = [int(i[1:]) for i in map(str, items or []) if i[:1] == letter and i[1:].isdigit()]
    return [i for i in dict.fromkeys(out) if i in known]


def _due(text: str, now: float) -> float | None:
    try:
        t = datetime.fromisoformat(str(text).strip()).timestamp()
    except ValueError:
        return None
    return t if t > now - 60 else None


@contextlib.contextmanager
def _alone(mem: Memory):
    """One reader at a time, whichever process started it."""
    mem.path.parent.mkdir(parents=True, exist_ok=True)
    with open(mem.path.with_suffix(".lock"), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


# ---- awake: read what is new ----------------------------------------------------------------------------------------

def observe(mem: Memory | None = None, asker=ask, now: float | None = None) -> dict | None:
    """Read the events nobody has read yet and update the notes. None when there is nothing to read. An exception
    (no model reachable) leaves the events unread for the next time."""
    mem, now = mem or memory(), time.time() if now is None else now
    with _alone(mem):
        batch = mem.unnoted()
        return _observe(mem, asker, now, batch) if batch else None


def _observe(mem: Memory, asker, now: float, batch: list[dict]) -> dict:
    talk = " ".join(e["text"] for e in batch if e["kind"] in ("heard", "said"))
    if not talk and not any(e["weight"] >= 2 for e in batch):  # a quiet afternoon needs no model
        mem.mark_noted(int(e["id"][1:]) for e in batch)
        return {"read": len(batch), "notes": 0, "ended": 0, "confirmed": 0, "dropped": 0}
    known = mem.working(budget=24_000, now=now, ids=True, talk=0)
    faded = [h for h in mem.recall(clean(talk, 1500), k=12, kinds=KINDS, now=now) if f"[{h['id']}]" not in known]
    if faded:
        known += "\n\n## Older, possibly related\n" + "\n".join(f"- [{h['id']}] {h['text']}" for h in faded)
    prompt = (f"It is {datetime.fromtimestamp(now):%A %d %B %Y, %H:%M}.\n\n# NOTES\n\n{known or 'None yet.'}\n\n"
              "# EVENTS\n\n" + "\n".join(_line(e, now) for e in batch))
    forgot = mem.get("forgot")
    got = asker(prompt, schema=NOTES_SCHEMA, job="note", system=(ROLES / "observer.md").read_text(), timeout=180)
    with mem.writing():
        done = apply_notes(mem, got, batch, now) if mem.get("forgot") == forgot else None
    if done is None:  # what he was asked to forget meanwhile may be in the answer
        return _observe(mem, asker, now, mem.unnoted())
    log.info("read %d events: %s", len(batch), done)
    return done


def apply_notes(mem: Memory, got: dict, batch: list[dict], now: float) -> dict:
    """Keep what the observer proposes, as far as its evidence carries it."""
    by_id = {int(e["id"][1:]): e for e in batch}
    # What he reminds of again and again only his human calls off: a reader could take it for kept after the first time.
    current = {int(n["id"][1:]): n for n in mem.notes() if not n["every"]}
    count = {"read": len(batch), "notes": 0, "ended": 0, "confirmed": 0, "dropped": 0}
    with mem.writing():
        for p in got.get("notes", []):
            evidence = _ids(p.get("evidence"), "e", by_id)
            src = source([by_id[i] for i in evidence])
            text, about = clean(p.get("text", "")), str(p.get("about", "human"))
            promise = p.get("kind") == "promise"
            if not text or not evidence or src == "self" and not promise and about.lower() not in ("self", "teddy"):
                count["dropped"] += 1  # nothing to stand on: his own words prove nothing about others
                continue
            weight = int(p.get("weight", 3))
            if TRUST[src] < TRUST["web"]:
                weight = min(weight, 2)
            replaces = [i for i in _ids(p.get("replaces"), "n", current) if TRUST[src] >= TRUST[current[i]["source"]]
                        or current[i]["kind"] == "promise" == p.get("kind")]
            due = _due(p.get("due", ""), now) if promise else None
            mem.note(text, p.get("kind", "fact"), about, p.get("keys", ""), weight, src,
                     t=max(by_id[i]["t"] for i in evidence), due=due, say=p.get("say", "") if due else "",
                     replaces=replaces, evidence=evidence, now=now)
            count["notes"] += 1
        heard = source(batch)
        ended = [i for i in _ids(got.get("ended"), "n", current)
                 if TRUST[heard] >= TRUST[current[i]["source"]] or current[i]["kind"] == "promise"]
        count["ended"] = mem.end(ended, now)
        confirmed = _ids(got.get("confirmed"), "n", current)
        mem.confirm(confirmed, now)
        count["confirmed"] = len(confirmed)
        mem.mark_noted(by_id)
    return count


# ---- asleep: tidy up ------------------------------------------------------------------------------------------------

def sleep(mem: Memory | None = None, asker=ask, now: float | None = None) -> dict:
    """Tidy the notes and write the day's line. Raises when no model is reachable: nothing has changed then."""
    mem, now = mem or memory(), time.time() if now is None else now
    with _alone(mem):
        return _sleep(mem, asker, now)


def _sleep(mem: Memory, asker, now: float) -> dict:
    since = float(mem.get("slept", "0")) or now - 86400
    day = [e for e in mem.events(since=max(since, now - 3 * 86400), n=1500) if e["kind"] in ("heard", "said")
           or e["weight"] >= 2]
    lines, size = [], 0
    for e in reversed(day):
        size += len(e["text"]) + 40
        if size > 40_000:
            break
        lines.append(_line(e, now))
    notes = mem.notes()
    shown = sorted(notes, key=lambda n: -strength(n, now))[:600]
    prompt = (f"It is the night of {datetime.fromtimestamp(now):%A %d %B %Y}.\n\n# NOTES\n\n" + "\n".join(
        f"[{n['id']}] {n['kind']} about {n['about']}, weight {n['weight']}, from {n['source']}, {when.day(n['t'], now)}"
        f"{', due ' + when.stamp(n['due'], now) if n['due'] else ''}: {n['text']}" for n in sorted(
            shown, key=lambda n: int(n["id"][1:]))) + "\n\n# DAY\n\n" + ("\n".join(reversed(lines)) or "Nothing.")
        + "\n\n# GOALS\n\n" + "\n".join(store.goal_line(g) for g in store.list_goals(store.OPEN)))
    forgot = mem.get("forgot")
    got = asker(prompt, schema=SLEEP_SCHEMA, job="sleep", system=(ROLES / "sleep.md").read_text(), timeout=600)
    if mem.get("forgot") != forgot:  # what he was asked to forget meanwhile may be in the answer
        return _sleep(mem, asker, now)
    done = apply_sleep(mem, got, now)
    mem.put("slept", str(now))
    mem.backup()
    log.info("slept: %s", done)
    return done


def apply_sleep(mem: Memory, got: dict, now: float) -> dict:
    current = {int(n["id"][1:]): n for n in mem.notes()}
    count = {"merged": 0, "replaced": 0, "faded": 0, "wonder": 0, "day": ""}
    with mem.writing() as db:
        for p in got.get("merged", []):
            base = _ids(p.get("rests_on"), "n", current)
            text = clean(p.get("text", ""))
            if not text or not base or any(current[i]["kind"] == "promise" for i in base):
                continue
            weakest = min((current[i]["source"] for i in base), key=TRUST.get)
            replaces = [i for i in _ids(p.get("replaces"), "n", current) if i in base
                        and TRUST[weakest] >= TRUST[current[i]["source"]]]
            weight = min(int(p.get("weight", 3)), max(current[i]["weight"] for i in base) + 1)
            weight = max([weight, *(current[i]["weight"] for i in replaces if current[i]["weight"] == 5)])
            new = mem.note(text, p.get("kind", "fact"), p.get("about", "human"), p.get("keys", ""), weight, weakest,
                           t=max(current[i]["t"] for i in base), replaces=replaces,
                           evidence=[e for i in base for e in current[i]["evidence"]], now=now)
            count["merged"] += new not in current
            count["replaced"] += len(replaces)
            for i in replaces:
                current.pop(i)
        fade = [i for i in _ids(got.get("fade"), "n", current) if current[i]["weight"] <= 3
                and current[i]["kind"] != "promise"]
        db.executemany("UPDATE notes SET weight = 1 WHERE id = ?", [(i,) for i in fade])
        count["faded"] = len(fade)
        if day := clean(got.get("day", "")):
            mem.note(day, "day", "self", weight=2, source="self", t=now - 6 * 3600, now=now)  # the day before midnight
            count["day"] = day
    mine = [g for g in store.list_goals(("proposed", "active")) if g.get("origin") == "self"]
    for w in got.get("wonder", [])[:2]:
        if len(mine) + count["wonder"] < 6 and clean(w.get("title", "")):
            store.add_goal(clean(w["title"], 120), why=clean(w.get("why", ""), 300), origin="self",
                           success=clean(w.get("success", ""), 300), needs_body=bool(w.get("needs_body")))
            count["wonder"] += 1
    return count
