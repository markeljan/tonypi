"""What Tony wrote down before he had this memory: conversation and task logs, a daily journal, MEMORY.md and the learning
ledger. import_old() reads them in once; the files stay where they are and nothing writes to them any more, except
scrub(), which takes forgotten lines out of them too."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

from tonypi.brain import LIVE_DIR, root
from tonypi.mind.memory import Memory, clean, memory, terms, words

log = logging.getLogger(__name__)

READ_AGAIN_D = 14  # days: the observer reads what is newer than this as if it had just happened
_ROLE = {"user": "heard", "assistant": "said"}
_KIND = {"fall": "fell"}
_ABOUT = {"Owner": ("human", "fact", "owner", 4), "Body": ("self", "fact", "felt", 3), "Home": ("home", "fact", "seen", 3),
          "Lessons": ("self", "lesson", "felt", 3), "Recent": ("human", "fact", "self", 2)}
# Lines every robot started with. They are rules, and rules live in the prompts now.
_SEEDS = ('"Don\'t ask, figure it out"', "Ask him only for", "ChatGPT subscription only", "No phone_say in", "I live on the",
          "Real limits:", "Not mapped yet", "Judge results by numbers")


def _files() -> list[tuple[str, Path]]:
    live, brain = Path(os.environ.get("TONYPI_LIVE_DIR") or LIVE_DIR), root()
    return ([("talk", p) for p in sorted(live.glob("conversation*.jsonl")) if ".test" not in p.name]
            + [("task", p) for p in sorted(live.glob("tasks*.jsonl"))]
            + [("learn", p) for p in sorted((brain / "learning").glob("ledger*.jsonl"))]
            + [("journal", p) for p in sorted((brain / "journal").glob("????-??-??.md"))])


def _events(kind: str, path: Path) -> Iterator[tuple[float, str, str]]:
    """(time, kind, text) of every entry in an old file; what cannot be read is skipped."""
    for line in path.read_text(errors="replace").splitlines():
        try:
            if kind == "journal":
                m = re.match(r"- (\d\d):(\d\d) \[(\w+)\] (.+)", line)
                if m and m[3] not in ("talk", "task"):  # those are in the logs already
                    yield time.mktime(time.strptime(f"{path.stem} {m[1]}:{m[2]}", "%Y-%m-%d %H:%M")), _KIND.get(m[3], m[3]), m[4]
                continue
            d = json.loads(line)
            if kind == "talk":
                yield float(d["t"]), _ROLE.get(d.get("role"), "note"), str(d.get("text") or "")
            elif kind == "task":
                said = [str(d[k]) for k in ("title", "status", "brief", "details", "lesson") if d.get(k)]
                yield float(d.get("end") or d.get("start") or d["t"]), "task", ". ".join(said)
            else:
                head = " ".join(str(d[k]) for k in ("exp", "exp_id", "label", "skill", "verdict") if d.get(k))
                rest = {k: d[k] for k in ("params", "metrics", "score", "objective", "note") if d.get(k)}
                yield float(d.get("t") or d["t_end"]), "learn", f"{head} {json.dumps(rest, ensure_ascii=False)[:600]}"
        except (ValueError, KeyError, TypeError, AttributeError):
            continue


def import_old(mem: Memory | None = None) -> int:
    """Read the old files into an empty memory, once. Returns the number of entries."""
    mem = mem or memory()
    if mem.get("legacy"):
        return 0
    entries = sorted((e for kind, p in _files() for e in _events(kind, p) if clean(e[2])), key=lambda e: e[0])
    fresh = time.time() - READ_AGAIN_D * 86400
    with mem.writing():
        for t, kind, text in entries:
            mem.event(kind, text, t=t, noted=t < fresh or kind not in ("heard", "said"))
        facts = 0
        section = ""
        old = root() / "MEMORY.md"
        for line in old.read_text().splitlines() if old.exists() else ():
            if line.startswith("## "):
                section = line[3:].strip()
            elif line.startswith("- ") and section in _ABOUT and not line[2:].startswith(_SEEDS):
                about, kind, src, weight = _ABOUT[section]
                mem.note(re.sub(r"^\d\d-\d\d \d\d:\d\d ", "", line[2:]), kind, about, weight=weight, source=src)
                facts += 1
        mem.put("legacy", f"{len(entries)} entries and {facts} facts, {time.strftime('%Y-%m-%d %H:%M')}")
    if entries or facts:
        log.info("read the old logs: %d entries, %d facts", len(entries), facts)
    return len(entries) + facts


def scrub(texts: list[str], what: str = "") -> str:
    """Take forgotten things out of the old files too. Returns where they may still be, in words."""
    gone, want = [" ".join(words(t)) for t in texts if len(words(t)) > 2], set(terms(what))

    def hit(line: str) -> bool:
        if line.startswith("{"):  # accents were written as \\u00e9
            with contextlib.suppress(ValueError):
                line = json.dumps(json.loads(line), ensure_ascii=False)
        have = words(line)
        return bool(want) and want <= set(have) or any(g in " ".join(have) for g in gone)

    for p in [p for _, p in _files()] + [root() / "MEMORY.md"]:
        if p.exists():
            lines = p.read_text(errors="replace").splitlines(keepends=True)
            keep = [x for x in lines if not hit(x)]
            if len(keep) < len(lines):
                tmp = p.with_name(f".{p.name}.tmp")
                tmp.write_text("".join(keep))
                tmp.replace(p)
    for p in root().glob("history.sqlite*"):  # the old search index: a copy of all of it
        p.unlink()
    if want and (root() / ".git").exists():  # the old memory kept every version of itself
        r = subprocess.run(["git", "log", "--all", "--oneline", "-i", "-G", max(want, key=len)], cwd=root(),
                           capture_output=True, text=True, timeout=60)
        if r.returncode or r.stdout.strip():
            shutil.rmtree(root() / ".git", ignore_errors=True)
    return "the deep brain's session logs on this robot, and the voice and model providers until their copies expire"
