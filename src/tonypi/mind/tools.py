"""recall, remember and forget: the memory as tools for any brain (a live voice, Codex, the MCP server).

`TOOLS` is the one definition of each tool; `call()` runs one and always answers with a line the model can use.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass

from tonypi.mind import pictures, when
from tonypi.mind.memory import memory, tell

log = logging.getLogger(__name__)
_SHOT = re.compile(r"\b(pictures?|photos?|photographs?|videos?|films?|clips?|shots?|snapshots?)\b", re.I)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    properties: dict
    required: tuple[str, ...]
    run: Callable[..., str]

    @property
    def schema(self) -> dict:
        return {"type": "object", "properties": self.properties, "required": list(self.required)}


def recall(query: str, **_) -> str:
    hits = memory().recall(query, k=6, touch=True)
    return "\n".join(tell(h) for h in hits) or "Nothing more in your notes. What your instructions say still holds."


def remember(text: str, about: str = "human", remind_at: str = "", say: str = "", every: str = "", changes: str = "",
             **_) -> str:
    m, now = memory(), time.time()
    due = None
    if every and not remind_at:
        return "Not noted: give the first time as remind_at too."
    if remind_at:
        if (due := when.moment(remind_at, now)) is None:
            return f"Not noted: {remind_at!r} is neither a time like 2026-12-31T18:00 nor a length like 10 minutes."
        if due <= now:
            return f"Not noted: {when.stamp(due, now)} is in the past. It is {when.stamp(now, now)} now."
    replaces = [int(changes[1:])] if changes[:1] == "n" and changes[1:].isdigit() else []
    heard = [int(e["id"][1:]) for e in m.events(("heard",), since=now - 300, n=2)]
    n = m.note(text, "promise" if due else "fact", about, weight=4, source="owner", due=due, say=say, every=every,
               replaces=replaces, evidence=heard)
    if not due:
        return "Noted."
    again = f", and every {every} from then on" if every in when.EVERY else ", once"
    return (f"Noted as n{n}. You will remind them {when.until(due, now)}, at {when.stamp(due, now)}{again}. "
            f"To change it: `remember` with changes=\"n{n}\". To call it off: `forget` with what=\"n{n}\".")


def forget(what: str, sure: bool = False, **_) -> str:
    ids = re.findall(r"[ne]\d+", what) if re.fullmatch(r"([\s,\[]*[ne]\d+\]?)+\s*", what) else []
    if ids and not sure and len(off := [n for n in memory().notes(("promise",)) if n["id"] in ids]) == len(set(ids)):
        memory().end(int(i[1:]) for i in ids)  # what was said around it stays
        return f"Called off: {'; '.join(n['text'] for n in off)}"
    got = memory().forget("" if ids else what, ids, limit=2000 if sure else 25, shots=2000 if sure or ids else 1)
    if got["found"] and not got["notes"] and not got["events"]:
        if len(got["pictures"]) > 1:
            return ("Nothing deleted yet. These pictures match:\n" + "\n".join(tell(p) for p in got["pictures"][-6:]) +
                    "\nCall forget again with the id of the one that is meant, or with sure=true if it is all of them.")
        return (f"Nothing deleted yet. {got['found']} memories match, for example: {'; '.join(got['texts'][:3])}. Ask "
                "whether to delete all of them, then call forget again with sure=true.")
    if not got["found"]:
        if _SHOT.search(what) and (last := memory().events(("picture",), n=6)):  # "the picture of me": who knows what is on it
            return ("Nothing deleted yet, no memory has all these words. Your last pictures:\n" + "\n".join(map(tell, last)) +
                    "\nCall forget again with the id of the one that is meant.")
        return "There was nothing about that to forget."
    from tonypi.mind.legacy import scrub

    left, shots = scrub(got["texts"], "" if ids else what), pictures.forget(got["gone"])
    return (f"Deleted for good: {got['notes']} notes and {got['events']} things said or seen" +
            (f", {shots} of them with a picture." if shots else ".") +
            (f" It may still be in: {left}." if left else ""))


_S = {"type": "string"}
TOOLS: dict[str, Tool] = {t.name: t for t in (
    Tool("recall", "Look something up in your long-term memory: people, plans, things said or done, where something is, "
         "pictures and videos you took. "
         "Use it before you say that you do not know or do not remember. Takes no noticeable time.",
         {"query": {**_S, "description": "What to look for, in plain words, with names and any time (\"last Tuesday\"). "
                                         "Add other words it may have been said with."}}, ("query",), recall),
    Tool("remember", "Keep something for good, or set a reminder, a timer or an alarm. Use it when your human asks you to "
         "remember or remind, or tells you something that clearly matters. Everything else is remembered without you.",
         {"text": {**_S, "description": "One fact in one plain sentence, with names and real dates."},
          "about": {**_S, "description": "\"human\", \"self\", \"home\" or the name of a person, place or thing."},
          "remind_at": {**_S, "description": "Only for a reminder: how long from now, as \"10 minutes\", or the local time, "
                                             "as 2026-12-31T18:00."},
          "say": {**_S, "description": "Only for a reminder: the one short sentence you will say then."},
          "every": {**_S, "enum": list(when.EVERY), "description": "Only for a reminder that is to come again and again."},
          "changes": {**_S, "description": "The id (n12) of a memory this corrects, if you saw one."}}, ("text",), remember),
    Tool("forget", "Delete memories for good, and the pictures and videos that belong to them, or call off a reminder by its "
         "id. Only when your human asks for that, never for \"forget it\" or \"never mind\".",
         {"what": {**_S, "description": "The words that name it, as few as possible (\"Wilhelmina\"), or for one single "
                                        "thing, like a picture or a reminder, the id you saw with it (e12)."},
          "sure": {"type": "boolean", "description": "true only after your human confirmed a large deletion."}},
         ("what",), forget),
)}


def call(name: str, args: dict | None = None) -> str:
    """Run a memory tool; a mistake comes back as words, never as an exception."""
    try:
        return TOOLS[name].run(**(args or {}))
    except Exception as e:
        log.exception("memory tool %s", name)
        return f"That did not work: {type(e).__name__}."


def register(mcp) -> tuple[str, ...]:
    """Adds the memory tools to an MCPServer and returns their names."""

    def _recall(query: str) -> str:
        return call("recall", {"query": query})

    def _remember(text: str, about: str = "human", remind_at: str = "", say: str = "", every: str = "",
                  changes: str = "") -> str:
        return call("remember", dict(text=text, about=about, remind_at=remind_at, say=say, every=every, changes=changes))

    def _forget(what: str, sure: bool = False) -> str:
        return call("forget", {"what": what, "sure": sure})

    for name, fn in (("recall", _recall), ("remember", _remember), ("forget", _forget)):
        mcp.tool(name=name, description=TOOLS[name].description)(fn)
    return tuple(TOOLS)
