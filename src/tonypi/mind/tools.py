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
from tonypi.mind.memory import memory, related, tell

log = logging.getLogger(__name__)
MANY = 25  # so many memories go only when somebody has said yes to that
SURE_S = 600  # so long he may go on with a deletion after he has been shown what would go
_IDS = re.compile(r"([\s,\[]*[ne]\d+\]?)+\s*")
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


def remember(text: str, about: str = "human", remind_at: str = "", say: str = "", every: str = "", wake: bool = False,
             changes: str = "", **_) -> str:
    m, now = memory(), time.time()
    due = None
    if every and not (every := when.often(every)):
        return "Not noted: every is day, weekday, week or a length like 2 hours. For two days of the week set two reminders."
    if every and not remind_at:
        if every in when.EVERY:
            return "Not noted: give the first time as remind_at too."
        remind_at = f"{when.step(every):.0f} seconds"
    if remind_at:
        if (due := when.moment(remind_at, now)) is None:
            return (f"Not noted: {remind_at!r} is neither a time like 18:30, tomorrow 08:00 or 2026-12-31T18:00 nor a length "
                    "like 10 minutes.")
        due = when.again(due, every, now) or due  # "every weekday", first on a Saturday, or at eight when it is nine
        if due <= now:
            return f"Not noted: {when.stamp(due, now)} is in the past. It is {when.stamp(now, now)} now."
    old = next((n for n in m.notes() if n["id"] == changes.strip(" []")), None)
    fits = old and (due and old["kind"] == "promise" or related(text, old["text"]))  # else he has guessed the id
    heard = [int(e["id"][1:]) for e in m.events(("heard",), since=now - 300, n=2)]
    n = m.note(text, "promise" if due else "fact", about, weight=4, source="owner", due=due, say=say, every=every, wake=wake,
               replaces=[int(old["id"][1:])] if fits else [], evidence=heard)
    if not due:
        return f"Noted. [n{n}]" + ("" if fits or not changes else f" But {changes} is " + (
            f"about something else: {old['text']}" if old else "none of your memories") + " Nothing else has changed.")
    return (f"Noted as n{n}. You will {'wake' if wake else 'remind'} them {when.spoken(due, now)}, " +
            (f"and every {every} from then on" + (", at night only if they are up" if when.step(every) < 43200 else "")
             if every else "once") + (": you call, louder each time, until they answer" if wake else "") +
            f". To change it: `remember` with changes=\"n{n}\". To call it off: `forget` with what=\"n{n}\".")


def forget(what: str, sure: bool = False, **_) -> str:
    """For a model. A reminder is called off at once. Anything else goes for good only when he asks a second time, having
    seen what that would be: asked what he knew, he tidied up among his notes, unasked, 2 times in 75."""
    m, now, ids = memory(), time.time(), re.findall(r"[ne]\d+", what) if _IDS.fullmatch(what) else []
    if ids and len(off := [n for n in m.notes(("promise",)) if n["id"] in ids]) == len(set(ids)):
        m.end(int(i[1:]) for i in ids)  # what was said around it stays
        return f"Called off: {' '.join(n['text'] for n in off)} Tell them."
    would = m.forget("" if ids else what, ids, limit=0)
    if not would["found"]:
        if _SHOT.search(what) and (last := m.events(("picture",), n=6)):  # "the picture of me": who knows what is on it
            _show(now, {p["id"] for p in last})
            return ("Nothing deleted yet, no memory has all these words. Your last pictures:\n" + "\n".join(map(tell, last)) +
                    "\nCall forget again with the id of the one that is meant.")
        return "There was nothing about that to forget."
    t, shown, upto = m.shown
    seen = now - t < SURE_S and all(i in shown or i[0] == "e" and int(i[1:]) > upto for i in would["ids"])
    many = would["found"] > MANY
    if seen and (sure or ids) and not (many and not m.events(("heard",), since=t, n=1)):
        return delete(what, sure=True)
    _show(now, would["ids"])
    if len(would["pictures"]) > 1 and not ids:
        return ("Nothing deleted yet. These pictures match:\n" + "\n".join(map(tell, would["pictures"][-6:])) +
                "\nCall forget again with the id of the one that is meant, or with sure=true if it is all of them.")
    hits, more = "\n".join(map(tell, would["hits"][:6])), would["found"] - 6
    return (f"Nothing deleted yet. This would go for good:\n{hits}\n" + (f"and {more} more. " if more > 0 else "") +
            ("Ask them whether to delete all of that, and after their yes" if many else
             "If they have asked for exactly that,") +
            " call forget again with sure=true. If not, leave it, and say nothing about it.")


def _show(now: float, ids: set[str]) -> None:
    m = memory()
    t, shown, upto = m.shown
    if now - t > SURE_S:
        shown, upto = set(), max((int(e["id"][1:]) for e in m.events(n=1)), default=0)
    m.shown = now, shown | ids, upto


def delete(what: str, sure: bool = False) -> str:
    """Delete for good, without a second look unless it is a lot."""
    ids = re.findall(r"[ne]\d+", what) if _IDS.fullmatch(what) else []
    got = memory().forget("" if ids else what, ids, limit=2000 if sure else MANY, shots=2000 if sure or ids else 1)
    if not got["found"]:
        return "There was nothing about that to forget."
    if not got["notes"] and not got["events"]:
        return f"Nothing deleted: {got['found']} memories match, for example: {'; '.join(map(tell, got['hits'][:3]))}"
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
          "remind_at": {**_S, "description": "Only for a reminder: how long from now, as \"10 minutes\", or the time, as "
                                             "\"18:30\", \"tomorrow 08:00\", \"Monday 08:00\" or \"2026-12-31T18:00\"."},
          "say": {**_S, "description": "Only for a reminder: the one short sentence you will say then."},
          "every": {**_S, "description": "Only for a reminder that is to come again and again: \"day\", \"weekday\", "
                                         "\"week\", or a length like \"2 hours\"."},
          "wake": {"type": "boolean", "description": "true only for an alarm that is to wake them: then you call until they "
                                                     "answer."},
          "changes": {**_S, "description": "The id (n12) of a memory this corrects, if you saw one."}}, ("text",), remember),
    Tool("forget", "Delete memories for good, and the pictures and videos that belong to them, or call off a reminder by its "
         "id. Only when your human asks for exactly that: never for \"forget it\" or \"never mind\", and never to tidy up "
         "what is there twice.",
         {"what": {**_S, "description": "The words that name it, as few as possible (\"Wilhelmina\"), or for one single "
                                        "thing, like a picture or a reminder, the id you saw with it (e12)."},
          "sure": {"type": "boolean", "description": "true only after you were told what would go, and that is what they "
                                                     "asked for."}},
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

    def _remember(text: str, about: str = "human", remind_at: str = "", say: str = "", every: str = "", wake: bool = False,
                  changes: str = "") -> str:
        return call("remember", dict(text=text, about=about, remind_at=remind_at, say=say, every=every, wake=wake,
                                     changes=changes))

    def _forget(what: str, sure: bool = False) -> str:
        return call("forget", {"what": what, "sure": sure})

    for name, fn in (("recall", _recall), ("remember", _remember), ("forget", _forget)):
        mcp.tool(name=name, description=TOOLS[name].description)(fn)
    return tuple(TOOLS)
