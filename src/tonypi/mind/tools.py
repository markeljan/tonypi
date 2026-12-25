"""recall, remember and forget: the memory as tools for any brain (a live voice, Codex, the MCP server).

`TOOLS` is the one definition of each tool; `call()` runs one and always answers with a line the model can use.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from tonypi.mind import pictures, when
from tonypi.mind.memory import memory, related, tell

log = logging.getLogger(__name__)
MANY = 8  # more memories than that go only when somebody has said yes to it
SURE_S = 600  # so long he may go on with a deletion after he has been shown what would go ...
READ_S = 0.2  # ... and not before he can have read that: he makes several calls at once
ASKED_S = 30  # what was heard so long ago may be what he is asked to do now
_ID = re.compile(r"\b[ne]\d+\b")
_RINGS = re.compile(r"\b(timers?|alarms?|reminders?)\b", re.I)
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


def remember(text: str = "", about: str = "human", remind_at: str = "", say: str = "", every: str = "",
             wake: bool | None = None, changes: str = "", **_) -> str:
    m, now, ids = memory(), time.time(), _ID.findall(changes)  # "n5 2 more minutes" was for n5
    was = next((n for n in m.notes(current=False) if n["id"] in ids), None)
    old = was if was and not was["until"] else None
    due = since = None
    if every and not (every := when.often(every)):
        return "Not noted: every is day, weekday, week or a length like 2 hours. For two days of the week set two reminders."
    if every and not remind_at:
        if every in when.EVERY:
            return "Not noted: give the first time as remind_at too."
        remind_at = f"{when.step(every):.0f} seconds"
    if was and was["due"] and remind_at:  # "two more minutes" often comes with nothing else: that stays as it was
        wake = was["wake"] if wake is None and (old or not text) else wake
        text, say = text or when.timeless(was["text"]), say or when.timeless(was["say"])
    if wake and remind_at:
        say = say or "Time to get up."
    if say and remind_at and not text:  # that says it as well: with "Your eggs are done." he left it out, 2 of 12 times
        text = f'{"Alarm" if wake else "Timer" if when.length(remind_at) else "Reminder"}: "{say}"'
    if left_out := [what for what, given in (("`text`, what it is about", text),
                                             ("`say`, the one short sentence you will say then", say or not remind_at))
                    if not given]:  # without `say` he would read out the note
        return f"Not noted yet, you have left out {' and '.join(left_out)}. Call `remember` again with it."
    heard = m.events(("heard",), since=now - 300, n=2)
    lately = [e for e in heard if e["t"] > now - ASKED_S and e["data"].get("to_me", True)]
    if remind_at:
        timer = when.length(remind_at) or when.more(remind_at)
        if timer and old and old["due"] and not old["every"]:  # one of every morning, just heard, is due tomorrow
            began = now if old["wake"] and old["due"] <= now else old["t"]  # he has called, and they sleep on
            due = when.moved(remind_at, began, old["due"], now)
            since = began if when.is_timer(old["due"]) else None  # it has been running since then
            asked = [e["text"] for e in lately if int(e["id"][1:]) not in old["evidence"]]  # else that is done already
            if asked and (on_top := when.more(asked[-1])):  # he added "two more minutes" to what was left, not to the whole
                due = max(old["due"], now) + on_top
            elif asked and (whole := when.whole(asked[-1])):  # and of "four minutes in all" he made three
                due = when.moved(f"{whole:.0f} seconds", began, old["due"], now)
        if (due := due or when.moment(remind_at, now)) is None:
            return (f"Not noted: {remind_at!r} is neither a time like 18:30, tomorrow 08:00 or 2026-12-31T18:00 nor a length "
                    "like 10 minutes.")
        if lately and not timer and (today := when.this_morning(due, lately[-1]["text"], now)):
            due, remind_at = today, "tomorrow"
        due = when.again(due, every, now) or due  # "every weekday", first on a Saturday, or at eight when it is nine
        if due <= now:
            return f"Not noted: {when.stamp(due, now)} is in the past. It is {when.stamp(now, now)} now."
    fits = old and (due and old["kind"] == "promise" or related(text, old["text"]))  # else he has guessed the id
    if old and old["due"] and not due:  # "Make it six", noted as a sentence, was the end of the timer, 7 times in 19 talks
        return (f"Nothing has changed yet: {tell(old, now)} If its time is another now, call `remember` again with remind_at." +
                (f" To leave out one day of it: `forget` with what=\"{old['id']}\" and that day." if old["every"] else "") +
                " For anything else leave `changes` out.")
    if wake and not 0 < when.step(every) < 86400:
        say = when.with_time(say, due)
    stays = fits and due and old["every"] and not every  # "five more minutes", said to the alarm of every morning
    if stays and not timer and when.step(old["every"]) >= 86400 and when.comes_on(due, old["due"], old["every"]):
        old = m.leave_out(old, due)  # "tomorrow at eight": and not at half past six as well
    n = m.note(text, "promise" if due else "fact", about, weight=4, source="owner", t=since, due=due, say=say, every=every,
               wake=bool(wake), replaces=[int(old["id"][1:])] if fits and not stays else [],
               evidence=[int(e["id"][1:]) for e in heard])
    if not due:
        return f"Noted. [n{n}]" + ("" if fits or not changes else f" But {changes} is " + (
            f"about something else: {old['text']}" if old else "none of your memories") + " Nothing else has changed.")
    in_all = f", {when.left(due, since)} in all" if since and now - since > 5 else ""
    got = [f"Noted as n{n}{in_all}. You will {'wake' if wake else 'remind'} them {when.spoken(due, now)}, " + (
        f"and every {every} from then on" + (", at night only if they are up" if when.step(every) < 43200 else "")
        if every else "once") + (": you call, louder each time, until they answer." if wake else ".")]
    # said at half past twelve at night: he repeated "noon tomorrow", and had first thought of the day after
    if "tomorrow" in remind_at.lower() and when.date(due) == when.date(now):
        got.append("It is past midnight, so that is today: say today, or they may think of another day.")
    if stays:
        got.append(f"What they have every {old['every']} stays: {tell(old, now)}")
    if wake and not fits and not timer:  # "tomorrow you can wake me at eight": and not at half past six as well
        got += [f"But that day you also wake them {when.clock(when.that_day(when.date(due), o['due'], now), now)}. If the new "
                f"time is instead of that, leave that out now: `forget` with what=\"{o['id']}\"" +
                (f" and day=\"{when.date(due)}\"." if o["every"] else ".")
                for o in m.notes(("promise",)) if o["wake"] and o["id"] != f"n{n}" and when.date(due) not in o["skip"]
                and when.comes_on(due, o["due"], o["every"])]
    if changes and not old:
        got.append(f"Nothing else has changed: {changes} is not set.")
    got.append(f"To change it: `remember` with changes=\"n{n}\"" + (
        " and its new whole length, or \"2 more minutes\"." if timer and not every else "."))
    return " ".join([*got, f"{'When they are up before that' if wake else 'To call it off'}: `forget` with what=\"n{n}\"."])


def _named(what: str) -> tuple[set[str], str]:
    """The ids in it, or else the words. When these fit other notes and not that one, he has mixed them up: "n12 vitamins" is
    no dentist. That way he called off the wrong reminder, 1 of 8 times (2026-12-24)."""
    ids, words = set(_ID.findall(what)), " ".join(re.findall(r"\w[\w'-]*", _ID.sub(" ", what)))
    if ids and words and (fit := {n["id"] for n in memory().notes(current=False)
                                  if related(words, n["text"]) and (not n["until"] or n["id"] in ids)}):
        ids = {i for i in ids if i[0] == "e" or i in fit}
    return ids, "" if ids else words


def forget(what: str, sure: bool = False, day: str = "", **_) -> str:
    """For a model. A reminder is called off at once. Anything else goes for good only when he asks a second time, having
    seen what that would be: asked what he knew, he tidied up among his notes, unasked, 2 times in 75."""
    m, now, (ids, what) = memory(), time.time(), _named(what)
    asked = m.events(("heard",), since=now - ASKED_S, n=1)
    if _SHOT.search(what) and (n := when.last_ones(what)):  # both words stand only in what they have just asked for
        ids, what = {p["id"] for p in _last_shots(what, n)}, ""
    due = [n for n in m.notes(("promise",)) if n["due"]]
    still = f" Still set: {' '.join(tell(n, now) for n in due)}" if due else ""
    over = f"Nothing called off and nothing deleted, that is over already.{still or ' No reminder is set.'}"
    if _RINGS.search(what) and (hits := m.forget(what, limit=0)).get("ids"):  # "stop the egg timer", without its id
        if len(named := [n for n in due if n["id"] in hits["ids"]]) > 1:
            return (f"Nothing called off yet, there are {len(named)}: {' '.join(tell(n, now) for n in named)} Call it again "
                    "with the id and a word of the one that is meant.")
        if named:
            ids, what = {named[0]["id"]}, ""
        elif (notes := [h for h in hits["hits"] if h["id"][0] == "n"]) and all(h["due"] for h in notes):
            return over  # it had been called off just before, and everything about eggs was deleted for good (2026-12-25)
    if ids and len(off := [n for n in due if n["id"] in ids]) == len(ids):
        if day and len(off) == 1 and off[0]["every"]:
            return _leave_out(off[0], day, now)
        m.end(int(i[1:]) for i in ids)  # what was said around it stays
        like = [tell(n, now) for n in due if n["id"] not in ids and any(related(n["text"], o["text"]) for o in off)]
        gone = " ".join(n["text"] + (f" (every {n['every']})" if n["every"] else "") for n in off)
        return (f"Called off: {gone} Tell them." +
                (f" Still set, and you will say it then: {' '.join(like)}" if like else ""))
    would = m.forget(what, ids, limit=0)
    if (old := [h for h in would.get("hits", ()) if h["id"] in ids]) and all(h.get("due") and h["until"] for h in old):
        return over
    if ids and would.get("pictures") and asked and when.last_ones(asked[0]["text"]):
        newest, once = _last_shots(asked[0]["text"]), f"last {asked[0]['id']}"
        if newest and newest[0]["id"] not in ids and once not in m.shown[1]:  # of two he took the first, once (2026-12-25)
            _show(now, {newest[0]["id"], once})
            return ("Nothing deleted yet, that is not the last one. This is:\n" + tell(newest[0]) +
                    "\nCall forget again with the id of the one that is meant.")
    if not would["found"] or _SHOT.search(what) and would["ids"] <= {e["id"] for e in asked}:
        if _SHOT.search(what) and (last := m.events(("picture",), n=6)):  # "the picture of me": who knows what is on it
            _show(now, {p["id"] for p in last})
            return ("Nothing deleted yet, no memory has all these words. Your last pictures:\n" + "\n".join(map(tell, last)) +
                    "\nCall forget again with the id of the one that is meant.")
        return "There was nothing about that to forget." + still * bool(day)
    t, shown, upto = m.shown
    seen = READ_S < now - t < SURE_S and all(i in shown or i[0] == "e" and int(i[1:]) > upto for i in would["ids"])
    many = would["found"] > MANY
    if seen and (sure or ids) and not (many and not m.events(("heard",), since=t, n=1)):
        return delete(" ".join(ids) or what, sure=True)
    _show(now, would["ids"])
    if len(would["pictures"]) > 1 and not ids:
        return ("Nothing deleted yet. These pictures match:\n" + "\n".join(map(tell, would["pictures"][-6:])) +
                "\nCall forget again with the id of the one that is meant, or with sure=true if it is all of them.")
    hits, more = "\n".join(map(tell, would["hits"][:6])), would["found"] - 6
    one = next((h["id"] for h in would["hits"] if h.get("due") and not h["until"]), "")
    return (f"Nothing deleted yet. This would go for good:\n{hits}\n" + (f"and {more} more. " if more > 0 else "") +
            ("Ask them whether to delete all of that, and after their yes call forget again with sure=true." if many else
             "If they have asked for exactly that, call forget again with sure=true now, before you say a word. If not, leave "
             "it, and say nothing about it.") +
            (f" To call off just one reminder, give its id and a word of it (\"{one} ...\")." if one else ""))


def _last_shots(words: str, n: int = 1) -> list[dict]:
    """The last pictures or the last videos, whichever the words are about, or else just the last."""
    which = _SHOT.search(words)
    film = which and which[1].lower().startswith(("video", "film", "clip"))
    return [p for p in memory().events(("picture",), n=500)
            if not which or p["text"].startswith("took a video") == film][-n:]


def _leave_out(promise: dict, day: str, now: float) -> str:
    """"Do not wake me tomorrow": the alarm of every morning goes on after that."""
    if (t := when.that_day(day, promise["due"], now)) is None:
        return f"Nothing changed: {day!r} is not a day like \"tomorrow\", \"Friday\" or \"2026-12-31\"."
    if not when.comes_on(t, promise["due"], promise["every"]):
        return f"Nothing changed: on that day it does not come. It is due {when.spoken(promise['due'], now)}."
    n = memory().leave_out(promise, t)
    return (f"Left out on {datetime.fromtimestamp(t):%A}, and only then. It is due {when.spoken(n['due'], now)}, every "
            f"{n['every']}: {n['text']} Tell them.")


def _show(now: float, ids: set[str]) -> None:
    m = memory()
    t, shown, upto = m.shown
    if now - t > SURE_S:
        shown, upto = set(), max((int(e["id"][1:]) for e in m.events(n=1)), default=0)
    m.shown = now, shown | ids, upto


def delete(what: str, sure: bool = False) -> str:
    """Delete for good, without a second look unless it is a lot."""
    ids, what = _named(what)
    got = memory().forget(what, ids, limit=2000 if sure else MANY, shots=2000 if sure or ids else 1)
    if not got["found"]:
        return "There was nothing about that to forget."
    if not got["notes"] and not got["events"]:
        return f"Nothing deleted: {got['found']} memories match, for example: {'; '.join(map(tell, got['hits'][:3]))}"
    from tonypi.mind.legacy import scrub

    left, shots = scrub(got["texts"], what), pictures.forget(got["gone"])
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
         {"text": {**_S, "description": "One fact in one plain sentence, with names and real dates. For a reminder only what "
                                        "it is for: its time belongs in remind_at alone. Leave it out only when nothing but "
                                        "the time of a reminder changes."},
          "about": {**_S, "description": "\"human\", \"self\", \"home\" or the name of a person, place or thing."},
          "remind_at": {**_S, "description": "Only for a reminder, and without doing sums: how long from now, as \"10 "
                                             "minutes\" (or for one that is set \"5 more minutes\"), or the time, as "
                                             "\"18:30\", \"tomorrow 08:00\", \"Monday 08:00\" or \"2026-12-31T18:00\"."},
          "say": {**_S, "description": "Only for a reminder: the one short sentence you will say then (\"Your eggs are "
                                       "done.\"), without how long it took: that may change."},
          "every": {**_S, "description": "Only for a reminder that is to come again and again: \"day\", \"weekday\", "
                                         "\"week\", or a length like \"2 hours\"."},
          "wake": {"type": "boolean", "description": "true only for an alarm that is to wake them: then you call until they "
                                                     "answer."},
          "changes": {**_S, "description": "The id (n12) of a memory this corrects, if you saw one. For a reminder give its "
                                           "new remind_at, too, and of the rest only what is not the same as before. One day "
                                           "of a reminder that comes again you change like this as well, without `every`: "
                                           "the other days stay."}},
         (), remember),
    Tool("forget", "Delete memories for good, and the pictures and videos that belong to them, or call off a reminder by its "
         "id. Only when your human asks for exactly that: never for \"forget it\" or \"never mind\", and never to tidy up "
         "what is there twice.",
         {"what": {**_S, "description": "The words that name it, as few as possible (\"Wilhelmina\"). For one single thing, "
                                        "like a picture or a reminder: the id you saw with it and a word of it (\"n12 tea\")."},
          "day": {**_S, "description": "Only to leave out one day of a reminder that comes again and again, which goes on "
                                       "after that: \"tomorrow\", \"Friday\"."},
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

    def _remember(text: str = "", about: str = "human", remind_at: str = "", say: str = "", every: str = "",
                  wake: bool | None = None, changes: str = "") -> str:
        return call("remember", dict(text=text, about=about, remind_at=remind_at, say=say, every=every, wake=wake,
                                     changes=changes))

    def _forget(what: str, sure: bool = False, day: str = "") -> str:
        return call("forget", {"what": what, "sure": sure, "day": day})

    for name, fn in (("recall", _recall), ("remember", _remember), ("forget", _forget)):
        mcp.tool(name=name, description=TOOLS[name].description)(fn)
    return tuple(TOOLS)
