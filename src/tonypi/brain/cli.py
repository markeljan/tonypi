"""`tony`: Tony's memory, goals and autonomy from the shell (for the brain's own threads and for us).

  tony memory                                   the snapshot a new thread gets
  tony recall QUESTION [--limit N]              search everything he remembers; times work too ("the rug last Tuesday")
  tony remember [--kind K] [--about WHO] [--replaces nID] [--at TIME --say WORDS [--every day] [--wake]] TEXT
                                                K: owner (default), home, body, lesson; --at makes it a reminder
  tony forget WORDS [--sure]                    delete for good
  tony journal [--kind K] TEXT                  something I did: task goal learn code note
  tony history [--today] [--days N]             what happened, in order
  tony diary [--days N]                         one line for each day
  tony sleep                                    read what is new and tidy the memory now (happens by itself at night)
  tony goal list [--all] | show ID | add TITLE [...] | update ID [...] | note ID TEXT | done ID [EVIDENCE]
            | drop ID [WHY] | block ID REASON | activate ID | pause ID
  tony inbox [add TEXT | take]
  tony say TEXT                                 speak through tonypi-voice
  tony volume [softer | louder | whisper | normal | PERCENT]   how loud, 50 is normal
  tony autonomy status | wander [MIN] | dream | stop | now | pause [MIN] | resume | body-pause [MIN]
  tony models                                   which model does which job, and what is missing
Add --json (after the subcommand) for machine output where it applies.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from tonypi.brain import store
from tonypi.mind import tools
from tonypi.mind.memory import memory, tell

# What the brain can file with `tony remember`: kind, about, and what it rests on.
KINDS = {"owner": ("fact", "human", "owner"), "fact": ("fact", "human", "owner"), "home": ("fact", "home", "seen"),
         "body": ("fact", "self", "felt"), "lesson": ("lesson", "self", "felt")}


def _ts(t: float) -> str:
    return time.strftime("%m-%d %H:%M", time.localtime(t)) if t else "-"


def _out(args, data, text: str) -> None:
    print(json.dumps(data, ensure_ascii=False) if getattr(args, "json", False) else text)


def _goal_detail(g: dict) -> str:
    lines = [store.goal_line(g)]
    for k in ("why", "success", "next_step", "blocked_on"):
        if g.get(k):
            lines.append(f"  {k}: {g[k]}")
    lines.append(f"  attempts: {g.get('attempts', 0)}  last_worked: {_ts(g.get('last_worked', 0))}"
                 + (f"  rung: {g['rung']}" if g.get("rung") else ""))
    if g.get("evidence"):
        lines.append("  evidence: " + "; ".join(map(str, g["evidence"])))
    lines += [f"  note {_ts(n.get('t', 0))}: {n.get('text', '')}" for n in g.get("notes") or []]
    return "\n".join(lines)


def cmd_goal(args) -> int:
    a = args.action
    if a == "list":
        goals = store.list_goals(None if args.all else ("active", "proposed", "paused", "blocked"))
        _out(args, goals, "\n".join(store.goal_line(g) for g in goals) or "no goals")
        return 0
    if a == "add":
        gid = store.add_goal(" ".join(args.text), why=args.why or "", origin="owner" if args.owner else "self",
                             priority=args.priority, success=args.success or "", next_step=args.next_step or "",
                             needs_body=args.body, **({"state": args.state} if args.state else {}))
        _out(args, {"id": gid}, gid)
        return 0
    if not args.text:
        print("goal id needed", file=sys.stderr)
        return 2
    gid, rest = args.text[0], " ".join(args.text[1:])
    if a == "show":
        g = store.get_goal(gid)
        if g is None:
            print(f"no goal {gid}", file=sys.stderr)
            return 1
        _out(args, g, _goal_detail(g))
        return 0
    if a == "note":
        g = store.note_goal(gid, rest)
    elif a == "update":
        fields = {k: getattr(args, k) for k in ("title", "why", "success", "next_step", "state", "priority",
                                                "blocked_on", "evidence") if getattr(args, k) is not None}
        if args.body is not None:
            fields["needs_body"] = args.body
        if not fields:
            print("nothing to update", file=sys.stderr)
            return 2
        g = store.update_goal(gid, **fields)
    else:
        state = {"done": "done", "drop": "dropped", "block": "blocked", "activate": "active", "pause": "paused"}[a]
        fields = {"state": state}
        if a == "block":
            fields["blocked_on"] = rest or "unspecified"
        elif rest and a == "done":
            fields["evidence"] = rest
        if rest and a in ("drop", "pause"):
            store.note_goal(gid, f"{a}: {rest}")
        g = store.update_goal(gid, **fields)
    _out(args, g, store.goal_line(g))
    return 0


def cmd_autonomy(args) -> int:
    now = time.time()
    a = args.action
    if a == "pause":
        store.set_autonomy(paused_until=now + 60 * (args.minutes or 60), run_now=False)
    elif a == "resume":
        with store.locked():
            if store.autonomy_state()["dream_mode"] == "until-stop":
                store.set_autonomy(paused_until=0)  # resuming simulations must leave his body paused
            else:
                store.set_autonomy(paused_until=0, body_paused_until=0)
    elif a == "now":
        store.set_autonomy(paused_until=0, run_now=True)
    elif a == "wander":
        store.set_autonomy(paused_until=0, run_now=True, wander_until=now + 60 * (args.minutes or store.WANDER_MIN))
    elif a == "dream":  # local simulations, instead of a timed wander. A pause stays as it is
        store.set_autonomy(dream_mode="until-stop", run_now=False, wander_until=0, stop_at=now)
    elif a == "stop":  # the wandering, or when he does not wander, the dreams
        st = store.autonomy_state()
        wanders = st["run_now"] or st["wander_until"] > now
        store.set_autonomy(dream_mode=st["dream_mode"] if wanders else "off", run_now=False, wander_until=0, stop_at=now)
    elif a == "body-pause":
        store.set_autonomy(body_paused_until=now + 60 * (args.minutes or 30))
    if a in ("dream", "stop", "pause", "resume"):
        from tonypi.core import bus

        bus.publish("dream.control")
    st = store.autonomy_state()

    def left(k: str) -> int:
        return max(0, int((st.get(k, 0) - now) / 60))

    text = (f"dreams: {st['dream_mode']}  wander: {left('wander_until')} min  "
            f"paused: {left('paused_until')} min  body paused: {left('body_paused_until')} min  "
            f"run_now: {st['run_now']}  today: {st['sessions_today']} sessions, {st['tokens_today'] // 1000}k tokens  "
            f"last end: {_ts(st['last_session_end'])}")
    _out(args, st, text)
    return 0


def cmd_say(args) -> int:
    from tonypi.voice.client import VoiceClient

    try:
        said = VoiceClient(timeout=6).say(" ".join(args.text).strip())
    except (OSError, RuntimeError) as e:
        print(f"not said: {e}", file=sys.stderr)
        return 1
    print("ok" if said else "not yet: he says it as soon as nobody is talking")
    return 0


def cmd_volume(args) -> int:
    from tonypi.voice.client import VoiceClient

    to = args.to.rstrip("%")
    if not (to.isdigit() or to in ("", "softer", "louder", "whisper", "normal")):
        print(f"error: {args.to}: softer, louder, whisper, normal or a number", file=sys.stderr)
        return 1
    try:
        now = VoiceClient(timeout=6).call("volume", **({"percent": int(to)} if to.isdigit() else {"to": to}))
    except (OSError, RuntimeError) as e:
        print(f"no answer: {e}", file=sys.stderr)
        return 1
    print(f"{now['percent']} percent" + (f", before {now['was']}" if now["was"] != now["percent"] else ""))
    return 0


def cmd_remember(args) -> int:
    text = " ".join(args.text)
    if args.at:
        said = tools.call("remember", {"text": text, "about": args.about or "human", "remind_at": args.at,
                                       "say": args.say or text,
                                       "every": args.every, "wake": args.wake})
        print(said)
        return int(not said.startswith("Noted"))
    kind, about, source = KINDS[args.kind]
    print(f"n{memory().note(text, kind, args.about or about, weight=4, source=source,
                            replaces=[int(x.lstrip('n')) for x in args.replaces])}")
    return 0


def cmd_history(args) -> int:
    midnight = time.mktime((*time.localtime()[:3], 0, 0, 0, 0, 0, -1))
    events = memory().events(since=midnight - 86400 * (0 if args.today else max(1, args.days) - 1), n=args.limit)
    _out(args, events, "\n".join(f"{_ts(e['t'])} [{e['kind']}] {e['text'][:400]}" for e in events) or "nothing yet")
    return 0


def cmd_sleep(args) -> int:
    from tonypi.mind import observer

    while (read := observer.observe()) is not None:
        print("read:", json.dumps(read))
    print("slept:", json.dumps(observer.sleep(), ensure_ascii=False))
    return 0


def cmd_models(args) -> int:
    """As the voice service sees it: it has the keys and knows what failed lately. Else as this shell does."""
    from tonypi.mind.models import status
    from tonypi.voice.client import VoiceClient

    try:
        jobs = VoiceClient(timeout=5).call("models")["jobs"]
    except (OSError, RuntimeError):
        jobs = status()

    def line(r: dict) -> str:
        state = r["missing"] or (f"rests: {r['resting']}" if r["resting"] else f"{r['seconds']:.1f} s" if r["seconds"] else "")
        return r["route"] + (f" ({state})" if state else "")
    _out(args, jobs, "\n".join(f"{j['job']:6s} " + ", ".join(map(line, j["routes"])) for j in jobs))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tony", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    js = argparse.ArgumentParser(add_help=False)
    js.add_argument("--json", action="store_true")

    sub.add_parser("memory", help="print the memory snapshot").add_argument("--max-chars", type=int, default=8000)
    r = sub.add_parser("remember", help="keep a fact, or set a reminder")
    r.add_argument("--kind", choices=KINDS, default="owner")
    r.add_argument("--about", help="human, self, home, or the name of a person, place or thing")
    r.add_argument("--replaces", nargs="*", default=[], help="ids (n12) of memories this makes untrue")
    r.add_argument("--at", default="", help="reminder: \"18:30\", \"tomorrow 08:00\", 2026-12-31T18:00, or \"10 minutes\"")
    r.add_argument("--every", default="", help="a reminder that comes again: day, weekday, week or \"2 hours\"")
    r.add_argument("--say", default="", help="reminder: the sentence to say then")
    r.add_argument("text", nargs="+")
    r.add_argument("--wake", action="store_true", help="an alarm: he calls until somebody answers")
    f = sub.add_parser("forget", help="delete memories for good")
    f.add_argument("--sure", action="store_true", help="also when many match")
    f.add_argument("text", nargs="+")
    j = sub.add_parser("journal", help="add a journal line")
    j.add_argument("--kind", default="note")
    j.add_argument("text", nargs="+")

    g = sub.add_parser("goal", parents=[js], help="the goal ledger")
    g.add_argument("action", choices=["list", "show", "add", "update", "note", "done", "drop", "block", "activate",
                                      "pause"])
    g.add_argument("text", nargs="*", help="TITLE for add; ID [TEXT] otherwise")
    g.add_argument("--all", action="store_true", help="list: include done and dropped")
    g.add_argument("--owner", action="store_true", help="add: the owner asked for it (starts active)")
    g.add_argument("--body", action=argparse.BooleanOptionalAction, default=None, help="needs the body")
    g.add_argument("--priority", type=int, default=None, help="1 (highest) to 5")
    g.add_argument("--state", choices=store.STATES)
    for opt in ("--title", "--why", "--success", "--next-step", "--blocked-on", "--evidence"):
        g.add_argument(opt)

    rc = sub.add_parser("recall", parents=[js], help="search everything he remembers")
    rc.add_argument("query", nargs="+")
    rc.add_argument("--limit", type=int, default=8)

    ib = sub.add_parser("inbox", parents=[js], help="things to tell the owner")
    ib.add_argument("action", nargs="?", choices=["list", "add", "take"], default="list")
    ib.add_argument("text", nargs="*")

    sy = sub.add_parser("say", help="speak through the voice service")
    sy.add_argument("text", nargs="+")

    vo = sub.add_parser("volume", help="how loud he talks and plays")
    vo.add_argument("to", nargs="?", default="", help="softer, louder, whisper, normal, or percent (50 is normal)")

    au = sub.add_parser("autonomy", parents=[js], help="the autonomy scheduler's switches")
    au.add_argument("action", nargs="?", default="status",
                    choices=["status", "wander", "dream", "stop", "now", "pause", "resume", "body-pause"])
    au.add_argument("minutes", nargs="?", type=float)

    h = sub.add_parser("history", parents=[js], help="what happened, in order")
    h.add_argument("--today", action="store_true")
    h.add_argument("--days", type=int, default=2)
    h.add_argument("--limit", type=int, default=60)
    dy = sub.add_parser("diary", help="one line for each day")
    dy.add_argument("--days", type=int, default=14)
    sub.add_parser("sleep", help="read what is new and tidy the memory now")
    sub.add_parser("models", parents=[js], help="which model does which job")

    args = p.parse_args(argv)
    try:
        if args.cmd == "memory":
            print(store.memory_snapshot(args.max_chars))
        elif args.cmd == "remember":
            return cmd_remember(args)
        elif args.cmd == "forget":
            print(tools.delete(" ".join(args.text), args.sure))
        elif args.cmd == "journal":
            store.journal(args.kind, " ".join(args.text))
            print("ok")
        elif args.cmd == "goal":
            if args.action == "add" and args.priority is None:
                args.priority = 2 if args.owner else 3
            return cmd_goal(args)
        elif args.cmd == "recall":
            hits = memory().recall(" ".join(args.query), args.limit, touch=True)
            _out(args, hits, "\n".join(map(tell, hits)) or "no matches")
        elif args.cmd == "inbox":
            if args.action == "add":
                n = store.inbox_add(" ".join(args.text))
                _out(args, {"queued": n}, f"{n} queued")
            else:
                items = store.inbox_take() if args.action == "take" else store.inbox_list()
                _out(args, items, "\n".join(f"- {x}" for x in items) or "inbox empty")
        elif args.cmd == "say":
            return cmd_say(args)
        elif args.cmd == "volume":
            return cmd_volume(args)
        elif args.cmd == "autonomy":
            return cmd_autonomy(args)
        elif args.cmd == "diary":
            days = memory().notes(("day",))[-args.days:]
            print("\n".join(f"{time.strftime('%a %d %b', time.localtime(d['t']))}: {d['text']}" for d in days) or "empty")
        elif args.cmd in ("history", "sleep", "models"):
            return {"history": cmd_history, "sleep": cmd_sleep, "models": cmd_models}[args.cmd](args)
    except (KeyError, ValueError) as e:
        print(f"error: {e.args[0] if e.args else e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
