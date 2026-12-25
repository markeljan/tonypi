"""Who was that said to? A quick model reads what was said in the room and says how likely the last line was meant for him, 0 to 100.
Asked offline, with the conversations that others.py has written down: every line, whole and without its last two words.

    uv run python wip/whom.py OTHERS.jsonl [VERSION] [ROUTE ...]         ROUTE like claude:claude-haiku-5-5:low

"!" was for him, "-" for somebody else, "." was said to him but needs no answer. "sure": his name, an order or a stop is in it, so
nobody would have to ask."""
import collections
import json
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tonypi.companion import attention
from tonypi.mind import models

SYSTEM = """\
You judge who somebody is talking to. In a room stands Teddy, a small robot bear who hears, talks and moves. His microphone is
always open, so he also hears what people say to each other, into a phone or in a video call, and what a television says. You get
the last lines that he heard, with what he answered or did, and then a new line. How likely was the new line said to Teddy?

High, 85 to 100:
- It calls him by his name, or gives him an order that a small robot can carry out: move, look, talk, be quiet, take a picture.
- It asks him something: about himself, his body, what he sees, heard or did, the time, a fact, his opinion.
- It goes on with what he has just said or done, or somebody who talks only to him says one more thing, also about their own day.
Low, 0 to 15:
- One half of a phone or video call: an answer to a question that nobody in the room has asked, "can you hear me now?", a
  greeting or a goodbye to somebody who is not Teddy.
- People who talk to each other: about plans, other people, food, work, or things that only a person can do.
- Talk about Teddy: "he", "the robot", what he can do, how he was made.
- A television.

Once a call or a talk between people has begun, the next lines mostly belong to it, until somebody calls Teddy, tells him to do
something or asks him about himself. A new line that ends in "..." is still being said.
Answer with one number from 0 to 100 and nothing else."""
rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
version = sys.argv[2] if len(sys.argv) > 2 else "all"
routes = sys.argv[3:] or ["claude:claude-haiku-5-5:low"]
models._slots = threading.BoundedSemaphore(8)
talks = collections.defaultdict(list)
for r in rows:
    if r.get("version") == version:
        talks[r["scene"], r["n"]].append(r)
first = min((n for _, n in talks), default=0)
asked = []
for (scene, n), lines in talks.items():
    if n != first:
        continue
    for i, r in enumerate(lines):
        before = []
        for b in lines[max(0, i - 8):i]:
            before.append(f"Heard: {b['line']}")
            if b["answered"]:
                before.append(f"Teddy: {b['said'] or '(does it)'}")
        words = r["line"].split()
        for how, text in (("whole", r["line"]), *([("so far", " ".join(words[:-2]) + " ...")] if len(words) >= 5 else [])):
            prompt = "\n".join(["The last lines:", *(before or ["(nothing yet)"]), "", f"The new line: {text}"])
            sure = attention.called(text) or attention.commands(text) or bool(attention.STOP_ANY.search(text))
            asked.append((scene, r, how, text, prompt, sure))
print(f"{len(asked)} questions from {len({s for s, *_ in asked})} conversations")
scores = {}
for route in routes:
    models.JOBS["whom"] = models._routes(route)

    def one(q):
        t = time.monotonic()
        try:
            got = models.ask(q[4], job="whom", system=SYSTEM, timeout=60).strip()
        except Exception as e:
            got = f"error {type(e).__name__}"
        n = re.search(r"\d+", got)
        return (int(n[0]) if n and not got.startswith("error") else None), time.monotonic() - t, got
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(one, asked))
    scores[route] = [n for n, *_ in got]
    odd = [text[:60] for n, _, text in got if n is None or not text.isdigit()]
    print(f"\n## {route}: {statistics.median(t for _, t, _ in got):.2f} s each (median); not a bare number: {len(odd)} {odd[:5]}")
    for how in ("whole", "so far"):
        for only in ("all lines", "only where nobody is sure"):
            mine, other = ([n for n, q in zip(scores[route], asked) if n is not None and q[2] == how and q[1]["whom"] == mark
                            and not (q[5] and only != "all lines")] for mark in "!-")
            print(f"{how}, {only}: " + ", ".join(
                f"below {t}: {sum(n < t for n in mine)}/{len(mine)} for him, {sum(n < t for n in other)}/{len(other)} for others"
                for t in (10, 20, 30, 50)))
print("\n## every line: mark, whole or so far, sure, the engine, whether he answered, " + ", ".join(routes))
for i, (scene, r, how, text, _, sure) in enumerate(asked):
    print(r["whom"], how[0], "sure" if sure else "    ", f"{r['judged']:5} {r['p']:.2f}", "A" if r["answered"] else "-",
          *(f"{'?' if scores[x][i] is None else scores[x][i]:>3}" for x in routes), f"{scene}: {text}")
