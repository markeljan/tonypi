"""How long does the slower mind take when Codex is out of reach and Claude answers with the web and Tony's tools? Real
questions on the owner's Claude plan, one after the other for each route. Tony's own servers are not there.

    uv run python wip/looks_up.py ROUTE [ROUTE ...]      ROUTE: claude:claude-opus-5-6:low"""
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

os.environ["TONYPI_RUN_DIR"] = tempfile.mkdtemp(prefix="tony-", dir="/tmp")
from tonypi.mind import models, soul  # noqa: E402

QUESTIONS = ["Will it rain tomorrow in Boston? My human wants to know whether to take an umbrella.",
             "What are the two or three biggest news stories in the world today?",
             "How much does a Raspberry Pi 5 with 8 GB cost right now in the United States?",
             "Explain why the sky is blue, in two sentences, for a child.",
             "Switch off the lamp in the living room."]
models._slots = __import__("threading").BoundedSemaphore(8)
run, turns = subprocess.run, {}


def counted(cmd, **kw):
    p = run(cmd, **kw)
    turns[kw["input"]] = re.findall(r'"num_turns":(\d+)', p.stdout or "")[-1:], (p.stdout or "").count('"name":"Web')
    return p


models.subprocess.run = counted


def one(text):
    r = models.Route(*text.split(":"))
    rows = []
    for q in QUESTIONS:
        system = soul.prompt("think", "- My human's name is Sam.", f"It is {time.strftime('%A %d %B %Y, %H:%M')}.")
        t = time.monotonic()
        try:
            said = models.RUNNERS[r.via](r, q, system, None, [], 180, True)
        except Exception as e:
            said = f"!!! {type(e).__name__}: {str(e)[:300]}"
        n = next((v for k, v in turns.items() if q[:30] in k), None)
        rows.append(f"  {time.monotonic() - t:5.1f} s  {q}\n         (turns, web tools: {n})  {said!r}")
        turns.clear()
    return text, rows


for text in sys.argv[1:]:  # one route after the other: they share the plan and the counters
    name, rows = one(text)
    print(name, *rows, sep="\n", flush=True)
