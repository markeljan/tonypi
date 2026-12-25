"""The same requests in several talks, side by side: lefts.py FOLDER... (each with a choice.jsonl). In brackets the truth: how
long each timer has left at that moment, and the time."""
import json
import sys
from pathlib import Path

talks = {Path(d).name: [json.loads(x) for x in (Path(d) / "choice.jsonl").read_text().splitlines()] for d in sys.argv[1:]}
for i, row in enumerate(next(iter(talks.values()))):
    print(row.get("line", row))
    for name, rows in talks.items():
        r = rows[i] if i < len(rows) else {}
        if "line" not in r:
            print(f"  {name} {r}")
            continue
        left = " ".join(f"{k} {s // 60}:{s % 60:02}" for k, s in r["left"].items())
        does = " ".join(f"[{a[:150]}]" for _, a in r["acts"] if a.startswith(("remember(", "forget(", "volume(", "! ")))
        says = " | ".join(s.replace("\n", " / ") for _, s in r["says"])
        print(f"  {name} [{left or '-'} | {r['at']}] {(r['sound'] or [0])[0]:.2f} \"{says}\" {does}")
