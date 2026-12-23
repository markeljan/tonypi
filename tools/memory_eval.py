"""Measure Teddy's memory on LongMemEval (https://github.com/xiaowu0162/LongMemEval): months of chats, then a question.

    uv run python tools/memory_eval.py find DATA.json              # does recall() find the right sessions? no model
    uv run python tools/memory_eval.py answer DATA.json --n 40     # whole system: observe, recall, answer, judge

DATA.json is longmemeval_s_cleaned.json. `find` compares recall() with the plain full-text search it replaced. `answer`
reads every chat with the observer (job "note"), answers from working memory plus recall() (job "ask") and has another
call judge the answer; `--old` answers the same questions from the old search alone. Results: docs/MIND.md.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import random
import re
import sqlite3
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from tonypi.mind import observer
from tonypi.mind.memory import Memory, clean, tell
from tonypi.mind.models import ask

VERDICT = {"type": "object", "properties": {"correct": {"type": "boolean"}}, "required": ["correct"],
           "additionalProperties": False}
ANSWER = ("You are Teddy, and this is your memory. Answer your human's question from it in one or two sentences. Work out "
          "dates and counts step by step before you answer. When something changed, the newest holds. If the memory does "
          "not contain the answer, say that you do not know. Give only the answer.")
JUDGE = ("You compare an answer with the correct one. It is correct when it contains the right information, in any words; "
         "being off by one in a number of days, weeks or months is fine. When the correct answer says the information was "
         "never given, the answer is right if it says so or says it does not know. When the correct answer describes what "
         "a good personal reply takes into account, the answer is right if it uses that, even in part.")


def when(s: str) -> float:
    return datetime.strptime(re.sub(r"\s*\(\w+\)\s*", " ", s), "%Y/%m/%d %H:%M").timestamp()


def fill(q: dict, folder: str) -> tuple[Memory, dict[int, str]]:
    """The chats of one question as events: {event id: session id}."""
    m, of = Memory(Path(folder, "memory.sqlite")), {}
    order = sorted(zip(q["haystack_dates"], q["haystack_session_ids"], q["haystack_sessions"], strict=True),
                   key=lambda x: when(x[0]))
    with m.writing() as db:
        for date, sid, turns in order:
            for i, turn in enumerate(turns):
                t = when(date) + 20 * i
                cur = db.execute("INSERT INTO events (t, kind, text, t_last) VALUES (?, ?, ?, ?)",
                                 (t, "heard" if turn["role"] == "user" else "said", clean(turn["content"], 4000), t))
                of[cur.lastrowid] = sid
    return m, of


def old_recall(m: Memory, query: str, k: int) -> list[dict]:
    """The search this memory replaced (brain/recall.py until December 2026): all words, else any, by bm25."""
    ws = re.findall(r"\w+", query.lower())[:12]
    for op in (" AND ", " OR "):
        rows = m.db.execute("SELECT events.* FROM events_fts JOIN events ON events.id = events_fts.rowid "
                            "WHERE events_fts MATCH ? ORDER BY bm25(events_fts), t DESC LIMIT ?",
                            (op.join(f'"{w}"*' for w in ws), k)).fetchall()
        if rows:
            return [{"id": f"e{r['id']}", **{x: r[x] for x in ("kind", "t", "text")}} for r in rows]
    return []


def find_one(q: dict) -> dict:
    with tempfile.TemporaryDirectory() as d:
        m, of = fill(q, d)
        now, want, out = when(q["question_date"]), set(q["answer_session_ids"]), {"type": q["question_type"]}
        for name, search in (("new", lambda k: m.recall(q["question"], k, now=now)),
                             ("old", lambda k: old_recall(m, q["question"], k))):
            t0 = time.perf_counter()
            hits = search(10)
            out[f"{name}_ms"] = (time.perf_counter() - t0) * 1000
            got = [of[int(h["id"][1:])] for h in hits]
            for k in (5, 10):
                out[f"{name}_any@{k}"] = bool(want & set(got[:k]))
                out[f"{name}_all@{k}"] = want <= set(got[:k])
        m.close()
        return out


def answer_one(q: dict, old: bool) -> dict:
    t0 = time.time()
    with tempfile.TemporaryDirectory() as d:
        m, _ = fill(q, d)
        now = when(q["question_date"])
        if old:
            memory = "\n".join(f"- {datetime.fromtimestamp(h['t']):%Y-%m-%d} "
                               f"{'human' if h['kind'] == 'heard' else 'you'}: {h['text'][:300]}"
                               for h in old_recall(m, q["question"], 8))
        else:
            while m.backlog()[0]:
                t = m.unnoted(max_chars=1)[0]["t"]
                last = m.unnoted()[-1]["t"]
                for attempt in range(3):
                    try:
                        observer.observe(m, now=max(t, last) + 60)
                        break
                    except Exception as e:
                        if attempt == 2:
                            raise
                        print("again:", str(e)[:200], file=sys.stderr)
            memory = m.working(budget=24_000, now=now, talk=0) + "\n\n## What comes to mind\n" + "\n".join(
                "- " + tell(h, now) for h in m.recall(q["question"], 12, now=now))
        said = ask(f"# Memory\n\n{memory}\n\n# Now\n\nIt is {datetime.fromtimestamp(now):%A %d %B %Y, %H:%M}. Your human "
                   f"asks: {q['question']}", job="ask", system=ANSWER, timeout=240)
        ok = ask(f"Question: {q['question']}\n\nCorrect answer: {q['answer']}\n\nAnswer to judge: {said}",
                 schema=VERDICT, job="judge", system=JUDGE, timeout=240)["correct"]
        notes = len(m.notes())
        m.close()
    return {"id": q["question_id"], "type": q["question_type"], "ok": ok, "question": q["question"],
            "want": str(q["answer"]), "said": said, "notes": notes, "memory_chars": len(memory),
            "s": round(time.time() - t0)}


def sample(data: list[dict], n: int, seed: int) -> list[dict]:
    """n questions, the types in the proportions of the whole set."""
    by = collections.defaultdict(list)
    for q in sorted(data, key=lambda q: q["question_id"]):
        by["abstention" if q["question_id"].endswith("_abs") else q["question_type"]].append(q)
    rng, out = random.Random(seed), []
    for qs in by.values():
        out += rng.sample(qs, max(1, round(n * len(qs) / len(data))))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["find", "answer"])
    p.add_argument("data", type=Path)
    p.add_argument("--n", type=int, default=0, help="questions (0: all)")
    p.add_argument("--old", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    data = json.loads(a.data.read_text())
    if a.n:
        data = sample(data, a.n, a.seed)
    if a.what == "find":
        with cf.ProcessPoolExecutor(a.jobs) as pool:
            rows = list(pool.map(find_one, data, chunksize=4))
        rows = [r for r, q in zip(rows, data, strict=True) if not q["question_id"].endswith("_abs")]
        for name in ("old", "new"):
            line = [f"{name}: " + "  ".join(f"{m} {100 * sum(r[f'{name}_{m}'] for r in rows) / len(rows):.1f}%"
                                            for m in ("any@5", "any@10", "all@5", "all@10"))]
            ms = sorted(r[f"{name}_ms"] for r in rows)
            print(*line, f" {ms[len(ms) // 2]:.1f} ms")
        for t in sorted({r["type"] for r in rows}):
            of = [r for r in rows if r["type"] == t]
            print(f"  {t:28s} n={len(of):3d}  all@10 old {100 * sum(r['old_all@10'] for r in of) / len(of):5.1f}%  "
                  f"new {100 * sum(r['new_all@10'] for r in of) / len(of):5.1f}%")
        return
    done = []
    with cf.ThreadPoolExecutor(a.jobs) as pool:
        for f in cf.as_completed([pool.submit(answer_one, q, a.old) for q in data]):
            try:
                r = f.result()
            except (Exception, sqlite3.Error) as e:
                print("failed:", str(e)[:300], file=sys.stderr)
                continue
            done.append(r)
            if a.out:
                with a.out.open("a") as fh:
                    fh.write(json.dumps({**r, "old": a.old}, ensure_ascii=False) + "\n")
            print(f"{len(done)}/{len(data)} {'ok   ' if r['ok'] else 'WRONG'} {r['type']} {r['s']} s", flush=True)
    by = collections.defaultdict(list)
    for r in done:
        by["abstention" if r["id"].endswith("_abs") else r["type"]].append(r["ok"])
    print(json.dumps({"old": a.old, "right": sum(r["ok"] for r in done), "of": len(done),
                      "by_type": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by.items())}}))


if __name__ == "__main__":
    main()
