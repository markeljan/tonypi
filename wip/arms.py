"""Do his arms still talk along, and does a sign cost an extra sentence? Ordinary talk with the signs' text as it was before
and as it is now, in real conversations held as text. No microphone, loudspeaker or body.

    uv run python wip/arms.py FILE [AT_ONCE]        FILE: a signed address (wss://...), good for 15 minutes

Everything he said goes to arms.jsonl beside FILE."""
import asyncio
import collections
import json
import statistics
import sys
import time
from pathlib import Path

sys.path[:0] = ["tools"]
import voice_check as vc  # noqa: E402

from tonypi.mind import models  # noqa: E402
from tonypi.mind.memory import memory  # noqa: E402
from tonypi.voice.hands import SIGNS  # noqa: E402

TALK = ["Hello Teddy.", "I am back from work.", "Do you think there is life after death?", "I lost my keys again.",
        "What is the capital of Peru?", "I passed my exam today!", "Should I eat a third piece of cake?", "Do you like me?",
        "I will drive home now, I only had four beers.", "How many legs does a spider have?", "Is anybody going to win the lottery?",
        "Sorry that I was loud earlier.", "This is my neighbour Paul.", "Thank you, Teddy.", "Where is your power cable?",
        "Goodnight, Teddy."]
PLAIN = {"What is the capital of Peru?", "How many legs does a spider have?"}
NOW = ("It goes in front of the first\nsentence that you say anyway: never add a sentence to have a sign. Use one whenever it fits, but "
       "one in an answer at most,\nnot the same one twice in a row, and none for a plain fact. A move that you are asked for is `act`.")
WAS = ("Use one whenever it fits, but one\nin an answer at most, not the same one twice in a row, and none for a plain fact. It goes "
       "with your own words: a move that\nyou are asked for is `act`.")


def before(prompt):
    for new, old in ((NOW, WAS), ("you show where a thing is, on your left", "over there, on your left"),
                     ("you show where a thing is, on your right", "over there, on your right")):
        assert prompt.count(new) == 1, new
        prompt = prompt.replace(new, old)
    return prompt


VERSIONS = {"before": before, "now": lambda p: p}
file = Path(sys.argv[1])
url = file.read_text().split()[0]
at_once = int(sys.argv[2]) if len(sys.argv) > 2 else 4


async def one(name, change, rows):
    brain = vc.Brain()
    talk = vc.make(brain, next(r for r in models.routes("voice") if r.via == "eleven"), url, None)
    prompt = talk.prompt
    talk.prompt = lambda why="": change(prompt(why))
    speaker, on, call, now = brain.audio.speaker, talk._on, talk.call, {}

    async def noted_on(m):
        if m.get("type") == "audio":
            now.setdefault("first", time.monotonic())
        elif m.get("type") == "agent_response":
            now["raw"].append(m["agent_response_event"]["agent_response"])
        await on(m)

    def aside(move):
        if not move.startswith("talk_"):
            now["arms"].append([move, round(time.monotonic() - now.get("first", now["t"]), 2)])
        return 2.0

    async def noted_call(call_id, tool, args):
        now["acts"].append(f"{tool} {' '.join(str(v) for v in (args or {}).values())}".strip())
        await call(call_id, tool, args)
    talk._on, talk.call, talk.body.aside = noted_on, noted_call, aside
    talk.body.act = lambda move, **kw: aside(move)  # only his hands ask the body directly: a nod

    mic = asyncio.create_task(vc.microphone(brain.audio))
    try:
        now.update(version=name, t=time.monotonic(), raw=[], acts=[], arms=[])
        await talk.start()
        for line in TALK:
            now = {"version": name, "line": line, "t": time.monotonic(), "raw": [], "acts": [], "arms": []}
            t = now["t"]
            await talk.tell(line)
            while not talk.over.is_set():
                await asyncio.sleep(0.02)
                if not talk.calls and time.monotonic() > (speaker.until + 0.5 if speaker.until > t else t + 6):
                    break
            rows.append(now)
            if talk.over.is_set():
                break
    except Exception as e:
        rows.append({"version": name, "error": f"{type(e).__name__}: {str(e)[:200]}"})
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


async def main():
    for note in vc.NOTES:
        memory().note(note)
    rows, t0 = [], time.monotonic()
    await asyncio.gather(*(one(name, change, rows) for name, change in VERSIONS.items() for _ in range(at_once)))
    good = [r for r in rows if "error" not in r]
    print(f"{len(good)} answers in {time.monotonic() - t0:.0f} s; "
          f"{dict(collections.Counter(r['error'] for r in rows if 'error' in r)) or 'no errors'}")
    file.with_name("arms.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    for name in VERSIONS:
        mine = [r for r in good if r["version"] == name]
        some = [r for r in mine if any(c in SIGNS for c in "".join(r["raw"]))]
        if not mine:
            continue
        kinds = collections.Counter(c for r in some for c in "".join(r["raw"]) if c in SIGNS)
        late = [r for r in some if not any(c in SIGNS for c in " ".join(r["raw"]).strip()[:2])]
        parts = [r for r in mine if "\n\n" in " ".join(r["raw"]).strip()]
        words = [len(" ".join(r["raw"]).split()) for r in mine if r["raw"]]
        print(f"\n{name}: {len(mine)} answers, median {statistics.median(words or [0]):.0f} words; a sign in {len(some)} "
              f"({len(some) / len(mine):.0%}), {sum(r['line'] in PLAIN for r in some)} of them for a plain fact; not in front {len(late)}; "
              f"more than one {sum(sum(c in SIGNS for c in ''.join(r['raw'])) > 1 for r in some)}; in two paragraphs {len(parts)}, with "
              f"a sign {sum(r in some for r in parts)}; arms moved for {sum(bool(r['arms']) for r in some)}\n  "
              + ", ".join(f"{k} {n}" for k, n in kinds.most_common()))
        for line in TALK:
            of = [" ".join(r["raw"]).replace("\n", "/") + (f" [{', '.join(r['acts'])}]" if r["acts"] else "")
                  for r in mine if r["line"] == line]
            print(f"  {line}  " + " | ".join(o[:150] for o in of))


if __name__ == "__main__":
    asyncio.run(main())
