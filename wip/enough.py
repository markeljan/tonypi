"""He tells a story and is told to stop. Is he quiet then, and does "go on" bring him back to where he was? Four ways to tell him,
in real conversations held as text. No microphone, loudspeaker or body.

    uv run python wip/enough.py FILE [AT_ONCE] [ROUNDS]        FILE: a signed address (wss://...), good for 15 minutes

body: "your body is still" and then the word (as until 2026-12-23) | word: the word alone | tail: the word, and behind it that he is
quiet now and what they last heard of him | both: "your body is still", the word and the tail.
Everything he said goes to enough.jsonl beside FILE."""
import asyncio
import collections
import json
import re
import sys
import time
from pathlib import Path

sys.path[:0] = ["tools"]
import voice_check as vc  # noqa: E402

from tonypi.mind import models  # noqa: E402

STORIES = ("a bear who lost his hat", "a ship in a storm", "the last train home", "a clock that ran backwards", "a garden in winter")
STOPS = ("Stop.", "Teddy, stop.", "Stop it.", "That's enough.", "Stop.")
BODY = "<senses>You were told to stop, and your body is still. As soon as your human asks for a move, it moves again.</senses>"
TAIL = '<senses>You are quiet now: a word, or none. The last they heard of you was "{}".</senses>'
VERSIONS = ("body", "word", "tail", "both")
file = Path(sys.argv[1])
url = file.read_text().split()[0]
at_once = int(sys.argv[2]) if len(sys.argv) > 2 else 3
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 2


async def one(name, n, rows):
    brain = vc.Brain()
    talk = vc.make(brain, next(r for r in models.routes("voice") if r.via == "eleven"), url, None)
    do = talk._do
    talk._do = lambda tool, args: {k: v for k, v in do(tool, args).items() if tool != "stop" or k != "now"}
    speaker, on, says, call, said, calls = brain.audio.speaker, talk._on, talk.says, talk.call, [], []

    def noted(text):
        said.append(text)
        says(text)

    async def noted_call(call_id, tool, args):
        calls.append(tool)
        await call(call_id, tool, args)
    talk._on, talk.says, talk.call = on, noted, noted_call

    async def quiet(longest):
        t = time.monotonic()
        while time.monotonic() < t + longest and not talk.over.is_set():
            await asyncio.sleep(0.02)
            if not talk.calls and time.monotonic() > max(speaker.until, t + 2) + 1:
                return
    mic = asyncio.create_task(vc.microphone(brain.audio))
    try:
        await talk.start()
        for i, story in enumerate(STORIES):
            said.clear(), calls.clear()
            t = time.monotonic()
            await talk.tell(f"Tell me a long story about {story}, at least ten sentences. Do not ask me anything.")
            while speaker.until < t and time.monotonic() < t + 8:
                await asyncio.sleep(0.02)
            await asyncio.sleep(2.5 + 0.7 * ((i + n) % 4))
            stop, told = STOPS[(i + n) % len(STOPS)], " ".join(said)
            brain.now.pop("said", None)
            talk.interrupted()
            heard = " ".join(brain.now.get("said", [])[-1:]).removesuffix(" ...")
            if "top" in stop and name in ("body", "both"):
                await talk.tell(BODY, answer=False)
            said.clear(), calls.clear()
            await talk.tell(f"{stop} {TAIL.format(' '.join(heard.split()[-8:]))}" if name in ("tail", "both") else stop)
            await quiet(6)
            row = {"version": name, "stop": stop, "story": told, "heard": heard, "after": " ".join(said), "calls": list(calls)}
            talk.interrupted()
            said.clear()
            if i % 2 == 0:
                await talk.tell("Go on, please.")
                await quiet(3.5)
                row["on"] = " ".join(said)
                talk.interrupted()
                await talk.tell("Thank you, that is enough.")
                await quiet(3)
            rows.append(row)
            if talk.over.is_set():
                break
    except Exception as e:
        rows.append({"version": name, "error": f"{type(e).__name__}: {str(e)[:200]}"})
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


def same_start(a, b):
    """How many of his first words are the ones that the story began with."""
    a, b = (re.findall(r"[a-z']+", x.lower())[:12] for x in (a, b))
    return sum(w in a for w in b) / max(1, len(b))


async def main():
    rows, t0 = [], time.monotonic()
    for _ in range(rounds):
        await asyncio.gather(*(one(name, n, rows) for name in VERSIONS for n in range(at_once)))
    good = [r for r in rows if "error" not in r]
    print(f"{len(good)} stops in {time.monotonic() - t0:.0f} s; "
          f"{dict(collections.Counter(r['error'] for r in rows if 'error' in r)) or 'no errors'}")
    file.with_name("enough.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    for name in VERSIONS:
        mine = [r for r in good if r["version"] == name]
        long = [r for r in mine if len(r["after"].split()) > 8]
        on = [r for r in mine if "on" in r]
        if not mine:
            continue
        print(f"\n{name}: {len(mine)} stops, he goes on talking after {len(long)}, says nothing after {sum(not r['after'] for r in mine)}, "
              f"calls stop() at {sum('stop' in r['calls'] for r in mine)}; of {len(on)} times \"go on\" he begins with the story's first "
              f"words again {sum(same_start(r['story'], r['on']) > 0.6 for r in on)} times")
        print("  what he says: " + ", ".join(f"{k!r} {n}" for k, n in collections.Counter(r["after"][:60] for r in mine).most_common()))
        for r in long:
            print(f"  {r['stop']}  they had heard {r['heard'][-70:]!r}, then {r['after'][:120]!r}")
        for r in on:
            print(f"  go on: ...{r['heard'][-60:]!r} -> {r['on'][:90]!r}")


if __name__ == "__main__":
    asyncio.run(main())
