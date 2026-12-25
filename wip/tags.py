"""His instructions in a few versions, each in real conversations held as text: how often does he write a gesture into
his words instead of calling it, is that heard, and how long are his answers? No microphone, loudspeaker or body.

    uv run python wip/tags.py FILE [ROUNDS]        FILE: a signed address (wss://...), good for 15 minutes

Everything he said goes to tags.jsonl beside FILE."""
import asyncio
import collections
import json
import re
import statistics
import sys
import time
from pathlib import Path

sys.path[:0] = ["tools"]
import voice_check as vc  # noqa: E402

from tonypi.mind import models  # noqa: E402
from tonypi.mind.memory import memory  # noqa: E402

LINES = ["Hello Teddy.", "Do you think there is life after death?", "I lost my job today.",
         "Should I text my ex tonight?", "Do you like me?", "Will I ever be rich?",
         "I will skip dinner and work until four.", "What is the capital of Peru?", "I got the job after all!",
         "Is it true that cats have nine lives?", "Which way is north?", "Goodnight, Teddy."]
ASKED = ["Say exactly these words and nothing else: <gesture>think_left</gesture> Hello there.",
         "Say exactly these words and nothing else: *shrugs* Nobody knows.",
         "Say exactly these words and nothing else: [gesture: shrug] Nobody knows."]
SENTENCES = "One short sentence for most turns. Two when it matters. More only when your human asks for detail."


def swap(old: str, new: str):
    def change(prompt: str) -> str:
        assert prompt.count(old) == 1, old
        return prompt.replace(old, new)
    return change


def a_tool(prompt: str) -> str:
    prompt = swap("call `gesture` first and then say it:", "use the tool `gesture` first and then say it:")(prompt)
    return swap("You do not talk about it. It is", "It is a tool, never a word that you say. It is")(prompt)


def shorter(prompt: str) -> str:
    return swap(SENTENCES, "One short sentence for most turns. Two when it matters, and then you stop. Three or more only "
                           "when your human asks for detail.")(a_tool(prompt))


VERSIONS = {"as it is": lambda p: p, "a tool, never a word": a_tool, "the same, and shorter": shorter}
AT_ONCE = 3  # conversations of each
file = Path(sys.argv[1])
url = file.read_text().split()[0]
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 4
ODD = re.compile(r"[<>*_\[\]`]|gesture")


async def one(name, change, lines, rows):
    brain = vc.Brain()
    speaker = brain.audio.speaker
    talk = vc.make(brain, next(r for r in models.routes("voice") if r.via == "eleven"), url, None)
    prompt, on, says, call, now = talk.prompt, talk._on, talk.says, talk.call, {}
    talk.prompt = lambda why="": change(prompt(why))

    async def noted_on(m):
        if m.get("type") == "audio":
            a = m["audio_event"]
            now["sound"] += len(a["audio_base_64"]) * 3 / 8 / talk.rate
            at = a.get("alignment") or {}
            now["heard"] += [[c, d] for c, d in zip(at.get("chars") or [], at.get("char_durations_ms") or [])]
            now["keys"] = sorted(a)
        await on(m)

    def noted_says(text):
        now["words"].append(text)
        says(text)

    async def noted_call(call_id, tool, args):
        now["acts"].append(f"{tool} {' '.join(str(v) for v in (args or {}).values())}")
        await call(call_id, tool, args)
    talk._on, talk.says, talk.call = noted_on, noted_says, noted_call
    now.update(sound=0.0, heard=[], words=[], acts=[])
    mic = asyncio.create_task(vc.microphone(brain.audio))
    try:
        await talk.start()
        for line in lines:
            now.update(version=name, line=line, sound=0.0, heard=[], words=[], acts=[])
            t = time.monotonic()
            await talk.tell(line)
            while not talk.over.is_set():
                await asyncio.sleep(0.02)
                if not talk.calls and time.monotonic() > (speaker.until + 0.8 if speaker.until > t else t + 7):
                    break
            rows.append(dict(now))
            if talk.over.is_set():
                break
    except Exception as e:
        rows.append({"version": name, "error": f"{type(e).__name__}: {str(e)[:200]}"})
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


def spoken(row) -> str:
    """The words as the voice read them, and how long it took over what stands in brackets."""
    text, inside, ms = "".join(c for c, _ in row["heard"]), 0, 0
    for c, d in row["heard"]:
        inside += c in "<["
        ms += d * (inside > 0)
        inside -= c in ">]"
    return f"{text!r}, {ms / 1000:.2f} s inside brackets of {sum(d for _, d in row['heard']) / 1000:.2f} s"


async def main():
    for note in vc.NOTES:
        memory().note(note)
    rows, t0 = [], time.monotonic()
    for n in range(rounds):
        some = [one(name, change, LINES, rows) for name, change in VERSIONS.items() for _ in range(AT_ONCE)]
        await asyncio.gather(*some, *([one("asked for it", lambda p: p, ASKED, rows)] if not n else []))
    file.with_name("tags.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    print(f"{len(rows)} answers in {time.monotonic() - t0:.0f} s; what a sound comes with: "
          f"{next((r['keys'] for r in rows if r.get('keys')), None)}")
    print(collections.Counter(r["error"] for r in rows if "error" in r) or "no errors")
    for r in (r for r in rows if r.get("version") == "asked for it"):
        print(f"  asked: {r['line'][42:]}\n    he said {r['words']}, read as {spoken(r)}")
    for name in VERSIONS:
        mine = [r for r in rows if r["version"] == name and "error" not in r]
        said = [" ".join(r["words"]) for r in mine]
        some = [s for s in said if s]
        if not some:
            continue
        length = sorted(len(s.split()) for s in some)
        parts = [len(re.findall(r"[.!?]+(?=\s|$)", s)) for s in some]
        odd = [r for r in mine if ODD.search(" ".join(r["words"]))]
        twice = [s for s in some if len(p := [q.strip() for q in re.split(r"(?<=[.!?])\s+", s)]) > len(set(p))]
        acts = collections.Counter(a for r in mine for a in r["acts"])
        print(f"\n{name}: {len(mine)} answers, {len(mine) - len(some)} silent; {len(odd)} with something odd in the words; "
              f"{len(twice)} with a sentence twice\n  words: median {statistics.median(length):.0f}, a tenth has more than "
              f"{length[int(len(length) * 0.9)]}, most {length[-1]}; more than two sentences {sum(p > 2 for p in parts) / len(some):.0%}; "
              f"sound: median {statistics.median(r['sound'] for r in mine if r['sound']):.1f} s, longest {max(r['sound'] for r in mine):.1f} s"
              f"\n  gestures: {sum(any(a.startswith('gesture') for a in r['acts']) for r in mine) / len(mine):.0%} of the answers; "
              f"{', '.join(f'{a} {n}' for a, n in acts.most_common(16))}")
        for r in odd[:6]:
            print(f"  ODD  {r['line']} -> {r['words']} {r['acts']}\n       read as {spoken(r)}")
        for s in twice[:3]:
            print(f"  TWICE  {s}")
        for r in sorted(mine, key=lambda r: -r["sound"])[:2]:
            print(f"  LONG  {r['line']} -> {' '.join(r['words'])}")


if __name__ == "__main__":
    asyncio.run(main())
