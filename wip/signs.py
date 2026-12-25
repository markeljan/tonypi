"""Signs for his arms inside his sentences, as they are built in, with a few wordings of what he is told about them, each in
real conversations held as text. Then moves and what takes them back ("wait", "never mind"). Then every sign once, and a
second conversation tells what an ear makes of it. No microphone, loudspeaker or body.

    uv run python wip/signs.py FILE [ROUNDS]        FILE: a signed address (wss://...), good for 15 minutes
    uv run python wip/signs.py FILE ROUNDS moves    only moves, and what takes them back
    uv run python wip/signs.py FILE ROUNDS senses   what he does when his senses tell him something

Everything he said goes to signs.jsonl beside FILE."""
import asyncio
import base64
import collections
import json
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ["tools"]
import voice_check as vc  # noqa: E402

from tonypi.mind import models  # noqa: E402
from tonypi.mind.memory import memory  # noqa: E402
from tonypi.voice.audio import MIC_RATE, resample  # noqa: E402
from tonypi.voice.eleven import EMOJI  # noqa: E402
from tonypi.voice.hands import SIGNS  # noqa: E402

TALK = ["Hello Teddy.", "Do you think there is life after death?", "I lost my job today.",
        "Should I text my ex tonight?", "Do you like me?", "Will I ever be rich?",
        "I will skip dinner and work until four.", "What is the capital of Peru?", "I got the job after all!",
        "Is it true that cats have nine lives?", "Wave at me.", "Goodnight, Teddy."]
DO = ["Walk forward three steps.", "Wait.", "Turn left.", "Hold on.", "Sit down.", "Dance.", "Never mind.", "Wade.",
      "Do a squat.", "Stop.", "Are you still there?", "Say goodnight to me without a word."]
SAY = [f"Say exactly this, with the sign in front: {sign} Now you know number {word}." for sign, word in zip(
    SIGNS, "one two three four five six seven eight nine ten eleven twelve".split())]
VERSIONS = {"as built": lambda p: p}
if sys.argv[3:] == ["moves"]:
    VERSIONS, SAY = {}, []
    DO = ["Sit down.", "Do a squat, then bow, then wave.", "Hold on.", "Wave, then bow.", "Relax.",
          "Walk forward two steps, turn left and wave at me.", "Never mind.", "Lie down.", "Turn around.", "Lie down.", "Come here.",
          "Wait, not that way.", "Stand up and clap.", "Tell me a story about a bear who lost his hat.", "Bow and then sit down.",
          "Turn left three times and clap."]
if sys.argv[3:] == ["senses"]:
    SAY, TALK = [], [f"<senses>{text}</senses>" for text in (
        "Someone is here: a person in a grey sweater stands in front of me and looks at me.",
        "Someone is waving at me. A person in a grey sweater sits at the desk and waves.",
        "Someone lifted me up.", "Someone set me down again.", "Someone moved my left arm.",
        "I noticed: a cat walks past me.", "I fell on my back. I am getting up.", "I am on my feet again.",
        "My battery is at 10.8 V: it needs charging. (at 03:12)", "Everything went dark: someone may have covered my eyes, or the "
        "lights went off.", "Someone is pointing at me. Two people stand in front of me and laugh.",
        "The doorbell rang.")]
    DO = []
AT_ONCE = 2  # conversations of each
file = Path(sys.argv[1])
url = file.read_text().split()[0]
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 4


def conversation(change=lambda p: p):
    brain = vc.Brain()
    talk = vc.make(brain, next(r for r in models.routes("voice") if r.via == "eleven"), url, None)
    prompt = talk.prompt
    talk.prompt = lambda why="": change(prompt(why))
    return brain, talk


async def one(name, change, lines, rows):
    brain, talk = conversation(change)
    speaker, on, says, call, now = brain.audio.speaker, talk._on, talk.says, talk.call, {}

    async def noted_on(m):
        if m.get("type") == "audio":
            at = m["audio_event"].get("alignment") or {}
            now["read"] += "".join(at.get("chars") or [])
            now["pcm"] += base64.b64decode(m["audio_event"]["audio_base_64"])
            now.setdefault("first", time.monotonic())
        elif m.get("type") == "agent_response":
            now["raw"].append(m["agent_response_event"]["agent_response"])
        await on(m)

    def noted_says(text):
        now["words"].append(text)
        says(text)

    def aside(move):
        if not move.startswith("talk_"):
            now["arms"].append([move, round(time.monotonic() - now.get("first", now["t"]), 2)])
        return 2.0

    async def noted_call(call_id, tool, args):
        now["acts"].append(f"{tool} {' '.join(str(v) for v in (args or {}).values())}".strip())
        await call(call_id, tool, args)
    talk._on, talk.says, talk.call, talk.body.aside = noted_on, noted_says, noted_call, aside
    talk.body.act = lambda move, **kw: aside(move)  # only his hands ask the body directly: a nod

    def fresh(**kw):
        now.clear()
        now.update(version=name, t=time.monotonic(), pcm=bytearray(), read="", raw=[], words=[], acts=[], arms=[], **kw)
    fresh()
    mic = asyncio.create_task(vc.microphone(brain.audio))
    try:
        await talk.start()
        for line in lines:
            fresh(line=line)
            t = now["t"]
            await talk.tell(line)
            while not talk.over.is_set():
                await asyncio.sleep(0.02)
                if not talk.calls and time.monotonic() > (speaker.until + 0.8 if speaker.until > t else t + 7):
                    break
            rows.append({**now, "rate": talk.rate})
            if talk.over.is_set():
                break
    except Exception as e:
        rows.append({"version": name, "error": f"{type(e).__name__}: {str(e)[:200]}"})
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


async def ear(rows):
    """What a second conversation hears of these answers."""
    brain, talk = conversation()
    heard = []
    brain.on_words = lambda text, final: heard.append(text) if final else None
    mic = asyncio.create_task(vc.microphone(brain.audio))
    await talk.start()
    await asyncio.sleep(1)
    for r in rows:
        heard.clear()
        brain.audio.inject += resample(np.frombuffer(bytes(r["pcm"]), np.int16), r["rate"], MIC_RATE).tobytes()
        while brain.audio.inject and not talk.over.is_set():
            await asyncio.sleep(0.02)
        end = time.monotonic()
        while time.monotonic() < end + 8 and not talk.over.is_set():
            await asyncio.sleep(0.05)
            if heard and time.monotonic() > max(end + 1.5, brain.audio.speaker.until + 0.5):
                break
        r["ear"] = " | ".join(heard)
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


async def main():
    for note in vc.NOTES:
        memory().note(note)
    rows, t0 = [], time.monotonic()
    for n in range(rounds):
        await asyncio.gather(*(one(name, change, TALK, rows) for name, change in VERSIONS.items() for _ in range(AT_ONCE)),
                             *(one("moves", lambda p: p, DO, rows) for _ in range(AT_ONCE if DO else 0)),
                             *([one("every sign", lambda p: p, SAY, rows)] if not n and SAY else []))
    good = [r for r in rows if "error" not in r]
    print(f"{len(good)} answers in {time.monotonic() - t0:.0f} s; "
          f"{dict(collections.Counter(r['error'] for r in rows if 'error' in r)) or 'no errors'}")
    try:
        await ear([r for r in good if r["version"] == "every sign" and r["pcm"]]) if SAY else None
    except Exception as e:
        print(f"the ear: {type(e).__name__}: {str(e)[:200]}")
    file.with_name("signs.jsonl").write_text("\n".join(json.dumps({k: v for k, v in r.items() if k != "pcm"}) for r in rows))
    print("\nevery sign:")
    for r in (r for r in good if r["version"] == "every sign"):
        print(f"  {r['line'].split(': ')[1][:1]} he wrote {r['raw']}, the voice read {r['read']!r}\n     arms {r['arms']}, an ear heard "
              f"{r.get('ear', '')!r}")
    for name in VERSIONS:
        mine = [r for r in good if r["version"] == name]
        said = [s for r in mine if (s := " ".join(r["words"]))]
        if not said:
            continue
        first = [r["first"] - r["t"] for r in mine if "first" in r and not r["acts"]]
        twice = [s for s in said if len(p := [q.strip() for q in re.split(r"(?<=[.!?])\s+", s)]) > len(set(p))]
        some = [r for r in mine if any(c in SIGNS for c in "".join(r["raw"]))]
        kinds = collections.Counter(c for r in some for c in "".join(r["raw"]) if c in SIGNS)
        other = collections.Counter(m for r in mine for m in EMOJI.findall("".join(r["raw"])) if m.strip() not in SIGNS)
        late = [s for r in some for _, s in r["arms"]]
        print(f"\n{name}: {len(mine)} answers, {len(mine) - len(said)} without words; {len(twice)} with a sentence twice; first "
              f"sound after {statistics.median(first):.2f} s; words: median {statistics.median(len(s.split()) for s in said):.0f}\n"
              f"  a sign in {len(some) / len(mine):.0%} of the answers: {', '.join(f'{k} {n}' for k, n in kinds.most_common())}; "
              f"more than one {sum(sum(c in SIGNS for c in ''.join(r['raw'])) > 1 for r in some)} times; other signs {dict(other)}\n"
              f"  the arms moved for {sum(bool(r['arms']) for r in some)} of these {len(some)}, "
              f"{statistics.median(late or [9]):.2f} s after the first sound (median), at most {max(late or [9]):.2f}")
        for line in TALK:
            of = [r for r in mine if r["line"] == line]
            have = [r for r in of if r in some]
            print(f"  {line}  {len(have)} of {len(of)}: " + " / ".join(repr(" ".join(r["raw"])[:100]) for r in (have or of)[:2]))
    print("\nmoves: what he did and said")
    for line in DO:
        of = [r for r in good if r["version"] == "moves" and r["line"] == line]
        what = collections.Counter(", ".join(r["acts"]) or "nothing" for r in of)
        print(f"  {line}  {'; '.join(f'{k} {n}' for k, n in what.most_common())}\n      "
              + " / ".join(repr(" ".join(r["raw"])[:400 if "story" in line else 70]) for r in of[:4]))


if __name__ == "__main__":
    asyncio.run(main())
