"""How long do single words take? With his real agent settings on a test agent of its own that is deleted at the end.
No microphone, no loudspeaker, no body. Everything ElevenLabs sends, sound left out, goes to $TONYPI_RUN_DIR/short.jsonl."""
import asyncio
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path[:0] = ["tools", "wip"]
import turns  # noqa: E402
import voice_check as vc  # noqa: E402

from tonypi.mind import models  # noqa: E402
from tonypi.mind.memory import memory  # noqa: E402
from tonypi.voice import eleven  # noqa: E402
from tonypi.voice.audio import MIC_RATE  # noqa: E402

CASES = [("Ask me in one short sentence whether you should bow for me.", "Yes."),
         ("Ask me in one short sentence whether you should wave at me.", "No."),
         ("Ask me in one short sentence whether I am tired.", "Yes, very."),
         (None, "Why?"), (None, "What?"), (None, "Okay."), (None, "Thanks."), (None, "Goodnight."), (None, "Stop."),
         (None, "Wave."), (None, "Bow."), (None, "Come here."), (None, "Do you like music?"),
         (None, "The left one, not the right one.")]
RUSH = {"as it is": {}, "quiet for 1.5 s at once": {"rush": 1.5}, "quiet for 3 s at once": {"rush": 3.0},
        "the words as text after 0.8 s": {"text": 0.8}, "turn_v2": {"turn": {"turn_model": "turn_v2"}}}
log = open(os.path.join(os.environ["TONYPI_RUN_DIR"], "short.jsonl"), "w")


async def one(name, how, sounds):
    brain = vc.Brain()
    audio, speaker = brain.audio, brain.audio.speaker
    talk = vc.make(brain, next(r for r in models.routes("voice")), "", None)
    talk.account = turns.account
    events, on, call, say = [], talk._on, talk.call, speaker.say

    async def noted_on(m):
        if m.get("type") not in ("audio", "ping"):
            print(json.dumps({"variant": name, "t": round(time.monotonic(), 3), **m}), file=log, flush=True)
        if m.get("type") in ("interruption", "agent_response_correction"):
            events.append((time.monotonic(), m["type"], ""))
        await on(m)

    async def noted_call(call_id, tool, args):
        events.append((time.monotonic(), "acts", f"{tool}({', '.join(str(v) for v in (args or {}).values())})"))
        await call(call_id, tool, args)

    def saying(pcm, rate):
        if time.monotonic() > speaker.until + 0.3:
            events.append((time.monotonic(), "speaks", ""))
        say(pcm, rate)
    talk._on, talk.call, speaker.say = noted_on, noted_call, saying
    brain.on_words = lambda text, final: events.append((time.monotonic(), "heard", text)) if final else None
    brain.on_said = lambda text: events.append((time.monotonic(), "said", text))
    mic = asyncio.create_task(vc.microphone(audio))
    await talk.start()
    await asyncio.sleep(1.0)
    print(f"\n{name}")
    late, words, twice, rng = [], [], 0, np.random.default_rng(1)

    async def quiet_for(line, end, patience):
        while not talk.over.is_set():
            await asyncio.sleep(0.01)
            if not talk.calls and time.monotonic() > (speaker.until + 1.5 if speaker.until > end else end + patience):
                return
    for (first, line), sound in zip(CASES, sounds):
        if first:
            await talk.tell(first)
            await quiet_for(first, time.monotonic(), 6)
        events.clear()
        audio.inject += sound.tobytes()
        while audio.inject:
            await asyncio.sleep(0.005)
        end = time.monotonic()
        if how.get("rush"):
            await asyncio.sleep(0.35)
            print(json.dumps({"variant": name, "t": round(time.monotonic(), 3), "type": "rush"}), file=log, flush=True)
            await talk._send_audio(rng.normal(0, 60, int(how["rush"] * MIC_RATE)).astype(np.int16).tobytes())
        if how.get("text"):
            await asyncio.sleep(how["text"])
            if not any(k == "heard" for _, k, _ in events):
                events.append((time.monotonic(), "told", line))
                await talk.tell(line)
        await quiet_for(line, end, 9)
        await asyncio.sleep(1.0 if how.get("text") else 0)
        heard = [t - end for t, k, _ in events if k == "heard"]
        sign = next((t - end for t, k, _ in events if k in ("acts", "speaks")), None)
        words.append(heard[0] if heard else 9.0)
        if sign is not None:
            late.append(sign)
        twice += sum(k == "speaks" for _, k, _ in events) > 1
        print(f"  {line}\n      " + "  ".join(f"{t - end:+.2f} {k} {v!r}" if v else f"{t - end:+.2f} {k}" for t, k, v in events), flush=True)
        if talk.over.is_set():
            print("  the conversation ended")
            break
    print(f"  heard after: median {statistics.median(words):.2f} s, worst {max(words):.2f}; "
          f"first sign: median {statistics.median(late or [9]):.2f}, worst {max(late or [9]):.2f}, {len(late)} times; spoke twice: {twice}")
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


async def main():
    for note in vc.NOTES:
        memory().note(note)
    turns.account = account = eleven.Account(next(r for r in models.routes("voice")))
    voice = (await account._call("GET", "/v2/voices", params={"category": "premade", "page_size": 1}))["voices"][0]["voice_id"]
    sounds = [await turns.record(line, account, voice) for _, line in CASES]
    try:
        for name, how in RUSH.items():
            turns.now.clear()
            turns.now.update({k: v for k, v in how.items() if k in ("turn", "asr")})
            try:
                await one(name, how, sounds)
            except Exception as e:
                print(f"{name}: {type(e).__name__}: {str(e)[:300]}")
    finally:
        made = account._made()
        r = [await account.http.delete(f"/v1/convai/agents/{made['agent']}")]
        r += [await account.http.delete(f"/v1/convai/tools/{t}") for t in made["tools"].values()]
        print("test agent and tools deleted:", {x.status_code for x in r})


if __name__ == "__main__":
    asyncio.run(main())
