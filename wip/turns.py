"""When does his voice take its turn? Long sentences, sentences with a pause in the middle and single words, with
different settings, on a test agent of its own that is deleted at the end. No microphone, no loudspeaker, no body."""
import asyncio
import base64
import json
import re
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, "tools")
import voice_check as vc  # noqa: E402

from tonypi.mind import models  # noqa: E402
from tonypi.mind.memory import memory  # noqa: E402
from tonypi.voice import eleven  # noqa: E402
from tonypi.voice.audio import MIC_RATE  # noqa: E402

eleven.NAME = "Teddy test (TonyPi)"
LINES = ["Teddy, could you |0.7| wave with your left hand?",
         "I was thinking |0.8| maybe we should go to the park tomorrow.",
         "What is the capital |0.5| of Mongolia?",
         "Look up |0.6| and then tell me what you see.",
         "My sister is coming on |1.0| Friday.",
         "Um, |0.5| Teddy, |0.4| dance for me.",
         "Do you remember what I told you about my car yesterday evening?",
         "Turn around, walk two steps, and then wave at me.",
         "That was really not what I meant, try it again but slower.",
         "The left one, not the right one.",
         "Bow.", "No.", "What?", "Come here.", "Stop.", "Teddy, stop."]
A = {"provider": "scribe_realtime"}
VARIANTS = {"as it is": {}, "scribe_realtime eager": {"asr": A},
            "scribe_realtime normal": {"asr": A, "turn": {"turn_eagerness": "normal"}},
            "scribe_realtime eager, not speculative": {"asr": A, "turn": {"speculative_turn": False}}}
base, now = eleven.agent_config, {}


def agent_config(voice, route, tool_ids):
    c = base(voice, route, tool_ids)
    for part, values in now.items():
        c["conversation_config"][part].update(values)
    return c


eleven.agent_config = agent_config


async def record(line, account, voice):
    """The line in one breath, with silence put in where it says |seconds|."""
    text = re.sub(r"\|[\d.]+\| ", "", line)
    r = (await account.http.post(f"/v1/text-to-speech/{voice}/with-timestamps", params={"output_format": f"pcm_{MIC_RATE}"},
                                 json={"text": text, "model_id": "eleven_v4_turbo"})).raise_for_status().json()
    x = np.frombuffer(base64.b64decode(r["audio_base64"]), np.int16)
    starts = r["alignment"]["character_start_times_seconds"]
    out, at, n = [], 0, 0
    for part in re.split(r"(\|[\d.]+\| )", line):
        if part.startswith("|"):
            cut = int(starts[n] * MIC_RATE)
            out += [x[at:cut], np.zeros(int(float(part.strip("| ")) * MIC_RATE), np.int16)]
            at = cut
        else:
            n += len(part)
    x = np.concatenate([*out, x[at:]])
    loud = np.flatnonzero(np.abs(x) > 500)
    return x[max(0, loud[0] - MIC_RATE // 20):loud[-1]]


async def one(name, sounds):
    brain = vc.Brain()
    audio, speaker = brain.audio, brain.audio.speaker
    talk = vc.make(brain, next(r for r in models.routes("voice")), "", None)
    talk.account = account
    events = []
    brain.on_words = lambda text, final: events.append((time.monotonic(), "heard", text)) if final else None
    brain.on_said = lambda text: events.append((time.monotonic(), "said", text))
    call = talk.call

    async def noted(call_id, tool, args):
        events.append((time.monotonic(), "acts", f"{tool}({', '.join(str(v) for v in (args or {}).values())})"))
        await call(call_id, tool, args)
    talk.call = noted
    say = speaker.say

    def saying(pcm, rate):
        if time.monotonic() > speaker.until + 0.5:
            events.append((time.monotonic(), "speaks", ""))
        say(pcm, rate)
    speaker.say = saying
    mic = asyncio.create_task(vc.microphone(audio))
    await talk.start()
    await asyncio.sleep(1.0)
    print(f"\n{name}")
    late, split = [], 0
    for line, sound in sounds:
        events.clear()
        speaker.first = 0.0
        audio.inject += sound.tobytes()
        while audio.inject:
            await asyncio.sleep(0.005)
        end = time.monotonic()
        while not talk.over.is_set():
            await asyncio.sleep(0.01)
            if not talk.calls and time.monotonic() > (speaker.until + 1.5 if speaker.until > end else end + 9):
                break
        heard = [e for e in events if e[1] == "heard"]
        first = next((t - end for t, k, _ in events if k in ("acts", "speaks")), None)
        late.append(9.0 if first is None else first)
        split += len(heard) != 1 or late[-1] < 0
        print(f"  {line}\n      " + "  ".join(f"{t - end:+.2f} {k} {v!r}" if v else f"{t - end:+.2f} {k}" for t, k, v in events), flush=True)
        if talk.over.is_set():
            print("  the conversation ended")
            break
    print(f"  first sign: median {statistics.median(late):.2f} s, worst {max(late):.2f} s; not in one piece: {split} of {len(sounds)}")
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


async def main():
    global account
    for note in vc.NOTES:
        memory().note(note)
    account = eleven.Account(next(r for r in models.routes("voice")))
    voice = (await account._call("GET", "/v2/voices", params={"category": "premade", "page_size": 1}))["voices"][0]["voice_id"]
    sounds = [(line, await record(line, account, voice)) for line in LINES]
    try:
        for name, change in VARIANTS.items():
            now.clear()
            now.update(change)
            try:
                await one(name, sounds)
            except Exception as e:
                print(f"{name}: {type(e).__name__}: {str(e)[:300]}")
    finally:
        made = account._made()
        r = [await account.http.delete(f"/v1/convai/agents/{made['agent']}")]
        r += [await account.http.delete(f"/v1/convai/tools/{t}") for t in made["tools"].values()]
        print("test agent and tools deleted:", {x.status_code for x in r})


asyncio.run(main())
