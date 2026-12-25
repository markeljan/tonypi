"""One word and nothing after it: how long until his ElevenLabs agent takes it for all there is? Real conversations with
test copies of the agent; the words come from macOS' `say`. No microphone, loudspeaker or body.

    uv run python wip/alone.py FILE [WAYS]     FILE: signed addresses (wss://...), one a line, each with a name before it
                                               WAYS: which of push.py's, separated by commas; none,once without it"""
import asyncio
import statistics
import sys
import time
from pathlib import Path

import push  # reads the first address of FILE, which is a name here: set again below
from push import AFTER_S, VOICES, models, recorded, vc

WORDS = ["Yes.", "Stop.", "Wait.", "No.", "Teddy.", "Hello.", "Dance.", "Okay.", "Nothing.", "Hmm.", "Stop.", "Yes."]
WAYS = {way: getattr(push, way) for way in (sys.argv[2] if len(sys.argv) > 2 else "none,once").split(",")}
times: dict = {}


async def one(name, address, way, voice, sounds):
    brain = vc.Brain()
    audio, speaker = brain.audio, brain.audio.speaker
    talk = vc.make(brain, next(r for r in models.routes("voice") if r.via == "eleven"), address, None)
    heard = []
    brain.on_words = lambda text, final: heard.append((time.monotonic(), text)) if final else None
    mic = asyncio.create_task(vc.microphone(audio))
    try:
        await talk.start()
        await asyncio.sleep(1)
        for word in WORDS:
            heard.clear()
            audio.inject += sounds[voice, word].tobytes()
            while audio.inject:
                await asyncio.sleep(0.005)
            end = time.monotonic()
            await asyncio.sleep(AFTER_S)
            pushed = asyncio.create_task(WAYS[way](talk, lambda: not heard)) if not heard else None
            while not talk.over.is_set() and time.monotonic() < end + 9:
                await asyncio.sleep(0.01)
                if heard and not talk.calls and time.monotonic() > max(speaker.until, heard[0][0]) + 1.5:
                    break
            if pushed:
                await pushed
            times.setdefault((name, way, word), []).append(
                (heard[0][0] - end, pushed is not None, heard[0][1]) if heard else (9.0, True, "nothing"))
            if talk.over.is_set():
                print(f"{name}, {way}, {voice}: the conversation ended after {word}")
                break
    except Exception as e:
        print(f"{name}, {way}, {voice}: {type(e).__name__}: {str(e)[:200]}")
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


async def main():
    addresses = [ln.split() for ln in Path(sys.argv[1]).read_text().splitlines() if ln.strip()]
    sounds = {(voice, word): recorded(word, voice) for voice in VOICES for word in set(WORDS)}
    for name, url in addresses:
        await asyncio.gather(*(one(name, url, way, voice, sounds) for way in WAYS for voice in VOICES))
    print("seconds from the end of the word until the agent has it; * = it had not come by itself after 1.05 s")
    for name, _ in addresses:
        for way in WAYS:
            print(f"\n{name}, {way}")
            for word in dict.fromkeys(WORDS):
                print(f"  {word:<9} " + "  ".join(f"{t:.1f}{'*' if p else ''}" + (f" {text}" if text != word else "")
                                                  for t, p, text in times.get((name, way, word), [])))
            rows = [t for (n, w, _), got in times.items() if (n, w) == (name, way) for t, *_ in got]
            late = [t for (n, w, _), got in times.items() if (n, w) == (name, way) for t, p, _ in got if p]
            print(f"  all: median {statistics.median(rows):.2f} s, worst {max(rows):.2f}; {len(late)} of {len(rows)} with *")


if __name__ == "__main__":
    asyncio.run(main())
