"""After "Wait." or "Hmm." his ElevenLabs agent can wait for seconds for the rest of the sentence. Which push ends that?
Real conversations with a test copy of the agent; the words come from macOS' `say`. No microphone, loudspeaker or body.

    uv run python wip/push.py FILE        FILE: a signed address (wss://...), good for 15 minutes"""
import asyncio
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ["tools"]
import voice_check as vc  # noqa: E402

from tonypi.mind import models  # noqa: E402
from tonypi.voice.audio import MIC_RATE  # noqa: E402

WORDS = ["Wait.", "Hmm.", "Hello.", "Wait.", "Walk.", "Wait.", "Hello.", "Hmm.", "Wait.", "Stop.", "Wait.", "Hmm."]
VOICES = ("Samantha", "Daniel")
AFTER_S = 1.05  # as Hub._no_more does it: 0.6 s after the second pair of ears has the word
url = Path(sys.argv[1]).read_text().split()[0] if len(sys.argv) > 1 else ""
times: dict = {}


async def quiet(talk, seconds, piece_s):
    piece = bytes(2 * int(MIC_RATE * piece_s))
    for _ in range(round(seconds / piece_s)):
        await talk._send_audio(piece)


async def none(talk, waits):
    pass


async def once(talk, waits):  # as it is
    await quiet(talk, 7, 1)


async def again(talk, waits):
    for _ in range(5):
        await quiet(talk, 7, 1)
        await asyncio.sleep(0.6)
        if not waits():
            return


async def small(talk, waits):
    await quiet(talk, 7, 0.1)


async def much(talk, waits):
    await quiet(talk, 20, 1)


async def faint(talk, waits):  # a quiet room instead of nothing at all
    rng = np.random.default_rng(1)
    for _ in range(7):
        await talk._send_audio(rng.normal(0, 60, MIC_RATE).astype(np.int16).tobytes())


WAYS = {"no push": none, "7 s at once (as it is)": once, "again and again": again, "7 s in small pieces": small,
        "20 s at once": much, "7 s of a quiet room": faint}


def recorded(line, voice):
    if sys.platform != "darwin":
        return (np.sin(np.arange(6000) / 8) * 3000).astype(np.int16)
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        subprocess.run(["say", "-v", voice, "-o", f.name, "--file-format=WAVE", f"--data-format=LEI16@{MIC_RATE}", line], check=True)
        raw = Path(f.name).read_bytes()
    x = np.frombuffer(raw[raw.index(b"data") + 8:][:len(raw) // 2 * 2], np.int16)
    loud = np.flatnonzero(np.abs(x) > 500)
    return x[max(0, loud[0] - MIC_RATE // 20):loud[-1]]


async def one(way, voice, sounds):
    brain = vc.Brain()
    audio, speaker = brain.audio, brain.audio.speaker
    talk = vc.make(brain, next(r for r in models.routes("voice") if r.via == "eleven"), url, None)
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
            push = asyncio.create_task(WAYS[way](talk, lambda: not heard)) if not heard else None
            while not talk.over.is_set() and time.monotonic() < end + 9:
                await asyncio.sleep(0.01)
                if heard and not talk.calls and time.monotonic() > max(speaker.until, heard[0][0]) + 1.5:
                    break
            if push:
                await push
            times.setdefault((way, word), []).append((heard[0][0] - end, push is not None, heard[0][1]) if heard else (9.0, True, "nothing"))
            if talk.over.is_set():
                break
    except Exception as e:
        print(f"{way}, {voice}: {type(e).__name__}: {str(e)[:200]}")
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


async def main():
    sounds = {(voice, word): recorded(word, voice) for voice in VOICES for word in set(WORDS)}
    await asyncio.gather(*(one(way, voice, sounds) for way in WAYS for voice in VOICES))
    print("seconds from the end of the word until the agent has it; * = it had not come by itself after 1.05 s")
    for way in WAYS:
        print(f"\n{way}")
        for word in dict.fromkeys(WORDS):
            print(f"  {word:<7} " + "  ".join(f"{t:.1f}{'*' if pushed else ''}" + (f" {text}" if text != word else "")
                                             for t, pushed, text in times.get((way, word), [])))
        late = [t for (w, _), rows in times.items() if w == way for t, pushed, _ in rows if pushed]
        if late:
            print(f"  those with *: median {statistics.median(late):.2f} s, worst {max(late):.2f}, {len(late)} of them")


if __name__ == "__main__":
    asyncio.run(main())
