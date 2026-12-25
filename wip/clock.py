"""His turn is found by the clock of the sound that ElevenLabs gets. What if that clock is put forward as soon as somebody
is quiet: how much sooner does he answer, and how often does he cut in when somebody only takes a breath? Real
conversations with a test copy of the agent; the words come from macOS' `say`. No microphone, loudspeaker or body.

    uv run python wip/clock.py FILE        FILE: signed addresses (wss://...), good for 15 minutes, one a line, each with
                                           the name of its agent's settings before it"""
import asyncio
import json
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

WHOLE = ["Wave at me.", "What is two plus two?", "How are you today?", "What did I say about my car?", "I had a really bad day.",
         "Do you think it will rain tomorrow?", "Walk forward three steps.", "Goodnight, Teddy."]
BREATH = ["Walk forward @ three steps.", "I was thinking @ about going to bed.", "Do a squat, @ and then bow.",
          "What is @ the capital of France?", "Tell me @ what you can see.", "When I was young, @ we had a dog."]
VOICES = ("Samantha", "Daniel")
URLS = dict(line.split() for line in Path(sys.argv[1]).read_text().splitlines() if line.strip())
# quiet for so long, then so much more of it at once
WAYS = {f"{name}{', 0.2 s then 0.4 more' if push else ''}": (name, push) for name in URLS
        for push in (None, (0.2, 0.4)) if push is None or name != "eager"}
rows: list[dict] = []


def recorded(line: str, voice: str) -> np.ndarray:
    if sys.platform != "darwin":
        x = (np.sin(np.arange(16000) / 8) * 3000).astype(np.int16)
        for i, ms in enumerate(int(w[:-2]) for w in line.replace("[[slnc ", "").split() if w.endswith("]]")):
            x[6000:6000 + ms * 16] = 0
        return x
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        subprocess.run(["say", "-v", voice, "-o", f.name, "--file-format=WAVE", f"--data-format=LEI16@{MIC_RATE}", line], check=True)
        raw = Path(f.name).read_bytes()
    x = np.frombuffer(raw[raw.index(b"data") + 8:][:len(raw) // 2 * 2], np.int16)
    loud = np.flatnonzero(np.abs(x) > 500)
    return x[max(0, loud[0] - MIC_RATE // 20):loud[-1]]


async def one(way: str, voice: str, sounds: dict) -> None:
    brain = vc.Brain()
    audio, speaker = brain.audio, brain.audio.speaker
    talk = vc.make(brain, next(r for r in models.routes("voice") if r.via == "eleven"), URLS[WAYS[way][0]], None)
    heard: list = []
    brain.on_words = lambda text, final: heard.append((time.monotonic(), text)) if final else None
    send, spoke, quiet, push = talk._send_audio, 0.0, 0.0, WAYS[way][1]

    async def sends(pcm: bytes) -> None:
        nonlocal spoke, quiet
        await send(pcm)
        x = np.frombuffer(pcm, np.int16).astype(float)
        s = len(x) / MIC_RATE
        if (x ** 2).mean() ** 0.5 > 300:
            spoke, quiet = spoke + s, 0.0
        elif spoke:
            quiet += s
            if push and quiet >= push[0] and spoke > 0.1:
                spoke = 0.0
                await send(bytes(2 * int(MIC_RATE * push[1])))
    talk._send_audio = sends
    mic = asyncio.create_task(vc.microphone(audio))
    try:
        await talk.start()
        await asyncio.sleep(1)
        for line in LINES:
            heard.clear()
            speaker.first = 0.0
            audio.inject += sounds[voice, line].tobytes()
            while audio.inject:
                await asyncio.sleep(0.005)
            end = time.monotonic()
            while not talk.over.is_set() and time.monotonic() < end + 9:
                await asyncio.sleep(0.01)
                if heard and not talk.calls and time.monotonic() > max(speaker.until, heard[-1][0], end) + 1.6:
                    break
            rows.append({"way": way, "voice": voice, "line": line, "heard": [(round(t - end, 2), text) for t, text in heard],
                         "speaks": round(speaker.first - end, 2) if speaker.first else None})
            if talk.over.is_set():
                break
    except Exception as e:
        print(f"{way}, {voice}: {type(e).__name__}: {str(e)[:200]}")
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


LINES = [x for i in range(max(len(WHOLE), 2 * len(BREATH)))
         for x in ([WHOLE[i]] if i < len(WHOLE) else []) + (
             [BREATH[i % len(BREATH)].replace("@", f"[[slnc {500 if (i // len(BREATH) + i) % 2 else 900}]]")] if i < 2 * len(BREATH) else [])]


async def main() -> None:
    sounds = {(voice, line): recorded(line, voice) for voice in VOICES for line in LINES}
    await asyncio.gather(*(one(way, voice, sounds) for way in WAYS for voice in VOICES))
    print("Seconds from the last word (medians), and how often he took a breath for the end:")
    for way in WAYS:
        mine = [r for r in rows if r["way"] == way]
        whole = [r for r in mine if "[[" not in r["line"] and r["heard"]]
        print(f"{way:<30} knows the words after {statistics.median(r['heard'][0][0] for r in whole):.2f}, speaks after "
              f"{statistics.median(r['speaks'] for r in whole if r['speaks'] is not None):.2f} (n={len(whole)})" + "".join(
                  f"; breath of {ms / 1000} s: cut in {sum(r['heard'][0][0] < 0 for r in b)} of {len(b)}"
                  for ms in (500, 900) if (b := [r for r in mine if f"slnc {ms}" in r["line"] and r["heard"]])))
    for r in sorted(rows, key=lambda r: (r["line"], list(WAYS).index(r["way"]), r["voice"])):
        print(json.dumps(r, ensure_ascii=False))


asyncio.run(main())
