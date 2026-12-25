"""He has only begun a story when somebody says "Wait.", and then he is asked to go on: does he, and from where? Real
conversations held as text, with the clock of his real voice. Nothing is heard and nothing moves.

    uv run python wip/goon.py FILE WAY [ROUNDS]     FILE: a signed address (wss://...), good for 15 minutes

WAY: A as it is | B "They have heard you up to" | C he is also told that he had only begun. Five stories in each round."""
import asyncio
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["TONYPI_RUN_DIR"] = tempfile.mkdtemp(prefix="tony-", dir="/tmp")
sys.path[:0] = ["tools"]
import voice_check as vc  # noqa: E402

from tonypi.mind import models  # noqa: E402

file, way = Path(sys.argv[1]), sys.argv[2]
url = file.read_text().split()[0]
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 5
TOPICS = ["the sea", "a train", "a snail", "an old clock", "a garden in winter", "a lighthouse", "a bear"]
BEGUN = ("<senses>You had only begun to tell when they talked over you, and they have heard no more than this: \"{}\" If they ask "
         "you to go on, tell the rest of it, from there.</senses>")


async def one(rows, n):
    brain = vc.Brain()
    talk = vc.make(brain, next(r for r in models.routes("voice") if r.via == "eleven"), url, None)
    speaker, says, tell, texts, told = brain.audio.speaker, talk.says, talk.tell, [], []
    talk.says = lambda text: (texts.append(text.strip()), says(text))

    async def noted(text, answer=True, more=""):
        if text.startswith("<senses>"):
            told.append(text)
        await tell(text, answer, more)
    talk.tell = noted
    if way == "B":
        async def stopped(word):
            heard = f' They have heard you up to "{talk.last_heard}".' if talk.last_heard else ""
            await talk.tell(f"{word} <senses>You are quiet now: a word, or none.{heard}</senses>")
        talk.stopped = stopped
    mic = asyncio.create_task(vc.microphone(brain.audio))

    async def sounds(line, how):
        speaker.first, t = 0.0, time.monotonic()
        texts.clear()
        talk.heard(line)
        await how(line)
        while not speaker.first and time.monotonic() - t < 12:
            await asyncio.sleep(0.01)
        return round(speaker.first - t, 2) if speaker.first else None

    async def quiet(s):
        while time.monotonic() < speaker.until + s:
            await asyncio.sleep(0.02)
    try:
        await talk.start()
        for i in range(5):
            topic = TOPICS[(i + n) % len(TOPICS)]
            await sounds(f"Tell me a long story about {topic}.", talk.tell)
            await asyncio.sleep((1.2, 3.0)[(i + n) % 2])
            told.clear()
            talk.interrupted()
            began = talk.saying or " ".join(texts)
            await sounds("Wait.", talk.stopped)
            waits = list(texts)
            await quiet(0.3)
            if way == "C" and not any("nobody has heard it" in t for t in told) and began:
                await noted(BEGUN.format(began.removesuffix("...").strip()), False)
            await asyncio.sleep(2.0)
            rest = any("nobody has heard it" in t for t in told)
            first = await sounds("Go on, please.", talk.tell)
            await asyncio.sleep(3.5)
            rows.append({"topic": topic, "began": began, "waits": waits, "rest": rest, "after": first, "goes": list(texts)})
            talk.interrupted()
            await sounds("Stop.", talk.stopped)
            await quiet(1.0)
            await asyncio.sleep(2.0)
    except Exception as e:
        rows.append({"error": f"{type(e).__name__}: {str(e)[:200]}"})
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


async def main():
    rows, t0 = [], time.monotonic()
    await asyncio.gather(*(one(rows, n) for n in range(rounds)))
    good = [r for r in rows if "error" not in r]
    print(f"way {way}: {len(good)} stories in {time.monotonic() - t0:.0f} s; errors: {[r['error'] for r in rows if 'error' in r]}")
    for r in sorted(good, key=lambda r: (r["rest"], r["topic"])):
        print(f"{'rest known' if r['rest'] else 'only begun'} | {r['topic']} | ...{r['began'][-70:]!r} | {' / '.join(r['waits'])[:40]!r} | "
              f"{r['after']} s | {' / '.join(r['goes'])[:170]!r}")
    os._exit(0)


if __name__ == "__main__":
    asyncio.run(main())
