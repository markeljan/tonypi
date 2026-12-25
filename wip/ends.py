"""Somebody says "Wait." in the middle of a story, and then "Go on, please.": does he go on where he was, and does he get to
the end of it? Real conversations held as text, with the clock of his real voice. Nothing is heard and nothing moves.

    uv run python wip/ends.py FILE WAY [ROUNDS]     FILE: a signed address (wss://...), good for 15 minutes

WAY: A as it is | B he is told all that was left, however long | D the next sentences and the last one. Four stories in each
round, the third one short."""
import asyncio
import os
import re
import sys
import tempfile
import time
from pathlib import Path

os.environ["TONYPI_RUN_DIR"] = tempfile.mkdtemp(prefix="tony-", dir="/tmp")
sys.path[:0] = ["tools"]
import voice_check as vc  # noqa: E402

from tonypi.mind import models  # noqa: E402
from tonypi.voice import talk as T  # noqa: E402

file, way = Path(sys.argv[1]), sys.argv[2]
url = file.read_text().split()[0]
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
TOPICS = ["the sea", "a train", "a snail", "an old clock", "a garden in winter", "a lighthouse", "a bear", "a red kite"]
if way == "B":
    T.REST_ALL = 10_000


def plain(text):
    return re.findall(r"[a-z0-9']+", text.lower())


async def one(rows, n):
    brain = vc.Brain()
    talk = vc.make(brain, next(r for r in models.routes("voice") if r.via == "eleven"), url, None)
    speaker, says, tell, texts, told = brain.audio.speaker, talk.says, talk.tell, [], []
    talk.says = lambda text: (texts.append(text.strip()), says(text))

    async def noted(text, answer=True, more="", **kw):
        if "nobody has heard it" in text:
            piece = text.split('nobody has heard it: "')[1].split('"')[0]
            whole = len(plain(piece)) >= len(plain(talk.rest)) - 1
            if way == "D" and not whole:
                last = re.split(r"(?<=[.!?])\s+", talk.rest.strip())[-1]
                text = text.replace(f'"{piece}"', f'"{piece}" Its last sentence was to be: "{last}"')
            told.append(("REST", len(plain(piece)), whole, text))
        elif text.startswith("<senses>"):
            told.append(("told", 0, False, text))
        await tell(text, answer, more, **kw)
    talk.tell = noted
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
        for i in range(4):
            topic = TOPICS[(i + 3 * n) % len(TOPICS)]
            await sounds(f"Tell me a {'short' if i == 2 else 'long'} story about {topic}.", talk.tell)
            await asyncio.sleep((3.0, 5.0)[(i + n) % 2])
            story = "\n".join(texts)
            told.clear()
            talk.interrupted()
            await sounds("Wait.", talk.stopped)
            await quiet(2.2)
            rest, known = talk.rest, [x for x in told if x[0] == "REST"]
            first = await sounds("Go on, please.", talk.tell)
            await quiet(2.5)
            rows.append({"n": n, "topic": topic, "story": story, "rest": rest, "known": known, "after": first, "goes": list(texts),
                         "nudges": sum(T.GO_ON in x[3] for x in told)})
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
    for r in sorted(good, key=lambda r: r["n"]):
        went, rest = plain(" ".join(r["goes"])), plain(r["rest"])
        start = T.part_of(" ".join(rest[:6]), " ".join(went[:10]), 0.7) if rest else None
        end = T.part_of(" ".join(rest[-5:]), " ".join(went[-14:]), 0.7) if rest else None
        n, whole = (r["known"][-1][1:3]) if r["known"] else (0, False)
        print(f"\n[{r['n']}] {r['topic']}: story {len(plain(r['story']))} words, left {len(rest)}, told {n}{' (all)' if whole else ''}; "
              f"goes on after {r['after']} s with {len(went)} words; START {start} END {end}; nudges {r['nudges']}")
        print(f"   LEFT  {r['rest']!r}\n   GOES  {' / '.join(r['goes'])!r}")
    os._exit(0)


if __name__ == "__main__":
    asyncio.run(main())
