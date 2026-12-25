"""Somebody says "Hold on." in the middle of his story, and after a while "Okay, go on.": is he quiet, and does he tell the
story to its end then? Real conversations held as text, with the clock of his real voice. Nothing is heard and nothing moves.

    uv run python wip/holds.py FILE [ROUNDS [bare]]        FILE: a signed address (wss://...), good for 15 minutes

bare: he gets the word alone, without being told that he is quiet now. Then he often talks on, which is not to be heard."""
import asyncio
import collections
import difflib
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

file = Path(sys.argv[1])
url = file.read_text().split()[0]
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
bare = sys.argv[3:] == ["bare"]
TOPICS = ["the sea", "a train", "a snail", "an old clock", "a garden in winter", "a lighthouse", "a bear"]
WORDS = ["Hold on.", "Wait.", "Teddy, stop.", "Wait, who was that?"]


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def place(goes, heard, rest):
    """Where he goes on: how many of his first 14 words stand in a row at the right place, and at the beginning."""
    g, h, r = words(" ".join(goes))[:14], words(heard), words(rest)

    def run(there):
        return difflib.SequenceMatcher(None, g, there, autojunk=False).find_longest_match().size
    right, anew = run(h[-16:] + r[:25]), run(h[:18]) if len(h) > 24 else 0
    return f"{'RIGHT' if right >= max(4, anew) else 'ANEW' if anew >= 4 else 'ELSEWHERE?'} (right {right}, anew {anew}, heard {len(h)} words)"


async def one(rows, n):
    brain, said = vc.Brain(), []
    on_said = brain.on_said
    brain.on_said = lambda text: (said.append(text), on_said(text))
    talk = vc.make(brain, next(r for r in models.routes("voice") if r.via == "eleven"), url, None)
    speaker, says, tell, only, texts, told, whole = brain.audio.speaker, talk.says, talk.tell, talk._a_word, [], [], []
    talk.says = lambda text: (texts.append(text.strip()), says(text))
    talk._a_word = lambda text: whole.append(text) or only(text)

    async def noted(text, answer=True, more="", about=""):
        if text.startswith("<senses>"):
            told.append(text)
        await tell(text, answer, more, about)
    talk.tell = noted

    async def only_the_word(word):
        await noted(word)
        talk.only_a_word = True
    if bare:
        talk.stopped = only_the_word
    mic = asyncio.create_task(vc.microphone(brain.audio))

    async def sounds(line, how):
        speaker.first, t = 0.0, time.monotonic()
        texts.clear(), told.clear(), whole.clear()
        talk.heard(line)
        await how(line)
        while not speaker.first and time.monotonic() - t < 6:
            await asyncio.sleep(0.01)
        return round(speaker.first - t, 2) if speaker.first else None

    async def quiet(s, at_most):
        t = time.monotonic()
        while time.monotonic() < max(t, speaker.until) + s and time.monotonic() - t < at_most:
            await asyncio.sleep(0.02)
    try:
        await talk.start()
        for i in range(4):
            topic, word = TOPICS[(i + n) % len(TOPICS)], WORDS[(i + n) % len(WORDS)]
            first = await sounds(f"Tell me a long story about {topic}.", talk.tell)
            await asyncio.sleep((4.0, 7.0)[(i + n) % 2])
            began, n_said = " ".join(texts), len(said)
            talk.interrupted()
            t = time.monotonic()
            await sounds(word, talk.tell if "?" in word else talk.stopped)
            await quiet(2.2, 60)
            waits = {"on": round(speaker.until - t, 1), "says": " / ".join(texts), "of": " / ".join(whole),
                     "heard": said[n_said] if len(said) > n_said else "",
                     "rest": [m[m.index('"') + 1:].split('" Only when')[0] for m in told if "nobody has heard it" in m]}
            after = await sounds("Okay, go on.", talk.tell)
            await quiet(2.5, 100)
            rows.append({"topic": topic, "word": word, "began": began, "first": first, **waits, "after": after, "goes": list(texts),
                         "go_on": sum("stopped in the middle" in m for m in told)})
    except Exception as e:
        rows.append({"error": f"{type(e).__name__}: {str(e)[:200]}"})
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


async def main():
    rows, t0 = [], time.monotonic()
    await asyncio.gather(*(one(rows, n) for n in range(rounds)))
    good = [r for r in rows if "error" not in r]
    print(f"{len(good)} stories in {time.monotonic() - t0:.0f} s; errors: {[r['error'] for r in rows if 'error' in r]}")
    for r in sorted(good, key=lambda r: r["word"]):
        print(f"\n{r['word']} | {r['topic']} | first sound after {r['first']} s, he had begun ({len(r['began'].split())} words): {r['began'][:90]!r}\n"
              f"  quiet after {r['on']} s, says {r['says'][:200]!r}" + (f" of {r['of'][:300]!r}" if r["of"] != r["says"] else "")
              + f"\n  heard: ...{r['heard'][-90:]!r}\n  told him what was still to come: {r['rest']}\n  'Okay, go on.' after {r['after']} s, "
              f"told to go on {r['go_on']} times: {place(r['goes'], r['heard'], ' '.join(r['rest'][-1:]))}")
        for text in r["goes"]:
            print(f"     ({len(text.split())} words) {text[:160]!r} ... {text[-60:]!r}")
    print("\n" + str(collections.Counter(place(r["goes"], r["heard"], " ".join(r["rest"][-1:])).split()[0] for r in good)))
    os._exit(0)


if __name__ == "__main__":
    asyncio.run(main())
