"""Somebody talks over his stories, and ElevenLabs writes "The sea is..." into the history. He takes that for a way to talk and
leaves the next ones without an end; then he is told to go on (GO_ON in voice/talk.py). Does he? Real conversations held as
text: four stories are cut off, the next two are heard to their end. Nothing is heard and nothing moves.

    uv run python wip/cut.py FILE [ROUNDS] [A|G|H|N]        FILE: a signed address (wss://...), good for 15 minutes

A: as the code has it (DOTS in voice/talk.py, told him in passing before their words). G, H: other words for it. N: without it.
Everything goes to cut.jsonl beside FILE, and what the service sent in each conversation to events0.jsonl and so on."""
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["TONYPI_RUN_DIR"] = tempfile.mkdtemp(prefix="tony-", dir="/tmp")
sys.path[:0] = ["tools"]
import voice_check as vc  # noqa: E402

from tonypi.mind import models  # noqa: E402
from tonypi.voice import talk as talk_py  # noqa: E402

file = Path(sys.argv[1])
url = file.read_text().split()[0]
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 4
way = sys.argv[3] if len(sys.argv) > 3 else "A"
if way == "G":
    talk_py.DOTS = ("<senses>Where a line of yours ends in \"...\", they talked over you, and that story is over, unless they ask you "
                    "to go on with it. Every new story you tell whole, in one go.</senses>")
if way == "H":
    talk_py.DOTS = ("<senses>The dots at the end of a line of yours are only where they talked over you. Never end a line like that "
                    "yourself.</senses>")
STORIES = [("Tell me a long story about the sea.", "What is the capital of Norway?"),
           ("Tell me a story about a train, a long one.", "How much is seven times eight?"),
           ("Tell me a long story about a ship.", "What colour is a lemon?"),
           ("Tell me a long story about a garden in winter.", "How many legs has a spider?"),
           ("Tell me a long story about a bear.", ""), ("What day is it today?", ""), ("And now a story about a clock.", ""),
           ("Thank you, Teddy.", "")]


async def one(rows, n):
    brain, log = vc.Brain(), file.with_name(f"events{n}.jsonl").open("w")
    talk = vc.make(brain, next(r for r in models.routes("voice") if r.via == "eleven"), url, log)
    speaker, says, tell, texts, told = brain.audio.speaker, talk.says, talk.tell, [], []
    talk.says = lambda text: (texts.append(text.strip()), says(text))

    async def noted_tell(text, answer=True, more="", about=""):
        if text.startswith("<senses>"):
            told.append(round(time.monotonic() - speaker.until, 2))
        await tell(text, answer, more, about)
    talk.tell = noted_tell
    sends = talk._tell

    async def sent(text, answer=True, about=""):
        if about != "dots" or way != "N":
            print(json.dumps({"t": round(time.monotonic(), 3), "to him": text, "answer": answer}), file=log, flush=True)
            await sends(text, answer, about)
    talk._tell = sent
    mic = asyncio.create_task(vc.microphone(brain.audio))

    async def ask(line, cut_after=None):
        """His words. cut_after: only so many seconds of them are waited for."""
        speaker.first, t = 0.0, time.monotonic()
        texts.clear(), told.clear()
        talk.gone_on = 0  # `heard` does that when somebody speaks
        await tell(line)
        while not speaker.first and time.monotonic() - t < 12:
            await asyncio.sleep(0.01)
        if cut_after is not None:
            await asyncio.sleep(cut_after)
        else:
            while time.monotonic() < speaker.until + 2.5 and time.monotonic() - t < 200:
                await asyncio.sleep(0.05)
        return {"asked": line, "said": list(texts), "told": list(told), "cut": cut_after is not None,
                "sound": round(speaker.first - t, 2) if speaker.first else None, "took": round(time.monotonic() - t), "in": n}
    try:
        await talk.start()
        for line, between in STORIES:
            rows.append(await ask(line, 6 if between else None))
            if between:
                rows.append(await ask(between))
    except Exception as e:
        rows.append({"error": f"{type(e).__name__}: {str(e)[:200]}"})
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


async def main():
    rows, t0 = [], time.monotonic()
    await asyncio.gather(*(one(rows, n) for n in range(rounds)))
    file.with_name("cut.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    print(f"way {way}: {len(rows)} answers in {time.monotonic() - t0:.0f} s; errors: {[r['error'] for r in rows if 'error' in r]}")
    whole = [r for r in rows if r.get("said") and not r["cut"]]
    print(f"heard to the end {len(whole)}, told to go on in {sum(bool(r['told']) for r in whole)}, still end in dots "
          f"{sum(r['said'][-1].endswith(('...', '…')) for r in whole)}")
    for line in [x for story, between in STORIES for x in (story, between) if x]:
        print(f"\n{line}")
        for r in (r for r in rows if r.get("asked") == line):
            print(f"  {'cut off' if r['cut'] else 'whole'}, in {r['in']}, {r['took']} s, {len(' '.join(r['said']).split())} words, told to go on "
                  f"{r['told']} s after his last sound")
            for text in r["said"]:
                print(f"     {text!r}" if not r["cut"] else f"     {text[:60]!r} ... {text[-20:]!r}")
    os._exit(0)


if __name__ == "__main__":
    asyncio.run(main())
