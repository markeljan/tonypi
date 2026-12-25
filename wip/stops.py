"""Somebody says a word or a sentence into his stories: what reaches his voice, how soon is he quiet, and what does he answer?
The voice service as on the robot, the real voice at ElevenLabs, the computed room of rehearsal.py. Nothing is heard and
nothing moves.

    uv run python wip/stops.py FILE [WAY,...]       FILE: a signed address (wss://...), good for 15 minutes

Each way with four voices of the Mac and six lines, all at once (about 100 seconds). What each process logs goes to
stops-*.log beside FILE."""
import asyncio
import json
import logging
import re
import subprocess
import sys
import time
from pathlib import Path

# he is told in words what somebody said over him | he hears it cut out of his own voice, as until 2026-12-23
WAYS = tuple(sys.argv[2].split(",")) if len(sys.argv) == 3 else ("text", "sound")
MANY = ("Samantha", "Daniel", "Karen", "Moira")
LEVELS = (600, 1200, 2000)  # of the person: 29, 35 and 40 dB over the quiet
LINES = ["Stop.", "Wait.", "And then bow.", "Stop, what time is it?", "Teddy, how is your battery?", "What did I say about my car?"]
STORIES = ("a bear who lost his hat", "a ship in a storm", "two old friends", "a clock that ran backwards", "the last train home",
           "a garden in winter")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


async def evening(r, way: str, voice: str, n: int) -> list[dict]:
    hub, rows = r.service.Hub(), []
    hub.live._account = r.Address(r.file.read_text().split()[0])
    tasks = [asyncio.create_task(hub.main())]
    await asyncio.sleep(3)
    sounds = {line: r.recorded(line, voice).astype(float) for line in LINES}
    speaker = hub.audio.speaker
    for i, story in enumerate(STORIES):
        line, soon = LINES[(i + 2 * n) % len(LINES)], (0.8, 3.0)[(i + n) % 2]
        if not (hub.live.talk and hub.live.voice_on):
            await hub.wake("a test", hold=False)
        t0 = time.monotonic()
        await hub.live.talk.tell(f"Tell me a long story about {story}, at least ten sentences. Do not ask me anything.")
        while speaker.until < t0 and time.monotonic() < t0 + 8:
            await asyncio.sleep(0.02)
        await asyncio.sleep(soon + 0.11 * i)
        r.events.clear()
        x, level, ws = sounds[line], LEVELS[(i + n) % len(LEVELS)], line.split()
        r.room.words = x * level / (x ** 2).mean() ** 0.5
        took, t0, talked = len(x) / r.MIC_RATE, time.monotonic(), hub.audio.talking
        end = t0 + took
        r.spoken.extend((t0 + took * (k + 1) / len(ws) + 0.35, " ".join(ws[:k + 1])) for k in range(len(ws)))
        cuts, quiet = speaker.cuts, None
        while time.monotonic() < end + 8:
            await asyncio.sleep(0.02)
            if speaker.cuts > cuts and quiet is None:
                quiet = time.monotonic() - end
            said = [v for t, k, v in r.events if k == "will say" and quiet is not None]
            if said and (len(said[-1].split()) > 25 or time.monotonic() > speaker.until + 1.2) and not hub.live.talk.calls:
                break
        first = next((round(t - end, 2) for t, k, _ in r.events if k == "speaks" and quiet is not None and t > end + quiet), None)
        heard = [(round(t - end, 2), v) for t, k, v in r.events if k == "heard"]
        rows.append({"way": way, "voice": voice, "level": level, "line": line, "soon": soon, "talked": talked,
                     "quiet": quiet and round(quiet, 2), "heard": heard, "answers after": first,
                     "says": [(round(t - end, 2), v[:120]) for t, k, v in r.events if k in ("will say", "calls")],
                     "goes_on": any(len(v.split()) > 25 for _, k, v in r.events if k == "will say")})
        speaker.cut()
        await asyncio.sleep(0.7)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    if hub.live.talk:
        await hub.live.talk.close()
    return rows


def child(way: str, voice: str, n: int) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    import rehearsal as r

    logging.basicConfig(level=logging.INFO, filename=r.file.with_name(f"stops-{way}-{voice}.log"), filemode="w",
                        format="%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    r.patch()
    if way == "sound":
        s = r.service

        def over_him(self, text: str) -> None:
            stop, wait, many, now = s.STOP_WORDS.match(text), s.WAIT_WORDS.match(text), len(text.split()), time.monotonic()
            if now - self.audio.began_t < s.READ_LATE_S or now - self.last_heard_t < 2 and s.part_of(text, self.answering):
                return
            if not stop and not self.engine.talked_over(text):
                return
            if not (stop or wait) and many == 1 and now < self.audio.voice_until:
                self.word_over_t = now
                return
            self.live.talk.interrupted()
            self.let_in(max(0.6 + 0.35 * many, self.audio.others_s()))
        s.Hub._over_him = over_him
    proc = r.tonyd()
    try:
        for _ in range(200):
            if (r.RUN / "tonyd.sock").exists() or proc.poll() is not None:
                break
            time.sleep(0.1)
        time.sleep(1.5)
        print("ROWS " + json.dumps(asyncio.run(evening(r, way, voice, n))), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(8)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    jobs = [(way, voice, n) for n, voice in enumerate(MANY) for way in WAYS]
    procs = [subprocess.Popen([sys.executable, __file__, sys.argv[1], way, voice, str(n)], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) for way, voice, n in jobs]
    rows = []
    for job, p in zip(jobs, procs):
        out = p.communicate()[0]
        got = next((ln for ln in out.splitlines() if ln.startswith("ROWS ")), "")
        rows += json.loads(got[5:]) if got else []
        if not got:
            print(job, "gave nothing:\n" + out[-1500:])
    print(f"{'':<8}{'words that arrived':>20}{'nothing arrived':>18}{'quiet after':>13}{'answers after':>15}{'another story':>15}")
    for way in WAYS:
        mine = [x for x in rows if x["way"] == way and x["talked"]]
        got = [words(" ".join(v for _, v in x["heard"])) for x in mine]
        share = [sum(w in g for w in words(x["line"])) / len(words(x["line"])) for x, g in zip(mine, got)]
        quiet, first = (sorted(9 if x[k] is None else x[k] for x in mine) for k in ("quiet", "answers after"))
        if mine:
            print(f"{way:<8}{sum(share) / len(share):>20.0%}{sum(not g for g in got):>12} of {len(mine)}{quiet[len(quiet) // 2]:>11.2f} s"
                  f"{first[len(first) // 2]:>13.2f} s{sum(x['goes_on'] for x in mine):>15}")
    for x in sorted(rows, key=lambda x: (x["line"], WAYS.index(x["way"]), x["voice"])):
        print(json.dumps(x, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) > 3:
        child(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        main()
