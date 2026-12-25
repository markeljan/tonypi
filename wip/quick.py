"""Somebody answers him at once: they begin while he says his last word or right after it. How much of it reaches his voice,
and does he ever hear himself when nobody answers? The voice service as on the robot, the real voice at ElevenLabs, the
computed room of rehearsal.py. Nothing is heard and nothing moves.

    uv run python wip/quick.py FILE [now,before]       FILE: a signed address (wss://...), good for 15 minutes

Two ways (with and without the cure of 2026-12-23), four voices of the Mac and 16 exchanges each, all at once (4 minutes).
QUICK=short: only one or two words, begun within 0.1 s of his last one, and every event of an exchange without an answer.
What each process logs goes to quick-*.log beside FILE."""
import asyncio
import collections
import json
import logging
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

WAYS = tuple(sys.argv[2].split(",")) if len(sys.argv) == 3 else ("now", "before")
MANY = ("Samantha", "Daniel", "Karen", "Moira", "Rishi", "Tessa", "Fred", "Kathy")
LEVELS = (600, 1200, 2000)  # of the person: 29, 35 and 40 dB over the quiet
LINES = ["Yes.", "No, the other one.", "What did you do yesterday?", "", "Okay.", "Can you wave at me?", "Why?", "",
         "What did I say about my car?", "Not now.", "Do a squat.", "", "Tell me more about it.", "Maybe tomorrow.", "Really?", ""]
OFFSETS = (0.1, -0.3, 0.25, -0.1, 0.4, -0.6, 0.0)  # when they begin, seconds from his last word
SHORT = os.environ.get("QUICK") == "short"
if SHORT:
    LINES = ["Why?", "Okay.", "Really?", "Not now.", "Why?", "Yes.", "How?", "Go on.", "Why?", "Which one?", "Really?", "No.",
             "Why not?", "And then?", "Where?", "Why?"]
    OFFSETS = (-0.1, 0.0, 0.05)
THINGS = ("the rain", "bread", "old clocks", "the sea", "a kettle", "winter", "trains", "a hat", "the moon", "stairs", "a garden",
          "letters", "bees", "a lamp", "snow", "chairs")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def log_events():
    """Everything that is said to the agent and that it answers, for the exchanges in which nothing comes back."""
    from tonypi.voice.eleven import ElevenTalk

    seen, on, tell = collections.deque(maxlen=600), ElevenTalk._on, ElevenTalk._tell

    async def noted(self, m):
        ev = next((v for k, v in m.items() if k != "type" and isinstance(v, dict)), {})
        if m.get("type") != "ping":
            words = next((str(ev[k])[:60] for k in ("agent_response", "user_transcript", "corrected_agent_response", "vad_score") if k in ev), "")
            seen.append((time.monotonic(), m.get("type"), ev.get("event_id"), words))
        await on(self, m)

    async def noted_tell(self, text, answer, about=""):
        seen.append((time.monotonic(), "TOLD" if answer else "told by the way", None, text[:60]))
        await tell(self, text, answer, about)
    ElevenTalk._on, ElevenTalk._tell = noted, noted_tell
    return seen


async def evening(r, way: str, voice: str, n: int) -> list[dict]:
    seen = log_events()
    hub, rows = r.service.Hub(), []
    hub.live._account = r.Address(r.file.read_text().split()[0])
    tasks = [asyncio.create_task(hub.main())]
    await asyncio.sleep(3)
    sounds = {line: r.recorded(line, voice) for line in LINES if line}
    await hub.wake("a test", hold=False)
    speaker, lets, let_in = hub.audio.speaker, [], hub.audio.let_in
    hub.audio.let_in = lambda seconds, speed=1.5: (lets.append((round(time.monotonic() - last, 2), round(seconds, 2))), let_in(seconds, speed))
    last = 0.0
    for i, line in enumerate(LINES):
        level, offset = LEVELS[(i + n) % len(LEVELS)], OFFSETS[(i + 2 * n) % len(OFFSETS)]
        if not (hub.live.talk and hub.live.voice_on):
            await hub.wake("a test", hold=False)
        r.events.clear(), lets.clear()
        t0 = time.monotonic()
        await hub.live.talk.tell(f"Say one short sentence about {THINGS[i]}. Do not ask me anything.")
        while speaker.until < t0 and time.monotonic() < t0 + 8:
            await asyncio.sleep(0.01)
        began, since, until = time.monotonic(), time.monotonic(), speaker.until
        while time.monotonic() < speaker.until + min(offset, 0) or time.monotonic() < since + 0.3:
            await asyncio.sleep(0.005)
            if speaker.until > until + 0.001:  # there is more to come
                since, until = time.monotonic(), speaker.until
        last = speaker.until
        await asyncio.sleep(max(0.0, last + offset - time.monotonic()))
        his = " ".join(v for _, k, v in r.events if k == "will say")
        t1, took = time.monotonic(), 0.0
        if line:
            r.events.clear()
            x = sounds[line].astype(float)
            r.room.words = x * level / (x ** 2).mean() ** 0.5
            took, ws = len(x) / r.MIC_RATE, line.split()
            r.spoken.extend((t1 + took * (k + 1) / len(ws) + 0.35, " ".join(ws[:k + 1])) for k in range(len(ws)))
        end = t1 + took
        while time.monotonic() < max(end, last) + (6 if line else 3):
            await asyncio.sleep(0.02)
            if any(k == "heard" for _, k, _ in r.events) and not hub.audio.talking and not hub.live.talk.calls and \
                    time.monotonic() > max(speaker.until, end) + (1.8 if speaker.until > end else 5):
                break
        heard = [(round(t - end, 2), v) for t, k, v in r.events if k == "heard"]
        rows.append({"way": way, "voice": voice, "level": level, "line": line, "began": round(t1 - last, 2), "his": his,
                     "took": round(last - began, 2), "heard": heard, "let_in": lets[:3], "whirrs": hub.audio.whirrs,
                     "says": [(round(t - end, 2), k, v) for t, k, v in r.events if k in ("speaks", "will say", "calls") and t > last]})
        if line and not any(k == "speaks" and t > end for t, k, _ in r.events):
            rows[-1]["events"] = [(round(t - end, 2), *what) for t, *what in seen if t > last - 1]
        r.spoken.clear()
        await asyncio.sleep(1.0)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    if hub.live.talk:
        await hub.live.talk.close()
    print(f"{way} {voice}: microphone at {hub.audio.mic_db} dB, {hub.audio.echo.filter.lessons} lessons", flush=True)
    return rows


def child(way: str, voice: str, n: int) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    import rehearsal as r

    logging.basicConfig(level=logging.INFO, filename=r.file.with_name(f"quick-{way}-{voice}.log"), filemode="w",
                        format="%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    r.patch()
    if way == "before":
        from tonypi.voice.echo import Gate
        r.audio.Audio.others_s = lambda self: 0.0
        Gate.DIES = 0.6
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


def voices() -> list[str]:
    many = 8 // len(WAYS)
    if sys.platform != "darwin":
        return list(MANY[:many])
    have = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    return [v for v in MANY if re.search(rf"^{v}\s", have, re.M)][:many]


def main() -> None:
    file = sys.argv[1]
    jobs = [(way, voice, n) for n, voice in enumerate(voices()) for way in WAYS]
    procs = [subprocess.Popen([sys.executable, __file__, file, way, voice, str(n)], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) for way, voice, n in jobs]
    rows = []
    for job, p in zip(jobs, procs):
        out = p.communicate()[0]
        got = next((ln for ln in out.splitlines() if ln.startswith("ROWS ")), "")
        rows += json.loads(got[5:]) if got else []
        print(*[ln for ln in out.splitlines() if ": microphone at " in ln] if got else [job, "gave nothing:\n" + out[-1500:]])
    for x in rows:
        a, b = words(x["line"]), words(" ".join(v for _, v in x["heard"]))
        x["share"] = sum(w in b for w in a) / max(1, len(a))
        x["begins"] = bool(a) and a[0] in b
        x["first"] = x["heard"][0][0] if x["heard"] else 9
        x["his_words"] = sorted(set(b) & set(words(x["his"])) - set(a))
    print("\nshare of the words that arrived (whole sentences, first words) | heard .. s after the last word | nobody answered: he heard something")
    for way in WAYS:
        for name, lo, hi in (("began before his last word was over", -9, -0.02), ("began after it", -0.02, 9), ("all", -9, 9)):
            r = [x for x in rows if x["way"] == way and x["line"] and lo <= x["began"] < hi]
            if r:
                print(f"{way:<7} {name:<36} {statistics.mean(x['share'] for x in r):4.0%} ({sum(x['share'] > 0.99 for x in r)}, "
                      f"{sum(x['begins'] for x in r)} of {len(r)}) | {statistics.median(x['first'] for x in r):5.2f}")
        alone = [x for x in rows if x["way"] == way and not x["line"]]
        print(f"{way:<7} nobody answered: {sum(bool(x['heard']) for x in alone)} of {len(alone)} times he heard something, let in {sum(bool(x['let_in']) for x in alone)};"
              f" his own words in {sum(bool(x['his_words']) for x in rows if x['way'] == way)} of {sum(x['way'] == way for x in rows)}")
    asked = [x for x in rows if x["line"]]
    late = sorted(min([t for t, k, _ in x["says"] if k == "speaks" and t > 0] or [99]) for x in asked)
    print(f"no sound of an answer after {sum(t == 99 for t in late)} of {len(late)}; the others after {late[len(late) // 2]} s (median), "
          f"{sum(1.6 < t < 99 for t in late)} of them later than 1.6 s")
    for x in sorted(rows, key=lambda x: (x["line"], WAYS.index(x["way"]), x["began"])):
        print(json.dumps({k: v for k, v in x.items() if k not in ("begins", "first")}, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) > 3:
        child(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        main()
