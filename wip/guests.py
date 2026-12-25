"""People talk to each other, on the phone and to him. What does he answer, what does anybody hear of an answer to somebody else's
words, and does he get slower for whoever talks to him? The voice service as on the robot, the real voice at ElevenLabs, the
computed room of rehearsal.py, and Claude on the plan of this Mac telling whom a sentence was for. Nothing is heard and nothing
moves.

    uv run python wip/guests.py FILE [SCENE,SCENE,...]       FILE: a signed address (wss://...), good for 15 minutes

Each scene is played with the second opinion and without it (WAYS=now: only with it), eight conversations at once. "!" was for him, "-" for somebody else,
"." was said to him but needs no answer. What each process logs goes to guests-*.log beside FILE."""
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

WAYS = tuple(os.environ.get("WAYS", "now,before").split(","))
OURS, THEIRS = ("Samantha", "Daniel", "Karen"), ("Moira", "Rishi", "Tessa")
sys.path[:0] = [str(Path(__file__).parent), "src"]


def scenes() -> dict[str, list[tuple[str, str]]]:
    import whom2

    more = {"walk": """
! Good morning, Teddy.
! Did you sleep well?
. I slept like a stone.
! Look up.
- Mia, breakfast is ready!
- Do you want milk or juice?
- Put your bag next to the door, please.
! Wave to Mia.
- Bye, sweetheart, have fun at school.
! Now it's just you and me.
! What should we do today?""", "visit": """
! Do you hear the door?
- Come in, come in, it's open!
- Oh wow, you painted the walls.
- Yes, last weekend, it took us two days.
! Teddy, this is my neighbour.
. Hi there, little guy.
! Do a bow for her.
- He is so cute, where can I get one?
- You can't, I put him together myself.
! Tell her how tall you are.
- I have to go, the kids are waiting.
! Was that nice of me?"""}
    texts = {**whom2.SCENES, **more}
    return {name: [(line[0], line[2:]) for line in text.strip().splitlines() if line[0] != "T"] for name, text in texts.items()}


async def evening(r, way: str, scene: str, lines: list[tuple[str, str]], n: int, log: list) -> list[dict]:
    hub, rows = r.service.Hub(), []
    hub.live._account = r.Address(r.file.read_text().split()[0])
    tasks = [asyncio.create_task(hub.main())]
    await asyncio.sleep(3)
    voice = {"!": OURS[n % 3], ".": OURS[n % 3], "-": THEIRS[n % 3]}
    if scene in ("doctor", "game", "news", "dog", "music", "meeting"):  # on the phone, or alone with a dog: the same person
        voice["-"] = voice["!"]
    sounds = {line: r.recorded(line, voice[mark]) for mark, line in lines}
    for i, (mark, line) in enumerate(lines):
        x = sounds[line].astype(float)
        r.room.words = x * (1200 if mark != "-" else 900) / (x ** 2).mean() ** 0.5
        t0, took, ws = time.monotonic(), len(x) / r.MIC_RATE, line.split()
        r.events.clear(), log.clear()
        r.spoken.extend((t0 + took * (k + 1) / len(ws) + 0.35, " ".join(ws[:k + 1])) for k in range(len(ws)))
        end, talked, first, last = t0 + took, 0.0, None, time.monotonic()
        quiet = end
        while (now := time.monotonic()) < end + 14:
            if hub.audio.talking and now > t0:
                talked, first, quiet = talked + now - last, first or now, max(quiet, now)
            last, talk, body = now, hub.live.talk, hub.body_now()
            if talk and (talk.calls or talk.held) or body and body.busy:
                quiet = max(quiet, now)
            called = max((t for t, k, _ in r.events if k == "calls"), default=0.0)  # and what he says after it
            if now > end + (3.4 if mark == "!" and not talked else 2.2) and now > quiet + 0.8 and now > called + 2.5:
                break
            await asyncio.sleep(0.01)
        whom = hub.live.talk and hub.live.talk.whom
        rows.append({"way": way, "scene": scene, "mark": mark, "line": line, "first": first and round(first - end, 2), "talked": round(talked, 2),
                     "heard": [(round(t - end, 2), v) for t, k, v in r.events if k == "heard"],
                     "says": [v for _, k, v in r.events if k == "will say"], "calls": [v for _, k, v in r.events if k == "calls"],
                     "refused": sum(k == "refused" for _, k, _ in r.events), "others": bool(whom and whom.others),
                     "told": [v[:60] for _, k, v in r.events if k == "is told"], "log": [(round(t - end, 2), v) for t, v in log]})
        r.spoken.clear()
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    if hub.live.talk:
        await hub.live.talk.close()
    return rows


def child(way: str, scene: str, n: int) -> None:
    os.environ["TONYPI_MODEL_WHOM"] = "claude:claude-opus-5-6:low" if way == "now" else "none"
    import rehearsal as r

    logging.basicConfig(level=logging.INFO, filename=r.file.with_name(f"guests-{way}-{scene}.log"), filemode="w",
                        format="%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    log: list = []

    class Notes(logging.Handler):
        def emit(self, rec):
            if rec.name in ("tonypi.voice.whom", "tonypi.voice.eleven"):
                log.append((time.monotonic(), rec.getMessage()[:90]))
    logging.getLogger("tonypi").addHandler(Notes())
    binary = r.models.binary
    r.patch()
    r.models.binary = lambda name: binary(name) if name == "claude" and way == "now" else None
    answer = r.eleven.ElevenTalk._answer

    async def answers(self, call_id, name, result):
        if result is r.eleven.NOT_FOR_HIM:
            r.note("refused", name)
        await answer(self, call_id, name, result)
    r.eleven.ElevenTalk._answer = answers
    proc = r.tonyd()
    try:
        for _ in range(200):
            if (r.RUN / "tonyd.sock").exists() or proc.poll() is not None:
                break
            time.sleep(0.1)
        time.sleep(1.5)
        print("ROWS " + json.dumps(asyncio.run(evening(r, way, scene, scenes()[scene], n, log))), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(8)
        except subprocess.TimeoutExpired:
            proc.kill()


def spread(xs: list[float]) -> str:
    return f"{statistics.median(xs):5.2f}, 9 of 10 below {sorted(xs)[int(0.9 * len(xs))]:.2f}, worst {max(xs):.2f}" if xs else "    -"


def main() -> None:
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else list(scenes())
    jobs = [(way, scene, n) for n, scene in enumerate(names) for way in WAYS]
    rows, t0 = [], time.monotonic()
    for k in range(0, len(jobs), 8):
        procs = [subprocess.Popen([sys.executable, __file__, sys.argv[1], *map(str, job)], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) for job in jobs[k:k + 8]]
        for job, p in zip(jobs[k:], procs):
            out = p.communicate()[0]
            got = next((ln for ln in out.splitlines() if ln.startswith("ROWS ")), "")
            rows += json.loads(got[5:]) if got else []
            if not got:
                print(job, "gave nothing:\n" + out[-1500:])
    print(f"{len(rows)} lines in {time.monotonic() - t0:.0f} s")
    Path(sys.argv[1]).with_name("guests.json").write_text(json.dumps(rows, indent=1))
    for x in rows:
        x["acts"] = [c for c in x["calls"] if not c.startswith(("stop", "recall", "feel"))]
    for way in WAYS:
        mine, other, none = ([x for x in rows if x["way"] == way and x["mark"] == m] for m in "!-.")
        print(f"\n{way}: for him {len(mine)}: answered or done {sum(x['talked'] > 0.3 or bool(x['acts']) for x in mine)}, silent "
              f"{sum(x['talked'] <= 0.3 and not x['acts'] for x in mine)}; said to him without need of an answer: answered "
              f"{sum(x['talked'] > 0.3 for x in none)} of {len(none)}")
        print(f"  for others {len(other)}: he talked {sum(x['talked'] > 0.05 for x in other)}, of these cut short within a second "
              f"{sum(0.05 < x['talked'] < 1 for x in other)}; seconds that were heard: {spread([x['talked'] for x in other if x['talked'] > 0.05])}; "
              f"did something {sum(bool(x['acts']) for x in other)}, was kept from it {sum(x['refused'] for x in other)}")
        soon = {False: [], True: []}
        for a, b in zip(rows, rows[1:]):
            if b["way"] == way and b["mark"] == "!" and b["first"] and b["first"] > 0 and a["scene"] == b["scene"]:
                soon[a["mark"] == "-"].append(b["first"])
        print(f"  seconds from the last word to his first sound, in a talk with him: {spread(soon[False])}\n"
              f"  ... after something for somebody else: {spread(soon[True])}")
    logs = [(x, t, v) for x in rows if x["way"] == "now" for t, v in x["log"]]
    whole = [float(m[1]) for _, _, v in logs if (m := re.match(r"for him: \d+ of 100, known after ([\d.]+)", v))]
    part = [float(m[1]) for _, _, v in logs if (m := re.match(r"for him: \d+ of 100 so far, known after ([\d.]+)", v))]
    print(f"\nverdicts: whole {len(whole)}: {spread(whole)}; so far {len(part)}: {spread(part)}")
    for few, many in ((1, 4), (5, 5), (6, 8), (9, 99)):
        after = [t for x in rows if x["way"] == "now" and few <= len(x["line"].split()) <= many
                 for t in [next((t for t, v in x["log"] if re.match(r"for him: \d+ of 100, known", v)), None)] if t is not None]
        print(f"  the whole verdict on {few} to {many} words was there so long after the last one: {spread(after)}")
    print("he waited: " + spread([float(m[1]) for _, _, v in logs if (m := re.match(r"he waited ([\d.]+)", v))]))
    print("log:", dict(collections.Counter(re.sub(r"[\d.]+|'.*'", "#", v)[:60] for _, _, v in logs)))
    for title, bad in (
            ("for him, and silent", lambda x: x["mark"] == "!" and x["talked"] <= 0.3 and not x["acts"]),
            ("for somebody else, and he was heard or did something", lambda x: x["mark"] == "-" and (x["talked"] > 0.05 or x["acts"])),
            ("for him, first sound later than 1.6 s", lambda x: x["mark"] == "!" and (x["first"] or 0) > 1.6 and not x["acts"])):
        for way in WAYS:
            print(f"\n## {title}, {way}")
            for x in rows:
                if x["way"] == way and bad(x):
                    print(f"  {x['scene']}: {x['line']!r} heard {x['heard']} first {x['first']} talked {x['talked']} says {x['says']} "
                          f"{x['acts']} told {x['told']} log {x['log']}")


if __name__ == "__main__":
    if len(sys.argv) > 3:
        child(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        main()
