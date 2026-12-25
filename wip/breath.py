"""Somebody takes a breath in the middle of a sentence. Does he do what the whole sentence asks for? The voice service as
on the robot, the real voice at ElevenLabs, the computed room of rehearsal.py. Nothing is heard and nothing moves.

    uv run python wip/breath.py FILE     FILE: signed addresses (wss://...), one a line, each with a name before it

Two voices for each address, twelve sentences each, all at once (3 to 4 minutes)."""
import asyncio
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

LINES = [line.replace("@", f"[[slnc {500 if (i + k) % 2 else 900}]]") for k in range(2) for i, line in enumerate((
    "Walk forward @ three steps.", "I was thinking @ about going to bed.", "Do a squat, @ and then bow.",
    "What is @ the capital of France?", "Tell me @ what you can see.", "When I was young, @ we had a dog."))]
VOICES = ("Samantha", "Daniel")


def parts(x, rate: int) -> tuple[float, float]:
    """Where the breath begins and ends, in seconds."""
    import numpy as np
    n = rate // 50
    loud = np.array([np.abs(x[i:i + n]).max() > 300 for i in range(0, len(x) - n, n)])
    best, at, run = 0, 0, 0
    for i, on in enumerate(loud):
        run = 0 if on else run + 1
        if run > best:
            best, at = run, i + 1
    return (at - best) * 0.02, at * 0.02


async def evening(r, name: str, voice: str) -> list[dict]:
    hub, rows = r.service.Hub(), []
    hub.live._account = r.Address(dict(ln.split() for ln in r.file.read_text().splitlines())[name])
    tasks = [asyncio.create_task(hub.main()), asyncio.create_task(r.body(hub))]
    await asyncio.sleep(3)
    sounds = {line: r.recorded(line, voice) for line in LINES}
    end = time.monotonic()
    for line in LINES:
        await r.ready(hub, "", end)
        r.events.clear()
        x = sounds[line]
        a, b = parts(x, r.MIC_RATE)
        took, t0 = r.room.says(x), time.monotonic()
        first, second = (p.split() for p in (line.split("[[")[0], line.split("]]")[1]))
        r.spoken.extend((t0 + a * (i + 1) / len(first) + 0.35, " ".join(first[:i + 1])) for i in range(len(first)))
        if b - a > 0.4:  # the second pair of ears takes 0.3 s of quiet for the end of an utterance
            first = []
        r.spoken.extend((t0 + b + (took - b) * (i + 1) / len(second) + 0.35, " ".join([*first, *second[:i + 1]])) for i in range(len(second)))
        await asyncio.sleep(took)
        end = time.monotonic()
        await r.ready(hub, "", end)
        rows.append({"name": name, "voice": voice, "line": line, "breath": [round(a - took, 2), round(b - took, 2)],
                     "events": [(round(t - end, 2), k, v) for t, k, v in r.events
                                if k in ("heard", "calls", "speaks", "will say", "cut off", "moves", "his body", "STOP")]})
        end = time.monotonic() - 9
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    if hub.live.talk:
        await hub.live.talk.close()
    return rows


def child(name: str, voice: str) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    import rehearsal as r

    logging.basicConfig(level=logging.INFO, filename=r.file.with_name(f"breath-{name}-{voice}.log"), filemode="w",
                        format="%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    r.patch()
    proc = r.tonyd()
    try:
        for _ in range(200):
            if (r.RUN / "tonyd.sock").exists() or proc.poll() is not None:
                break
            time.sleep(0.1)
        time.sleep(1.5)
        print("ROWS " + json.dumps(asyncio.run(evening(r, name, voice))), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(8)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    file = Path(sys.argv[1])
    jobs = [(ln.split()[0], voice) for ln in file.read_text().splitlines() if ln.strip() for voice in VOICES]
    procs = [subprocess.Popen([sys.executable, __file__, str(file), *job], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) for job in jobs]
    rows = []
    for job, p in zip(jobs, procs):
        out = p.communicate()[0]
        got = next((ln for ln in out.splitlines() if ln.startswith("ROWS ")), "")
        rows += json.loads(got[5:]) if got else []
        if not got:
            print(job, "gave nothing:\n" + out[-1500:])
    for x in sorted(rows, key=lambda x: (x["line"], x["name"], x["voice"])):
        print(f"{x['line']}   {x['name']}, {x['voice']}, breath from {x['breath'][0]} to {x['breath'][1]} s before the end")
        for t, k, v in x["events"]:
            print(f"    {t:6.2f} {k:<9} {v}")


if __name__ == "__main__":
    child(*sys.argv[2:]) if len(sys.argv) > 3 else main()
