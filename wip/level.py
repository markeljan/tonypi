"""On the robot, without sound: how loud the room, his servos and people are, as his startle reflex measures it (dB over
the quiet, `companion/hearing.py`), and what his body did meanwhile. tonypi-voice goes on running. Numbers only: the
recording is deleted again.

    .venv/bin/python wip/level.py [SECONDS]      at most 60; without TONYPI_RUN_DIR, or it finds no robot"""
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from tonypi.companion.hearing import CHUNK_S, Hearing  # noqa: E402
from tonypi.core.feed import BodyFeed  # noqa: E402
from tonypi.voice.client import VoiceClient  # noqa: E402

seconds = min(60.0, float(sys.argv[1]) if len(sys.argv) > 1 else 30.0)
body, over = [], threading.Event()


def watch():
    feed = BodyFeed()
    while not over.wait(0.05):
        s = feed.latest(0.5)
        body.append((time.monotonic(), s.move if s and s.busy else ""))


threading.Thread(target=watch, daemon=True).start()
with tempfile.TemporaryDirectory() as d:
    Path(d).chmod(0o755)
    path, client, t0 = Path(d) / "room.wav", VoiceClient(), time.monotonic()
    client.call("record", timeout=seconds + 10, seconds=seconds, path=str(path))
    over.set()
    with wave.open(str(path)) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
n = int(16_000 * CHUNK_S)
chunks = [pcm[i:i + n] for i in range(0, len(pcm) - n + 1, n)]
level = np.array([Hearing.rms(c) for c in chunks])
heard = level[level > 0]  # while he talks the pieces are empty
now = [0.0]
h = Hearing(clock=lambda: now[0])
h.floor = float(np.percentile(heard, 20)) if len(heard) else 300.0
print(f"{len(chunks) * CHUNK_S:.0f} s, of which he talked {np.mean(level == 0):.0%}; the quiet {h.floor:.0f}, the loudest piece "
      f"{np.abs(pcm.astype(int)).max()} of 32767")
at_work = np.array([any(name for t, name in body if abs(t - t0 - i * CHUNK_S) < 0.05) for i in range(len(chunks))])
for what, which in ("his body still", ~at_work & (level > 0)), ("his body moving", at_work & (level > 0)):
    if which.any():
        db = 20 * np.log10(np.maximum(level[which], 1) / h.floor)
        print(f"{what}, {which.sum() * CHUNK_S:.0f} s: " + ", ".join(
            f"{p} % of the time under {np.percentile(db, p):.0f} dB" for p in (50, 90, 99, 100)))
for i, c in enumerate(chunks):
    now[0] = (i + 1) * CHUNK_S
    for ev in h.feed(c.tobytes(), deaf=not level[i]):
        if ev == "offset":
            s = h.last
            did = sorted({name for t, name in body if name and s.start <= t - t0 <= s.end})
            print(f"  {s.start:5.1f} s, {s.seconds:4.1f} s long: mean {s.mean_db:.0f}, held {s.held_db:.0f}, peak {s.peak_db:.0f} dB"
                  + (f", while he did {', '.join(did)}" if did else ""))
        elif ev in ("startle", "shout"):
            print(f"  {now[0]:5.1f} s: {ev}")
