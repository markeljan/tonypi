"""On the robot, without sound: the recording $TONYPI_RUN_DIR/echo2.npz (his voice in his own microphone, 17 dB) through
the filter as it is in the service now. Numbers, and what the real second pair of ears makes of sentences mixed into it.

    uv run python wip/ears.py [numbers]      numbers: without the live transcription"""
import asyncio
import collections
import os
import re
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path[:0] = ["src", "wip"]
import echo as old  # noqa: E402
from tonypi.voice import audio as A  # noqa: E402
from tonypi.voice.live import LiveBrain  # noqa: E402

C, R = A.MIC_CHUNK, A.MIC_RATE
BANDS = ((300, 600), (600, 1200), (1200, 2500), (2500, 4000), (4000, 7900))


def through(mic, far, talks, echo=None):
    """What `Echo` makes of it, what its filter alone leaves, and ms a piece."""
    given = collections.deque()
    e = echo or A.Echo(given)
    e._beside = given.popleft
    out, linear, gone, call = [], [], [], e.filter.__call__

    class Spy:
        def __getattr__(self, name):
            return getattr(real, name)

        def __call__(self, m, f):
            left, him = call(m, f)
            linear.append(left)
            return left, him
    real, e.filter = e.filter, Spy()
    t0 = time.perf_counter()
    for k in range(len(mic) // C):
        given.append(far[k * 3 * C:(k + 1) * 3 * C].tobytes())
        n = len(linear)
        got = e.clean(mic[k * C:(k + 1) * C].tobytes(), bool(talks[k]))
        if len(linear) == n:
            linear.append(mic[k * C:(k + 1) * C].astype(np.float32))
        out.append(np.frombuffer(got, np.int16))
        gone.append(not any(got))
    ms = 1000 * (time.perf_counter() - t0) / (len(mic) // C)
    e.filter = real
    return np.concatenate(out), np.concatenate(linear), np.array(gone), ms, e


def bands(x):
    p = (np.abs(np.fft.rfft(x[:len(x) // 1024 * 1024].reshape(-1, 1024) * np.hanning(1024), axis=1)) ** 2).mean(0)
    return np.array([p[lo * 1024 // R:hi * 1024 // R].sum() for lo, hi in BANDS])


def share(text, heard):
    said, got = (re.findall(r"[a-z']+", t.lower()) for t in (text, heard))
    return sum(w in got for w in said) / len(said)


async def main():
    d = np.load(old.FILE)
    near, far, talks, louder = d["near"], d["far"], d["talks"], float(d["louder"])
    first = int(np.argmax(np.abs(far) > 300)) // 3
    end = len(far) // 3 - int(np.argmax(np.abs(far[::-1]) > 300)) // 3
    quiet, him = old.rms(near[R:first]), slice(first + R, min(end, len(near)))
    loud = near[him].astype(np.int32)
    print(f"microphone at 17 dB: quiet {quiet:.0f}; he talks from {first / R:.1f} to {end / R:.1f} s: {old.rms(loud):.0f}, peak "
          f"{np.abs(loud).max()}, clipped {100 * np.mean(np.abs(loud) >= 32700):.2f} % of the samples, in "
          f"{100 * np.mean(np.abs(loud[:len(loud) // C * C].reshape(-1, C)).max(1) >= 32700):.0f} % of the pieces of 20 ms")
    try:
        full = np.load(os.path.join(os.environ["TONYPI_RUN_DIR"], "echo.npz"))["near"]
        print(f"the quiet at 31 dB: {old.rms(full[R // 2:2 * R]):.0f} (5 times as much would be the gain alone)")
    except Exception as e:
        print("the first recording:", type(e).__name__, e)
    _, _, _, _, e = through(near, far, talks)
    for i in range(6):  # as if he had talked for a minute before
        _, _, _, _, e = through(near, far, talks, e)
    for name, echo in (("new", None), ("after a minute", e)):
        import copy
        out, linear, gone, ms, _ = through(near, far, talks, copy.deepcopy(echo))
        print(f"{name}: {ms:.2f} ms a piece; the filter takes out {old.rms(loud) / old.rms(linear[him]):.1f} times = "
              f"{20 * np.log10(old.rms(loud) / old.rms(linear[him])):.0f} dB, what is left is "
              f"{20 * np.log10(old.rms(linear[him]) / quiet):.0f} dB over the quiet; the gate is shut "
              f"{100 * gone[him.start // C:him.stop // C].mean():.0f} % of the time")
        print("   per band: " + ", ".join(f"{lo}-{hi} Hz {db:.0f} dB" for (lo, hi), db in
                                          zip(BANDS, 10 * np.log10(bands(near[him].astype(float)) / bands(linear[him])))))
        print("   every 0.5 s, dB over the quiet: " + old.profile(near, quiet) + "\n   what the filter leaves:         "
              + old.profile(linear, quiet))
    if "numbers" in sys.argv:
        return
    # himself alone, four times: whatever is not his own words would make him stop and answer himself
    jobs = [(A.louder(through(near, far, talks, copy.deepcopy(x))[0].tobytes(), louder), "", -i)
            for i, x in enumerate((None, None, e, e))]
    at = first + int(1.5 * R)
    for i, text in enumerate(old.HUMAN):
        h = d[f"human{i}"].astype(np.float64)
        h = h[np.argmax(np.abs(h) > 300):]
        level = old.rms(h[np.abs(h) > 0.05 * np.abs(h).max()])
        for db in (25, 30, 35, 40):
            mic, part = near.astype(np.float64), h[:len(near) - at] * quiet * 10 ** (db / 20) / level
            mic[at:at + len(part)] += part
            out = through(mic.clip(-32768, 32767).astype(np.int16), far, talks, copy.deepcopy(e))[0]
            jobs.append((A.louder(out.tobytes(), louder), text, db))
    print(f"sentences begin at {at / R:.1f} s")
    heard, table = {}, collections.defaultdict(list)

    async def listen(raw, text, db):
        heard[text, db], news = await words_of(np.frombuffer(raw, np.int16))
        if not text:
            brain = LiveBrain(SimpleNamespace(audio=SimpleNamespace(voice_until=time.monotonic() + 99)))
            brain.last_lines.append(old.SAYS)
            print(f"himself alone, {'fresh' if db > -2 else 'after a minute'}: " + (
                "; ".join(f"{t:.1f} s {w!r}{'.' if p else ''} {'his own' if brain.own_words(w, p) else 'NOT HIS OWN'}"
                          for t, w, p in news) or "nothing"), flush=True)
    for k in range(0, len(jobs), 4):
        await asyncio.gather(*(listen(*j) for j in jobs[k:k + 4]))
    for (text, db), got in heard.items():
        if text:
            print(f"  {text} ({db} dB): {got!r}")
            table[db].append(share(text, got))
    print("words that arrive: " + ", ".join(f"{db} dB {100 * np.mean(v):.0f} %" for db, v in sorted(table.items())))


async def words_of(x):
    """The second pair of ears, as in the service, on x in real time: the whole text, and when it told what."""
    a, news, done, t0 = A.Audio(), [], asyncio.Event(), time.monotonic()

    def note(text, paused=False):
        news.append((time.monotonic() - t0, text, paused))
    ears = asyncio.create_task(old.read_along(a, note, lambda: not done.is_set()))
    await asyncio.sleep(1.2)
    t0 = time.monotonic()
    for i in range(0, len(x) - C, C):
        for f in a.open_listeners:
            f(x[i:i + C].tobytes())
        await asyncio.sleep(max(0, t0 + (i + C) / R - time.monotonic()))
    await asyncio.sleep(1.2)
    done.set()
    await asyncio.wait([ears], timeout=3)
    ears.cancel()
    whole = [w for _, w, p in news if p] + [w for _, w, p in news[-1:] if not p]
    return " | ".join(whole), news


if __name__ == "__main__":
    asyncio.run(main())
