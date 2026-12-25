"""On the robot, without sound: the recording in $TONYPI_RUN_DIR/echo2.npz again, with an adaptive filter of our own
before or instead of WebRTC's canceller. Numbers, and what a live transcription makes of sentences mixed into it."""
import asyncio
import collections
import os
import sys
import time

import numpy as np

sys.path[:0] = ["src", "wip"]
import echo as old  # noqa: E402  (its __main__ part is guarded below)
from linear import B, Linear  # noqa: E402
from tonypi.voice import audio as A  # noqa: E402

RUN = os.environ["TONYPI_RUN_DIR"]
R = A.MIC_RATE


def db(x, quiet):
    return 20 * np.log10(old.rms(x) / quiet)


def low(far):
    return np.convolve(np.concatenate((np.zeros(48), far.astype(float))), A.Echo.LOW_PASS, "valid")[::3][:len(far) // 3]


def linear(mic, far16, f):
    return np.concatenate([f(mic[i:i + B].astype(float), far16[i:i + B]) for i in range(0, len(mic) - B + 1, B)])


def webrtc(mic, far, talks):
    given = collections.deque()
    e = A.Echo(given)
    e._beside = given.popleft
    out = []
    for k in range(len(mic) // B):
        given.append(far[k * 3 * B:(k + 1) * 3 * B].tobytes())
        out.append(np.frombuffer(e.clean(mic[k * B:(k + 1) * B].tobytes(), bool(talks[k])), np.int16))
    return np.concatenate(out)


def pcm(x):
    return x.clip(-32768, 32767).astype(np.int16)


async def main():
    try:
        d = np.load(os.path.join(RUN, "echo.npz"))
        first = d["near"]
        print(f"the first recording, at full gain: quiet {old.rms(first[R // 2:2 * R]):.0f} (names: {list(d)})")
    except Exception as e:
        print("the first recording:", type(e).__name__, e)
    d = np.load(old.FILE)
    near, far, talks, times = d["near"], d["far"], d["talks"], float(d["louder"])
    start = int(np.argmax(np.abs(far) > 300)) // 3
    quiet = old.rms(near[R:start])
    f16 = low(far)
    n = min(len(near), len(f16)) // B * B
    near, f16 = near[:n], f16[:n]
    talk = slice(start + R, start + 8 * R)
    print(f"quiet {quiet:.0f}, he talks from {start / R:.1f} s; every 0.5 s, dB over quiet: {old.profile(near, quiet)}")
    ready = {}
    for parts in (8, 14, 20):
        f = Linear(parts=parts)
        t0 = time.perf_counter()
        one = linear(near, f16, f)
        ms = 1000 * (time.perf_counter() - t0) / (n / B)
        two = linear(near, f16, f)
        ready[parts] = f
        print(f"filter of {parts * 20} ms, {ms:.2f} ms a piece: new {old.profile(one, quiet)}\n     knows the room: {old.profile(two, quiet)}")
    spec = lambda x: np.abs(np.fft.rfft(x[:len(x) // 1024 * 1024].reshape(-1, 1024) * np.hanning(1024), axis=1)) ** 2
    a, b = spec(near[talk].astype(float)).mean(0), spec(two[talk]).mean(0)
    print("taken out per band: " + ", ".join(f"{lo}-{hi} Hz {10 * np.log10(a[lo * 1024 // R:hi * 1024 // R].sum() / b[lo * 1024 // R:hi * 1024 // R].sum()):.0f} dB"
                                               for lo, hi in ((100, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000))))
    import copy
    know = ready[14]

    def ways(mic):
        lin = linear(mic, f16, copy.deepcopy(know))
        return {"filter": lin, "filter, then webrtc": webrtc(pcm(lin), far, talks)}
    jobs = [(pcm(x * times), f"himself: {name}") for name, x in ways(near).items()]
    print("filter, then webrtc:", old.profile(webrtc(pcm(two), far, talks), quiet))
    at = start + int(2.0 * R)
    for i, text in enumerate(old.HUMAN):
        h = d[f"human{i}"].astype(np.float64)
        h = h[np.argmax(np.abs(h) > 300):]
        level = old.rms(h[np.abs(h) > 0.05 * np.abs(h).max()])
        for loud in (20, 30, 40):
            mic = near.astype(np.float64).copy()
            part = h[:len(mic) - at] * quiet * 10 ** (loud / 20) / level
            mic[at:at + len(part)] += part
            mic = pcm(mic)
            tried = ways(mic)
            if loud == 40:
                tried["webrtc alone"] = webrtc(mic, far, talks)
            jobs += [(pcm(x * times), f"{text!r} {loud} dB, {name}") for name, x in tried.items()]
    print(f"the sentences begin at {at / R:.1f} s")
    for k in range(0, len(jobs), 4):
        await asyncio.gather(*(old.hears(*j) for j in jobs[k:k + 4]))


asyncio.run(main())
