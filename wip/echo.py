"""On the robot. `record` (tonypi-voice stopped): his own voice in his own microphone, through the new audio code.
`measure`: numbers and what a live transcription makes of it. The recording stays in $TONYPI_RUN_DIR/echo2.npz."""
import asyncio
import collections
import os
import sys
import time

import numpy as np

sys.path.insert(0, "src")
from tonypi.mind.models import Route  # noqa: E402
from tonypi.voice import audio as A  # noqa: E402
from tonypi.voice.eleven import OUT_RATE, Account, read_along  # noqa: E402

SAYS = "I was being quiet. It is rather what I do best. You should go to bed now. I will still be here in the morning."
HUMAN = ["Teddy, stop.", "Stop.", "Teddy, what time is it?", "No, not like that."]
FILE = os.path.join(os.environ["TONYPI_RUN_DIR"], "echo2.npz")
C = A.MIC_CHUNK


async def speech(acc, text, voice, rate):
    r = await acc.http.post(f"/v1/text-to-speech/{voice}", params={"output_format": f"pcm_{rate}"},
                            json={"text": text, "model_id": "eleven_v4_turbo"})
    return np.frombuffer(r.raise_for_status().content, np.int16)


async def record():
    acc = Account(Route("eleven", "deepseek-v41-flash-1214", "none"))
    his = await speech(acc, SAYS, await acc.voice(), OUT_RATE)
    other = (await acc._call("GET", "/v2/voices", params={"category": "premade", "page_size": 1}))["voices"][0]["voice_id"]
    human = [await speech(acc, t, other, A.MIC_RATE) for t in HUMAN]
    a, near, far, left, talks = A.Audio(), [], [], [], []
    clean, beside = a.echo.clean, a.echo._beside

    def beside_():
        far.append(b := beside())
        return b

    def clean_(chunk, needed):
        near.append(chunk)
        left.append(out := clean(chunk, needed))
        talks.append(needed)
        return out
    a.echo.clean, a.echo._beside = clean_, beside_
    await a.start()
    await asyncio.sleep(3.0)
    a.speaker.say(his.tobytes(), OUT_RATE)
    await asyncio.sleep(len(his) / OUT_RATE + 1.5)
    n = min(map(len, (near, far, left, talks)))
    near, far, left = (np.frombuffer(b"".join(x[:n]), np.int16) for x in (near, far, left))
    np.savez(FILE, near=near, far=far, left=left, talks=np.array(talks[:n]), louder=a.louder,
             **{f"human{i}": h for i, h in enumerate(human)})
    print(f"recorded {n * A.CHUNK_S:.1f} s, he talked for {len(his) / OUT_RATE:.1f} s, made louder {a.louder:.2f} times", flush=True)
    a.rec.kill()
    os._exit(0)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64))) + 1e-9))


def profile(x, quiet):
    half = A.MIC_RATE // 2
    return " ".join(f"{20 * np.log10(rms(x[i:i + half]) / quiet):.0f}" for i in range(0, len(x) - half, half))


async def hears(x, name):
    """The second pair of ears, as in the service, on x in real time."""
    a, words, t0 = A.Audio(), [], time.monotonic()
    done = asyncio.Event()

    def note(text):
        words.append((round(time.monotonic() - t0, 1), text))
    ears = asyncio.create_task(read_along(a, note, lambda: not done.is_set()))
    await asyncio.sleep(1.2)
    t0 = time.monotonic()
    for i in range(0, len(x) - C, C):
        for f in a.open_listeners:
            f(x[i:i + C].tobytes())
        await asyncio.sleep(max(0, t0 + (i + C) / A.MIC_RATE - time.monotonic()))
    await asyncio.sleep(1.0)
    done.set()
    await asyncio.wait([ears], timeout=3)
    ears.cancel()
    short = [w for i, w in enumerate(words) if w[1] and (i == 0 or words[i - 1][1] != w[1])]
    print(f"{name}: " + " | ".join(f"{t} {w!r}" for t, w in short), flush=True)


async def measure():
    d = np.load(FILE)
    near, far, left, talks, louder = d["near"], d["far"], d["left"], d["talks"], float(d["louder"])
    first = int(np.argmax(np.abs(far) > 300)) // 3
    quiet = rms(near[A.MIC_RATE:first])
    loud = near[first + 3200:first + 7 * A.MIC_RATE]
    print(f"microphone: quiet {quiet:.0f}; while he talks {rms(loud):.0f}, peak {np.abs(loud).max()}, "
          f"clipped {100 * np.mean(np.abs(loud) >= 32767):.2f} %")
    print("every 0.5 s, dB above quiet:", profile(near, quiet))
    print("what is left (live):        ", profile(left, quiet))
    env_far = np.array([rms(far[i:i + 48]) for i in range(0, len(far) - 48, 48)])
    env_near = np.array([rms(near[i:i + 16]) for i in range(0, len(near) - 16, 16)])
    n = min(len(env_far), len(env_near))
    lag = [np.corrcoef(env_far[:n - k], env_near[k:n])[0, 1] for k in range(0, 400)]
    print(f"echo is {int(np.argmax(lag))} ms after its piece (correlation {max(lag):.2f})")

    def again(mic):
        given = collections.deque()
        e, out = A.Echo(given), []
        t0 = time.monotonic()
        e._beside = lambda: given.popleft()
        for k in range(len(mic) // C):
            given.append(far[k * 3 * C:(k + 1) * 3 * C].tobytes())
            out.append(np.frombuffer(A.louder(e.clean(mic[k * C:(k + 1) * C].tobytes(), bool(talks[k])), louder), np.int16))
        return np.concatenate(out), 1000 * (time.monotonic() - t0) / (len(mic) // C)
    x, ms = again(near)
    print(f"cleaned again: {ms:.2f} ms a piece;", profile(x, quiet * louder))
    await hears(x, "himself, taken out")
    jobs = []
    for i, text in enumerate(HUMAN):
        h = d[f"human{i}"].astype(np.float64)
        h = h[np.argmax(np.abs(h) > 300):]
        level = rms(h[np.abs(h) > 0.05 * np.abs(h).max()])
        for db in (15, 20, 25, 30):
            mic = near.astype(np.float64).copy()
            at = first + int(2.0 * A.MIC_RATE)
            part = h[:len(mic) - at] * quiet * 10 ** (db / 20) / level
            mic[at:at + len(part)] += part
            x, _ = again(mic.clip(-32768, 32767).astype(np.int16))
            jobs.append((x, f"{text!r} {db} dB, said from {at / A.MIC_RATE:.1f} to {(at + len(part)) / A.MIC_RATE:.1f} s"))
    for k in range(0, len(jobs), 4):
        await asyncio.gather(*(hears(*j) for j in jobs[k:k + 4]))


if __name__ == "__main__":
    asyncio.run(record() if sys.argv[1] == "record" else measure())
