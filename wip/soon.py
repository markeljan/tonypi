"""On Tony he answered statements 1.5 s after the last word and questions after 0.8 s: ElevenLabs has the answer ready early and
waits whether somebody goes on. The second pair of ears knows after half a second that the sentence was whole. What if the agent
gets a second and a half of quiet at once then: how soon does he answer, and how often does he cut in when a second sentence
follows? Real conversations with a test copy of the agent; the words come from macOS' `say`. Nothing is heard and nothing moves.

Tried on 2026-12-24: no quicker (0.80 and 0.86 s for 0.84 s), and with 0.5 s he cut in more often.
With "room": is it the room, whose echo and noise are not in the lab's sound? The same lines as a microphone at 1 m hears them (an
echo of 0.4 s, 25 or 15 dB over the noise), and with nothing instead of the noise as soon as nobody talks.

With a FOLDER that turns.py has made: the same with voices that sound like people, and with pauses of up to 1.2 s.

    uv run python wip/soon.py FILE [room | FOLDER]       FILE: a signed address (wss://...), good for 15 minutes"""
import asyncio
import json
import statistics
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

sys.path[:0] = ["tools"]
import voice_check as vc  # noqa: E402

from tonypi.mind import models  # noqa: E402
from tonypi.voice.audio import MIC_RATE  # noqa: E402

SAYS = ["That looks much better now.", "I'm turning it around for you.", "It was a long day at work.", "My sister is coming over tomorrow.",
        "Well, that was not what I expected.", "I put the red box on the table.", "The kettle is boiling."]
ASKS = ["How about now?", "Can you see the window?", "What do you think of that?", "Wave at me, please.", "Tell me something nice."]
TWO = ["That looks good. @ Now turn around.", "I was at the lake today. @ It was very cold.", "You did that well. @ Can you do it again?",
       "I don't know. @ Maybe tomorrow.", "It is late. @ I should go to bed.", "All right. @ What time is it?",
       "I found your ball. @ It was under the sofa.", "That is my brother. @ He likes robots."]
VOICES = ("Samantha", "Daniel", "Karen")
WAYS = {"as now": None, "quiet after 0.5 s": 0.5, "quiet after 0.7 s": 0.7}
ROOM = {}  # way: how many dB the voice is over the noise, and whether he sends nothing instead of the noise
if sys.argv[2:] == ["room"]:
    ROOM = {"as now": (0, False), "a room, 25 dB": (25, False), "a room, 15 dB": (15, False), "a room, 15 dB, no noise sent": (15, True)}
    WAYS, VOICES = dict.fromkeys(ROOM), VOICES[:2]
SPOKEN = []  # recordings with their room: file, voice, kind, text, gap, end_s
if sys.argv[2:] and Path(sys.argv[2]).is_dir():
    SPOKEN = json.loads((Path(sys.argv[2]) / "lines.json").read_text())
    WAYS, VOICES = {"as now": None, "quiet after 0.7 s": 0.7, "quiet after 0.9 s": 0.9}, tuple(dict.fromkeys(r["voice"] for r in SPOKEN))
LOUD = 1900  # RMS of somebody a metre away, as Tony's microphone hears it
QUIET_S = 1.5
url = Path(sys.argv[1]).read_text().split()[0]
rows: list[dict] = []


def recorded(line: str, voice: str) -> np.ndarray:
    if sys.platform != "darwin":
        x = (np.sin(np.arange(32000) / 8) * 3000).astype(np.int16)
        if "[[" in line:
            x[12000:12000 + 16 * int(line.split("[[slnc ")[1].split("]]")[0])] = 0
        return x
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        subprocess.run(["say", "-v", voice, "-o", f.name, "--file-format=WAVE", f"--data-format=LEI16@{MIC_RATE}", line], check=True)
        raw = Path(f.name).read_bytes()
    x = np.frombuffer(raw[raw.index(b"data") + 8:][:len(raw) // 2 * 2], np.int16)
    loud = np.flatnonzero(np.abs(x) > 500)
    return x[max(0, loud[0] - MIC_RATE // 20):loud[-1]]


def noise(rng, n: int, snr: float) -> np.ndarray:
    """What is always there. Fans hum: more of it at the low end."""
    x = np.fft.rfft(rng.normal(0, 1, n))
    x *= 1 / (1 + np.linspace(0, 8, len(x)))
    x = np.fft.irfft(x, n)
    return x * LOUD / 10 ** (snr / 20) / x.std()


def in_a_room(x: np.ndarray, snr: float) -> np.ndarray:
    n = int(0.4 * MIC_RATE)
    h = np.random.default_rng(7).standard_normal(n) * 10 ** (-3 * np.arange(n) / n)
    h *= (0.4 / (h ** 2).sum()) ** 0.5  # what comes back is 4 dB less than what comes straight
    h[0] += 1
    m = len(x) + n
    y = np.fft.irfft(np.fft.rfft(x.astype(float), 2 * m) * np.fft.rfft(h, 2 * m))[:m]
    y *= LOUD / (x[np.abs(x) > 300].astype(float) ** 2).mean() ** 0.5
    return (y + noise(np.random.default_rng(1), m, snr)).clip(-32768, 32767)


async def microphone(audio, snr: float) -> None:
    """Like the lab's, with as much noise as that room has."""
    x, due, i = noise(np.random.default_rng(0), 10 * MIC_RATE, snr).astype(np.int16), time.monotonic(), 0
    while True:
        audio.on_chunk(x[i:i + vc.MIC_CHUNK].tobytes())
        i = (i + vc.MIC_CHUNK) % (len(x) - vc.MIC_CHUNK)
        due += vc.CHUNK_S
        await asyncio.sleep(max(0, due - time.monotonic()))


def gap(x: np.ndarray) -> tuple[float, float]:
    """The longest pause in it, and how long before the end the second sentence begins."""
    n = MIC_RATE // 50
    loud = [np.abs(x[i:i + n]).max() > 300 for i in range(0, len(x) - n, n)]
    best = at = run = 0
    for i, on in enumerate(loud):
        run = 0 if on else run + 1
        if run > best:
            best, at = run, i + 1
    return round(best * 0.02, 2), round((len(loud) - at) * 0.02, 2)


async def one(way: str, voice: str, sounds: dict) -> None:
    brain = vc.Brain()
    audio, speaker = brain.audio, brain.audio.speaker
    talk = vc.make(brain, next(r for r in models.routes("voice") if r.via == "eleven"), url, None)
    said: list = []
    brain.on_words = lambda text, final: said.append((time.monotonic(), "heard", text)) if final else None
    says = talk.says
    talk.says = lambda text: (said.append((time.monotonic(), "says", text)), says(text))
    send, spoke, quiet, whole = talk._send_audio, 0.0, 0.0, True
    snr, still = ROOM.get(way, (25 if SPOKEN else 0, False))
    floor, low = LOUD / 10 ** (snr / 20), 0.0

    async def sends(pcm: bytes) -> None:
        nonlocal spoke, quiet, low
        x = np.frombuffer(pcm, np.int16).astype(float)
        if still:
            low = low + len(x) / MIC_RATE if (x ** 2).mean() ** 0.5 < 1.6 * floor else 0.0
            pcm = bytes(len(pcm)) if low > 0.2 else pcm
        await send(pcm)
        s = len(x) / MIC_RATE
        if (x ** 2).mean() ** 0.5 > 300:
            spoke, quiet = spoke + s, 0.0
        elif spoke:
            quiet += s
            if WAYS[way] and quiet >= WAYS[way] and spoke > 0.3 and whole:  # nearly all of them are, before a pause
                spoke = 0.0
                for _ in range(int(QUIET_S * 10)):
                    await send(bytes(2 * MIC_RATE // 10))
    talk._send_audio = sends
    mic = asyncio.create_task(microphone(audio, snr) if snr else vc.microphone(audio))
    try:
        await talk.start()
        await asyncio.sleep(1)
        for line in LINES:
            said.clear()
            speaker.first = 0.0
            x, rec = sounds[voice, line], next((r for r in SPOKEN if (r["voice"], r["text"]) == (voice, line)), None)
            whole = not rec or rec["kind"] != "unfinished"
            audio.inject += (in_a_room(x, snr) if snr and not rec else x).astype(np.int16).tobytes()
            tail = int(0.4 * MIC_RATE) * 2 if snr else 0  # only the echo is left
            if rec:
                tail = len(x) * 2 - int(rec["end_s"] * MIC_RATE) * 2
            while len(audio.inject) > tail:
                await asyncio.sleep(0.005)
            end, firsts, whole = time.monotonic(), [], True
            while not talk.over.is_set() and time.monotonic() < end + 9:
                await asyncio.sleep(0.005)
                if speaker.first and speaker.first not in firsts:
                    firsts.append(speaker.first)
                    if speaker.first < end:
                        speaker.first = 0.0  # he has cut in: when does he answer the rest?
                if firsts and firsts[-1] > end and not talk.calls and time.monotonic() > speaker.until + 1.2:
                    break
            rows.append({"way": way, "voice": voice, "line": line, "kind": rec and rec["kind"], "gap":
                         (round(rec["gap"][1] - rec["gap"][0], 2), round(rec["end_s"] - rec["gap"][1], 2)) if rec and rec["gap"] else
                         gap(sounds[voice, line]) if "[[" in line else None,
                         "speaks": [round(t - end, 2) for t in firsts], "said": [(round(t - end, 2), what, text) for t, what, text in said]})
            if talk.over.is_set():
                break
            await asyncio.sleep(0.3)
    except Exception as e:
        print(f"{way}, {voice}: {type(e).__name__}: {str(e)[:200]}")
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


LINES = [x for i in range(max(map(len, (SAYS, ASKS, TWO)))) for some in (SAYS, TWO, ASKS) if i < len(some)
         for x in [some[i].replace("@", f"[[slnc {(150, 400, 650)[i % 3]}]]")]]


if SPOKEN:
    LINES = [r["text"] for r in SPOKEN if r["voice"] == VOICES[0]]
    LINES = [x for i in range(7) for x in LINES[i::7]]
    SAYS, ASKS = [r["text"] for r in SPOKEN if r["kind"] == "statement"], [r["text"] for r in SPOKEN if r["kind"] in ("request", "question")]


def with_its_room(r: dict) -> np.ndarray:
    with wave.open(str(Path(sys.argv[2]) / r["file"])) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


async def main() -> None:
    sounds = {(r["voice"], r["text"]): with_its_room(r) for r in SPOKEN} or {
        (voice, line): recorded(line, voice) for voice in VOICES for line in LINES}
    file = Path(sys.argv[1])
    await asyncio.gather(*(one(way, voice, sounds) for way in WAYS for voice in VOICES))
    file.with_name("soon.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    print("Seconds from the last word to his first sound:")
    for way in WAYS:
        mine = [r for r in rows if r["way"] == way]
        print(f"{way}:", "; ".join(f"{what} median {statistics.median(t):.2f}, from {min(t):.2f} to {max(t):.2f} (n={len(t)})" for what, some in (
            ("statements", SAYS), ("questions and requests", ASKS)) if (t := [r["speaks"][0] for r in mine if r["line"] in some and r["speaks"]])))
        for kind in ("statement", "request", "question"):
            if t := [r["speaks"][0] for r in mine if r["kind"] == kind and r["speaks"]]:
                print(f"   {kind}: {sorted(t)}")
        two = [r for r in mine if r["gap"]]
        for kind in ("two", "unfinished"):
            if some := [r for r in mine if r["kind"] == kind]:
                print(f"   {kind}: " + "; ".join(f"{r['gap'][0]}{' CUT' if r['speaks'] and r['speaks'][0] < -r['gap'][1] + 0.3 else ''}" for r in some))
        cut = [r for r in two if r["speaks"] and r["speaks"][0] < -r["gap"][1] + 0.3]
        late = [r["speaks"][-1] for r in two if r not in cut and r["speaks"]]
        print(f"   two sentences: he begins before the second one {len(cut)} of {len(two)} times, pauses then "
              f"{sorted(r['gap'][0] for r in cut)}, otherwise {sorted(r['gap'][0] for r in two if r not in cut)}; answers after "
              f"{statistics.median(late or [0]):.2f}")
    print("\n## all")
    for r in sorted(rows, key=lambda r: (LINES.index(r["line"]), list(WAYS).index(r["way"]), r["voice"])):
        print(f"{r['line'][:60]} | {r['way']}, {r['voice']}{', pause %.2f, second one %.2f' % tuple(r['gap']) if r['gap'] else ''}: "
              f"{r['speaks']}  " + "  ".join(f"{t} {what} {text!r}" for t, what, text in r["said"]))


asyncio.run(main())
