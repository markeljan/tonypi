"""When does the second pair of ears know that somebody has finished, and not only that they pause? ElevenLabs' live transcription
can tell now (commit_strategy=turn_prediction). "make" has two of ElevenLabs' own voices say made-up lines, one file for each, as a
microphone at 1 m hears them: single sentences, two with a pause between them, and one with a pause in the middle. Then they are
played to the transcription at the pace they were spoken, with several settings at once. Prints how long after the last word it says
what. It needs ELEVENLABS_API_KEY, so it runs on Tony, beside everything else that he does: no sound, no motion, no conversation, and
his microphone is not used.

    .venv/bin/python turns.py FOLDER make
    .venv/bin/python turns.py FOLDER

Without a key: "cut Roger=FILE Jessica=FILE" makes the same recordings from one sound file for each voice, in which all the lines
are said one after the other with long pauses between them (and where the @ is)."""
import asyncio
import base64
import json
import os
import statistics
import sys
import time
import wave
from pathlib import Path
from urllib.parse import urlencode

import httpx2
import numpy as np
from websockets.asyncio.client import connect

RATE, STEP_S, REST_S, LOUD = 16000, 0.06, 2.6, 1900
VOICES = {"Roger": "CwhRBWXzGAHq8TQ4Fs17", "Jessica": "cgSgspJ2msm6clMCkdW9"}
LINES = {
    "statement": ["Um, I'm just making some tea.", "That sounds about right.", "I think the battery is full now.",
                  "Well, that was not what I expected.", "I put the red box on the table.", "It was a long day at work.",
                  "My sister is coming over tomorrow.", "You look a bit tired today."],
    "request": ["Wave at me, please.", "Tell me something nice.", "Look to your left.", "Okay, now sit down.",
                "Turn around and show me your back.", "Do a little dance for us."],
    "question": ["What do you see over there?", "Can you hear me from here?", "How was your day?", "Do you know what time it is?"],
    "two": ["That looks good. @ Now turn around.", "I was at the lake today. @ It was very cold.",
            "You did that well. @ Can you do it again?", "I don't know. @ Maybe tomorrow.", "It is late. @ I should go to bed.",
            "I found your ball. @ It was under the sofa."],
    "unfinished": ["I think we should... @ go to the kitchen.", "Can you... @ look at the door?",
                   "Tomorrow I want to... @ paint the kitchen wall.", "So the thing is, um... @ I lost my keys."],
}
GAPS = (0.6, 0.9, 1.2)
TURN = {"commit_strategy": "turn_prediction", "end_of_turn_threshold": 0.7}
WAYS = {
    "now": {"commit_strategy": "vad", "vad_silence_threshold_secs": 0.3},
    "turns, 0.3 s": TURN | {"vad_silence_threshold_secs": 0.3, "eager_end_of_turn_threshold": 0.4},
    "turns, 1.5 s": TURN | {"vad_silence_threshold_secs": 1.5, "eager_end_of_turn_threshold": 0.4},
    "turns, 1.5 s, sure": TURN | {"vad_silence_threshold_secs": 1.5, "eager_end_of_turn_threshold": 0.6, "end_of_turn_silence_ms": 300},
}


def spoken(x: np.ndarray) -> tuple[int, int]:
    """Where the speech begins and ends in it."""
    n = RATE // 50
    level = np.sqrt((x[:len(x) // n * n].astype(float).reshape(-1, n) ** 2).mean(1))
    loud = np.flatnonzero(level > 0.06 * level.max())
    return int(loud[0]) * n, int(loud[-1] + 1) * n


def noise(rng, n: int, snr: float = 25) -> np.ndarray:
    x = np.fft.rfft(rng.normal(0, 1, n))
    x *= 1 / (1 + np.linspace(0, 8, len(x)))
    x = np.fft.irfft(x, n)
    return x * LOUD / 10 ** (snr / 20) / x.std()


def in_a_room(x: np.ndarray, rest_s: float) -> np.ndarray:
    n = int(0.4 * RATE)
    h = np.random.default_rng(7).standard_normal(n) * 10 ** (-3 * np.arange(n) / n)
    h *= (0.4 / (h ** 2).sum()) ** 0.5
    h[0] += 1
    m = len(x) + int(rest_s * RATE)
    y = np.fft.irfft(np.fft.rfft(x.astype(float), 2 * m) * np.fft.rfft(h, 2 * m))[:m]
    y *= LOUD / (x[np.abs(x) > 300].astype(float) ** 2).mean() ** 0.5
    return (y + noise(np.random.default_rng(1), m)).clip(-32768, 32767).astype(np.int16)


def kept(folder: Path, rows: list, voice: str, kind: str, text: str, parts: list[np.ndarray], k: int) -> None:
    parts, gap = [x[slice(*spoken(x))] for x in parts], None
    if len(parts) > 1:
        quiet = np.zeros(int(GAPS[k % 3] * RATE), np.int16)
        gap = [round(len(parts[0]) / RATE, 2), round((len(parts[0]) + len(quiet)) / RATE, 2)]
        parts.insert(1, quiet)
    x, name = np.concatenate(parts), f"{voice}-{sum(r['voice'] == voice for r in rows):02}.wav"
    with wave.open(str(folder / name), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes(in_a_room(x, REST_S).tobytes())
    rows.append({"file": name, "voice": voice, "kind": kind, "text": text, "gap": gap, "end_s": round(len(x) / RATE, 2)})


def cut(folder: Path, files: dict[str, str]) -> None:
    """The longest silences are those between the lines."""
    import av
    folder.mkdir(parents=True, exist_ok=True)
    rows: list = []
    for voice, file in files.items():
        with av.open(file) as f:
            to = av.AudioResampler("s16", "mono", RATE)
            x = np.concatenate([part.to_ndarray()[0] for frame in [*f.decode(audio=0), None] for part in to.resample(frame)])
        n = RATE // 50
        level = np.sqrt((x[:len(x) // n * n].astype(float).reshape(-1, n) ** 2).mean(1))
        loud = np.flatnonzero(level > 0.04 * level.max())
        many = sum(1 + ("@" in line) for lines in LINES.values() for line in lines)
        gaps = sorted(((b - a) * 0.02, a, b) for a, b in zip(loud, loud[1:]))[::-1]
        ends = sorted((a, b) for _, a, b in gaps[:many - 1])
        print(f"{voice}: {len(x) / RATE:.0f} s; pauses between the lines from {gaps[many - 2][0]:.2f} s, the longest within one "
              f"{gaps[many - 1][0]:.2f} s")
        at = [loud[0], *(b for _, b in ends)]
        to_ = [*(a + 1 for a, _ in ends), loud[-1] + 1]
        some = iter(x[a * n:b * n] for a, b in zip(at, to_))
        for kind, lines in LINES.items():
            for k, line in enumerate(lines):
                kept(folder, rows, voice, kind, line.replace("@ ", ""), [next(some) for _ in line.split("@")], k)
    (folder / "lines.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"  {r['file']} {r['kind']}: {r['end_s']} s, {r['text']}")


async def make(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    async with httpx2.AsyncClient(base_url="https://api.elevenlabs.io", headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"]},
                                  timeout=30) as http:
        async def says(voice: str, text: str) -> tuple[np.ndarray, dict]:
            r = await http.post(f"/v1/text-to-speech/{VOICES[voice]}/with-timestamps", params={"output_format": f"pcm_{RATE}"},
                                json={"text": text, "model_id": "eleven_v4_turbo", "voice_settings": {"stability": 0.35}})
            if r.is_error:
                raise RuntimeError(f"{r.status_code} {r.text[:300]}")
            got = r.json()
            return np.frombuffer(base64.b64decode(got["audio_base64"]), np.int16), got["alignment"]
        rows: list = []
        for voice in VOICES:
            for kind, lines in LINES.items():
                for k, line in enumerate(lines):
                    first, _, second = (part.strip() for part in line.partition("@"))
                    if kind == "unfinished":
                        whole, at = await says(voice, f"{first} {second}")
                        here = int(at["character_start_times_seconds"][len(first) + 1] * RATE)
                        parts = [whole[:here], whole[here:]]
                    else:
                        parts = [(await says(voice, part))[0] for part in (first, second) if part]
                    kept(folder, rows, voice, kind, f"{first} {second}".strip(), parts, k)
        (folder / "lines.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} recordings, {sum(r['end_s'] for r in rows):.0f} s of speech, {sum(len(r['text']) for r in rows)} letters")


async def hears(way: str, pcm: bytes) -> list[tuple[float, dict]]:
    how = urlencode({"model_id": "scribe_v3_live", "audio_format": f"pcm_{RATE}", "language_code": "en"} | WAYS[way])
    got: list[tuple[float, dict]] = []
    async with connect(f"wss://api.elevenlabs.io/v1/speech-to-text/realtime?{how}", open_timeout=10, close_timeout=1, compression=None,
                       additional_headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"]}) as ws:
        t0 = time.monotonic()

        async def listen() -> None:
            async for raw in ws:
                got.append((time.monotonic() - t0, json.loads(raw)))
        listening = asyncio.create_task(listen())
        n = int(STEP_S * RATE) * 2
        for i in range(0, len(pcm), n):
            await asyncio.sleep(max(0, t0 + (i + n) / 2 / RATE - time.monotonic()))  # nobody hears it before it has been said
            await ws.send(json.dumps({"message_type": "input_audio_chunk", "commit": False, "sample_rate": RATE,
                                      "audio_base_64": base64.b64encode(pcm[i:i + n]).decode()}))
        listening.cancel()
        await asyncio.gather(listening, return_exceptions=True)
    return got


def told(got: list, since: float, until: float) -> list[tuple[float, str, str]]:
    """What it said between those two moments, and how long after the first of them. Of what it makes out only the last change."""
    out: list[tuple[float, str, str]] = []
    before = ""
    for t, m in got:
        kind, text = str(m.get("message_type")).replace("_transcript", ""), str(m.get("text") or "").strip()
        if kind.startswith("partial"):
            if text == before:
                continue
            before = text
        if since - 0.05 < t < until:
            if kind.startswith("partial") and out and out[-1][1] == kind:
                out.pop()
            out.append((round(t - since, 2), kind, text))
    return out


async def main() -> None:
    folder = Path(sys.argv[1])
    if sys.argv[2:] == ["make"]:
        return await make(folder)
    if sys.argv[2:3] == ["cut"]:
        return cut(folder, dict(a.split("=", 1) for a in sys.argv[3:]))
    rows, ends = json.loads((folder / "lines.json").read_text()), {way: {} for way in WAYS}
    for voice in dict.fromkeys(r["voice"] for r in rows):
        mine, pcm = [r for r in rows if r["voice"] == voice], noise(np.random.default_rng(2), RATE).astype(np.int16).tobytes()
        for r in mine:
            with wave.open(str(folder / r["file"])) as w:
                r["at"] = len(pcm) / 2 / RATE
                pcm += w.readframes(w.getnframes())
        heard = dict(zip(WAYS, await asyncio.gather(*(hears(way, pcm) for way in WAYS), return_exceptions=True)))
        for way, got in heard.items():
            if isinstance(got, BaseException):
                print(f"{voice}, {way}: {type(got).__name__}: {str(got)[:400]}")
                heard[way] = []
            elif strange := [m for _, m in got if m.get("error") or m.get("message_type") == "session_started"]:
                print(f"{voice}, {way}: {json.dumps(strange)[:700]}")
        for r in mine:
            print(f"\n{r['kind']}, {voice}: {r['text']!r}" + (f", a pause of {r['gap'][1] - r['gap'][0]:.1f} s" if r["gap"] else ""))
            for way, got in heard.items():
                for what, since, until in ([("in the pause", r["gap"][0], r["gap"][1] + 0.3)] if r["gap"] else []) + [
                        ("at the end", r["end_s"], r["end_s"] + REST_S)]:
                    said = told(got, r["at"] + since, r["at"] + until)
                    ends[way].setdefault((r["kind"], what), []).append(
                        {kind: t for t, kind, _ in reversed(said) if not kind.startswith("partial")})
                    print(f"  {way}, {what}: " + "; ".join(f"{t} {kind} {text[-60:]!r}" for t, kind, text in said))
    print("\n## when it is over: how often, median and range of the seconds after the last word")
    for way, some in ends.items():
        for (kind, what), each in some.items():
            names = dict.fromkeys(k for e in each for k in e)
            print(f"{way} | {kind}, {what} (n={len(each)}): " + "; ".join(
                f"{k} {len(t)}, {statistics.median(t):.2f} ({min(t):.2f} to {max(t):.2f})" for k in names if (t := [e[k] for e in each if k in e])))


asyncio.run(main())
