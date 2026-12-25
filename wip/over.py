"""Somebody talks while he does, again and again: how much of it reaches his voice, and how soon? The voice service as on
the robot, the real voice at ElevenLabs, the computed room of rehearsal.py. Nothing is heard and nothing moves.

    uv run python wip/over.py FILE [now,breath,back,clean]       FILE: a signed address (wss://...), good for 15 minutes

Two ways to hear, four voices of the Mac and eight sentences each, all at once (3 minutes). What each process logs goes
to over-*.log beside FILE.

On the robot the second pair of ears hears all the time what is left without his own voice; here a second conversation does
that, which only listens (its words come when the sentence is over). So "his voice" is what the sound that was let in tells
the conversation, and "his ears" what it would be told if the words were passed on instead."""
import asyncio
import base64
import json
import logging
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

# as it is | the soft noise of the room instead of nothing at all where only he himself is to be heard | back to where the
# sound began | (clean) without his own voice in the microphone: the best there can be
WAYS = tuple(sys.argv[2].split(",")) if len(sys.argv) == 3 else ("now", "breath", "back")
MANY = ("Samantha", "Daniel", "Karen", "Moira", "Rishi", "Tessa", "Fred", "Kathy")
LEVELS = (600, 1200, 2000)  # of the person: 29, 35 and 40 dB over the quiet
LINES = ["Stop.", "And then bow.", "Stop, what time is it?", "Wait, I have a question.", "Teddy, what time is it?",
         "Never mind, stop dancing.", "No, the other one.", "What did I say about my car?"]
SOON = (0.7, 3.5)  # so long after he began to talk
STORIES = ("a bear who lost his hat", "a ship in a storm", "two old friends", "a clock that ran backwards", "a very small king",
           "the last train home", "a garden in winter", "a letter that came too late")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


async def ears(url: str, listeners: list, heard: list) -> None:
    """The second pair of ears, as far as an agent can be one."""
    from websockets.asyncio.client import connect

    mic: asyncio.Queue[bytes] = asyncio.Queue()
    async with connect(url, max_size=None, compression=None) as ws:
        await ws.send(json.dumps({"type": "conversation_initiation_client_data", "conversation_config_override": {"agent": {
            "prompt": {"prompt": "You only listen. Whatever you hear, your whole answer is one full stop: \".\" Never use a tool."}}}}))
        listeners.append(mic.put_nowait)

        async def listen() -> None:
            while True:
                pcm = b"".join([await mic.get() for _ in range(3)])
                await ws.send(json.dumps({"user_audio_chunk": base64.b64encode(pcm).decode()}))
        listening = asyncio.create_task(listen())
        try:
            async for raw in ws:
                m = json.loads(raw)
                if m.get("type") == "ping":
                    await ws.send(json.dumps({"type": "pong", "event_id": m["ping_event"]["event_id"]}))
                elif m.get("type") == "user_transcript":
                    heard.append((time.monotonic(), m["user_transcription_event"]["user_transcript"]))
        finally:
            listening.cancel()


async def evening(r, way: str, voice: str, n: int) -> list[dict]:
    hub, rows, all_steps = r.service.Hub(), [], []
    url, by_ear = r.file.read_text().split()[0], []
    hub.live._account = r.Address(url)
    tasks = [asyncio.create_task(hub.main()), asyncio.create_task(ears(url, hub.audio.open_listeners, by_ear))]
    await asyncio.sleep(3)
    sounds = {line: r.recorded(line, voice) for line in LINES}
    await hub.wake("a test", hold=False)
    speaker, gate, lets, let_in = hub.audio.speaker, [], [], hub.audio.let_in
    hub.audio.open_listeners.append(lambda chunk: gate.append("#" if r.audio.rms(chunk) > 150 else "."))
    hub.audio.let_in = lambda seconds, speed=1.5: (lets.append((round(time.monotonic() - t0, 2), round(seconds, 2))), let_in(seconds, speed))
    for i in range(len(LINES)):
        line, level = LINES[(i + 3 * n) % len(LINES)], LEVELS[(i + n) % len(LEVELS)]
        if not (hub.live.talk and hub.live.voice_on):
            await hub.wake("a test", hold=False)
        t0 = time.monotonic()
        await hub.live.talk.tell(f"Tell me a long story about {STORIES[i]}, at least ten sentences. Do not ask me anything.")
        while speaker.until < t0 and time.monotonic() < t0 + 8:
            await asyncio.sleep(0.02)
        await asyncio.sleep((soon := SOON[(i + n) % 2]) + 0.13 * i)
        talks = hub.audio.talking
        r.events.clear()
        x = sounds[line].astype(float)
        r.room.words = x * level / (x ** 2).mean() ** 0.5
        took, t0, ws = len(x) / r.MIC_RATE, time.monotonic(), line.split()
        r.spoken.extend((t0 + took * (k + 1) / len(ws) + 0.35, " ".join(ws[:k + 1])) for k in range(len(ws)))
        cuts, quiet_t = speaker.cuts, None
        gate.clear(), lets.clear(), by_ear.clear()
        while time.monotonic() < t0 + took + 7:
            await asyncio.sleep(0.02)
            if speaker.cuts > cuts and quiet_t is None:
                quiet_t = time.monotonic() - t0
            if any(k == "heard" for _, k, _ in r.events) and not hub.audio.talking and not hub.live.talk.calls and \
                    time.monotonic() > max(speaker.until, t0 + took) + 2.2:
                break
        end = t0 + took
        heard = [(round(t - end, 2), v) for t, k, v in r.events if k == "heard"]
        rows.append({"way": way, "voice": voice, "level": level, "line": line, "talked": talks, "soon": soon,
                     "ears": [(round(t - end, 2), v) for t, v in by_ear],
                     "stopped": quiet_t and round(quiet_t, 2), "took": round(took, 2), "heard": heard,
                     "let_in": lets[:3], "ear": "".join(gate[:70:2]),
                     "skipped": round(hub.audio.replay["skipped"] * 0.02, 2), "held": round(hub.audio.replay["held"] * 0.02, 2),
                     "steps": sum(k in ("out of step", "forgets") for _, k, _ in r.events),
                     "says": [(round(t - end, 2), k, v) for t, k, v in r.events if k in ("speaks", "will say", "calls")]})
        all_steps += [f"line {i}: {k} {v}" for _, k, v in r.events if k in ("out of step", "forgets")]
        await asyncio.sleep(0.5)
    print(f"{way} {voice}: microphone at .. steps", *all_steps, sep="\n    ")
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    if hub.live.talk:
        await hub.live.talk.close()
    f = getattr(hub.audio.echo, "filter", None)
    print(f"{way} {voice}: microphone at {hub.audio.mic_db} dB, {f and f.lessons} lessons", flush=True)
    return rows


def child(way: str, voice: str, n: int) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    import rehearsal as r

    logging.basicConfig(level=logging.INFO, filename=r.file.with_name(f"over-{way}-{voice}.log"), filemode="w",
                        format="%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    r.patch()
    A = r.audio
    if way == "clean":
        r.room.loud = 0.0
        A.Echo.clean = lambda self, chunk, needed: (self._beside(), chunk)[1]
    if way == "back":
        let_in = A.Audio.let_in

        def further(self, seconds, speed=1.5):
            ring, n = list(self.open_ring), round(seconds / 0.02)
            while n < len(ring) and any(map(any, ring[-n - 12:-n])):
                n += 1
            let_in(self, (n + 3) * 0.02, speed)
        A.Audio.let_in = further
    if way == "breath":
        clean, rng = A.Echo.clean, r.np.random.default_rng(1)

        def breathes(self, chunk, needed):
            out = clean(self, chunk, needed)
            if any(out):
                return out
            room = 10 ** (self.gate.room_db / 20) / (640 * 0.46 / 2) ** 0.5 / 320 ** 0.5
            return rng.normal(0, max(1.0, min(30.0, room)), 320).astype(r.np.int16).tobytes()
        A.Echo.clean = breathes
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
    if sys.platform != "darwin":
        return list(MANY[:12 // len(WAYS)])
    have = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    return [v for v in MANY if re.search(rf"^{v}\s", have, re.M)][:12 // len(WAYS)]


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
        x["share"] = sum(w in b for w in a) / len(a)
        x["begins"] = a[0] in b
        x["first"] = x["heard"][0][0] if x["heard"] else None
        x["more"] = sum(w not in a for w in b)
        c = words(" ".join(v for _, v in x["ears"]))
        x["ears_share"], x["ears_more"] = sum(w in c for w in a) / len(a), sum(w not in a for w in c)
    print(f"{'':<8}{'words that arrived':>20}{'whole sentences':>18}{'heard after':>14}{'he is quiet after':>20}{'other words':>13}  (medians)")
    for way in WAYS:
        r = [x for x in rows if x["way"] == way and x["talked"]]
        if r:
            print(f"{way:<8}{statistics.mean(x['share'] for x in r):>19.0%} {sum(x['share'] > 0.99 for x in r):>12} of {len(r):<3}"
                  f"(first words: {sum(x['begins'] for x in r)}) "
                  f"{statistics.median(x['first'] if x['first'] is not None else 9 for x in r):>12.2f} s"
                  f"{statistics.median(x['stopped'] or 9 for x in r):>18.2f} s{sum(x['more'] for x in r):>13}")
    print(f"\n{'words that arrived (other words)':<36}{'his voice':>16}{'his ears':>16}")
    for what, keep in [*((f"{s} s after he began to talk", lambda x, s=s: x["soon"] == s) for s in SOON),
                       *((f"at {v}", lambda x, v=v: x["level"] == v) for v in LEVELS), *((ln, lambda x, ln=ln: x["line"] == ln) for ln in LINES)]:
        r = [x for x in rows if keep(x)]
        if r:
            print(f"{what:<36}" + "".join(f"{statistics.mean(x[f'{k}share'] for x in r):>10.0%} ({sum(x[f'{k}more'] for x in r):>2})"
                                          for k in ("", "ears_")) + f"   of {len(r)}")
    print()
    for way in WAYS:
        for level in LEVELS:
            r = [x["share"] for x in rows if x["way"] == way and x["level"] == level]
            print(f"  {way} at {level}: {statistics.mean(r):.0%} of {len(r)}" if r else f"  {way} at {level}: none")
    for x in sorted(rows, key=lambda x: (x["line"], WAYS.index(x["way"]), x["voice"])):
        print(json.dumps(x, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) > 3:
        way, voice, n = sys.argv[2], sys.argv[3], int(sys.argv[4])
        child(way, voice, n)
    else:
        main()
