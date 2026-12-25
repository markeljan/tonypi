"""Real conversations with a test copy of his ElevenLabs agent, from any computer and without a key: single words in five
ways, and the gestures he chooses himself. No microphone, no loudspeaker, no body: the lines come from macOS' `say`.

    uv run python wip/live.py FILE        FILE: signed addresses (wss://...), one a line, good for 15 minutes
    uv run python wip/live.py FILE words  only single words, in three voices of the Mac, to each address in FILE

Everything ElevenLabs sends, sound left out, goes to live.jsonl beside FILE."""
import asyncio
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ["tools"]
import voice_check as vc  # noqa: E402

from tonypi.mind import models  # noqa: E402
from tonypi.mind.memory import memory  # noqa: E402
from tonypi.voice.audio import MIC_RATE  # noqa: E402

SHORT = [("Ask me in one short sentence whether you should bow for me.", "Yes."),
         ("Ask me in one short sentence whether you should wave at me.", "No."),
         ("Ask me in one short sentence whether I am tired.", "Yes, very."),
         (None, "Why?"), (None, "What?"), (None, "Okay."), (None, "Thanks."), (None, "Stop."), (None, "Wave."),
         (None, "Come here."), (None, "Do you like music?"), (None, "The left one, not the right one.")]
TALK = [(None, line) for line in (
    "Hello Teddy.", "I had a really bad day.", "Will I ever be rich?", "Do you think I should text my ex tonight?",
    "Thank you, Teddy.", "What is the capital of Peru?", "Wave at me.", "I think I will skip dinner and work until four.",
    "Do you like me?", "Which way is the kitchen?", "Goodnight, Teddy.")]
WAYS = {"as it is": {}, "quiet for 1.5 s at once": {"rush": 1.5}, "quiet for 3 s at once": {"rush": 3.0},
        "the words as text after 0.8 s": {"text": 0.8}, "gestures": {"lines": TALK}}
WORDS = [(None, w) for w in ("Hello.", "Wait.", "Wave.", "Stop.", "Bow.", "Hold on.", "Jump.", "Dance.", "Whoa.", "Clap.",
                             "Squat.", "Turn around.", "Weight.", "Walk.", "John.", "Wave at me.")]
VOICES = ("Samantha", "Daniel", "Karen")
file = Path(sys.argv[1])
addresses = file.read_text().split()
TABLE = {}
if sys.argv[2:] == ["words"]:
    WAYS = {f"{a} {voice}": {"lines": WORDS[5 * n:] + WORDS[:5 * n], "push": 1.05, "address": a, "voice": voice}
            for n, voice in enumerate(VOICES) for a in range(len(addresses))}
log = open(file.with_name("live.jsonl"), "w")


async def one(n, name, how, sounds, out):
    brain = vc.Brain()
    audio, speaker = brain.audio, brain.audio.speaker
    talk = vc.make(brain, next(r for r in models.routes("voice") if r.via == "eleven"),
                   addresses[how.get("address", n % len(addresses))], None)
    events, on, call, say = [], talk._on, talk.call, speaker.say

    async def noted_on(m):
        ev = {**m}
        if m.get("type") == "audio":
            ev = {"type": "audio", "event_id": m["audio_event"]["event_id"], "bytes": len(m["audio_event"]["audio_base_64"]) * 3 // 4}
        if m.get("type") != "ping":
            print(json.dumps({"way": name, "t": round(time.monotonic(), 3), **ev}), file=log, flush=True)
        if m.get("type") in ("interruption", "agent_response_correction"):
            events.append((time.monotonic(), m["type"], ""))
        await on(m)

    async def noted_call(call_id, tool, args):
        events.append((time.monotonic(), "acts", f"{tool}({', '.join(str(v) for v in (args or {}).values())})"))
        await call(call_id, tool, args)

    def saying(pcm, rate):
        if time.monotonic() > speaker.until + 0.3:
            events.append((time.monotonic(), "speaks", ""))
        say(pcm, rate)
    talk._on, talk.call, speaker.say = noted_on, noted_call, saying
    brain.on_words = lambda text, final: events.append((time.monotonic(), "heard", text)) if final else None
    brain.on_said = lambda text: events.append((time.monotonic(), "said", text))
    says = talk.says

    def noted_says(text):
        events.append((time.monotonic(), "will say", text))
        says(text)
    talk.says = noted_says
    mic = asyncio.create_task(vc.microphone(audio))
    t0 = time.monotonic()
    await talk.start()
    out.append(f"\n{name} (listening after {time.monotonic() - t0:.2f} s)")
    await asyncio.sleep(1.0)
    late, words, twice, rng = [], [], 0, np.random.default_rng(1)

    async def quiet_for(end, patience):
        while not talk.over.is_set():
            await asyncio.sleep(0.01)
            if not talk.calls and time.monotonic() > (speaker.until + 1.5 if speaker.until > end else end + patience):
                return
    for first, line in how.get("lines", SHORT):
        if first:
            await talk.tell(first)
            await quiet_for(time.monotonic(), 6)
        events.clear()
        audio.inject += sounds[how.get("voice"), line].tobytes()
        while audio.inject:
            await asyncio.sleep(0.005)
        end = time.monotonic()
        print(json.dumps({"way": name, "t": round(end, 3), "type": "END OF", "line": line}), file=log, flush=True)
        if how.get("rush"):
            await asyncio.sleep(0.35)
            await talk._send_audio(rng.normal(0, 60, int(how["rush"] * MIC_RATE)).astype(np.int16).tobytes())
        if how.get("push"):  # as Hub._no_more does it: 0.6 s after the second pair of ears has the word
            await asyncio.sleep(how["push"])
            before = talk._tasks.copy()
            talk.no_more(time.monotonic() - 0.6)
            if talk._tasks - before:
                events.append((time.monotonic(), "pushed", ""))
        if how.get("text"):
            await asyncio.sleep(how["text"])
            if not any(k == "heard" for _, k, _ in events):
                events.append((time.monotonic(), "told", line))
                await talk.tell(line)
        await quiet_for(end, 9)
        await asyncio.sleep(1.0 if how.get("text") else 0)
        heard = [t - end for t, k, _ in events if k == "heard"]
        sign = next((t - end for t, k, _ in events if k in ("acts", "speaks")), None)
        words.append(heard[0] if heard else 9.0)
        TABLE[how.get("address"), how.get("voice"), line] = next(
            (f"{v} {t - end:.1f} s" for t, k, v in events if k == "heard"), "nothing")
        if sign is not None:
            late.append(sign)
        twice += sum(k == "speaks" for _, k, _ in events) > 1
        out.append(f"  {line}\n      " + "  ".join(f"{t - end:+.2f} {k} {v!r}" if v else f"{t - end:+.2f} {k}" for t, k, v in events))
        if talk.over.is_set():
            out.append("  the conversation ended")
            break
    out.append(f"  heard after: median {statistics.median(words):.2f} s, worst {max(words):.2f}; first sign: median "
               f"{statistics.median(late or [9]):.2f}, worst {max(late or [9]):.2f}, {len(late)} times; spoke twice: {twice}")
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


def recorded(line, voice):
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        subprocess.run(["say", "-v", voice, "-o", f.name, "--file-format=WAVE", f"--data-format=LEI16@{MIC_RATE}", line], check=True)
        raw = Path(f.name).read_bytes()
    x = np.frombuffer(raw[raw.index(b"data") + 8:][:len(raw) // 2 * 2], np.int16)
    loud = np.flatnonzero(np.abs(x) > 500)
    return x[max(0, loud[0] - MIC_RATE // 20):loud[-1]]


def order():
    """In which order things really come: per line of the gestures' conversation, with the number of the event."""
    rows, ahead = [json.loads(line) for line in open(log.name)], []
    for way in WAYS:
        first = {}
        for r in (r for r in rows if r["way"] == way):
            if r["type"] in ("audio", "agent_response"):
                ev = r.get("event_id") or r["agent_response_event"].get("event_id")
                first.setdefault((r["type"], ev), r["t"])
        ahead += [first["audio", ev] - t for (kind, ev), t in first.items() if kind == "agent_response" and ("audio", ev) in first]
    if ahead:
        print(f"\nfirst sound after the words of the same event: median {statistics.median(ahead):+.2f} s, from {min(ahead):+.2f} to {max(ahead):+.2f}, {len(ahead)} times")
    t0, seen = None, {}
    for r in (r for r in rows if r["way"] == "gestures"):
        if r["type"] == "END OF":
            t0, seen = r["t"], {}
            print(f"  {r['line']}")
        elif t0 is not None:
            ev = next((v for k, v in r.items() if isinstance(v, dict)), {})
            what = f"{r['type']}#{r.get('event_id') or ev.get('event_id')}"
            if r["type"] == "audio" and what in seen:
                continue
            seen[what] = 1
            more = ev.get("agent_response") or ev.get("user_transcript") or (ev.get("tool_name") and f"{ev['tool_name']} {ev.get('parameters')}") or ""
            print(f"      {r['t'] - t0:+.2f} {what} {more}")


async def main():
    for note in vc.NOTES:
        memory().note(note)
    if sys.argv[2:] == ["words"]:
        sounds = {(voice, line): recorded(line, voice) for voice in VOICES for _, line in WORDS}
    else:
        sounds = {(None, line): await vc.record(line, None) for _, line in SHORT + TALK}
    outs = {name: [] for name in WAYS}

    async def tried(n, name, how):
        try:
            await one(n, name, how, sounds, outs[name])
        except Exception as e:
            outs[name].append(f"{name}: {type(e).__name__}: {str(e)[:300]}")
    await asyncio.gather(*(tried(n, name, how) for n, (name, how) in enumerate(WAYS.items())))
    if sys.argv[2:] == ["words"]:
        print("  ".join(line.strip() for out in outs.values() for line in out if "heard after" in line or "Error" in line))
        for _, line in WORDS:
            print(f"{line}\n" + "\n".join(f"    address {a}: " + " / ".join(TABLE.get((a, v, line), "-") for v in VOICES)
                                          for a in range(len(addresses))))
        return
    print("\n".join(line for out in outs.values() for line in out))
    log.flush()
    if "gestures" in WAYS:
        order()


if __name__ == "__main__":
    asyncio.run(main())
