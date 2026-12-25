"""Which numbers do the events of ElevenLabs carry around an interruption, and is a reply after one ever dropped by us?
One real conversation, raw. Nothing is heard and nothing moves.

    uv run python wip/ids.py FILE        FILE: a signed address (wss://...), good for 15 minutes (2 minutes)"""
import asyncio
import base64
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from push import recorded  # noqa: E402
from websockets.asyncio.client import connect  # noqa: E402

RATE = 16_000
ROUNDS = [  # what he is asked, after how many seconds of his voice something comes in between, and what: typed or spoken
    ("Tell me about the sea, in five sentences.", 1.0, "typed", "Say one short sentence about a kettle."),
    ("Tell me about trains, in five sentences.", 3.0, "typed", "Say one short sentence about bread."),
    ("Say one short sentence about snow.", 0.3, "typed", "Say one short sentence about bees."),
    ("Say one short sentence about winter.", 1.5, "typed", "Say one short sentence about a hat."),
    ("Tell me about old clocks, in five sentences.", 2.0, "spoken", "What is the capital of France?"),
    ("Tell me about the moon, in five sentences.", 4.0, "spoken", "Do you like rain?"),
    ("Say one short sentence about stairs.", 0.5, "spoken", "What is two plus three?"),
    ("Say one short sentence about a lamp.", 1.2, "spoken", "How many legs does a spider have?"),
]


async def main() -> None:
    t0, mic, rows, until, came = time.monotonic(), bytearray(), [], [0.0], [0.0]
    async with connect(Path(sys.argv[1]).read_text().split()[0], max_size=None, compression=None) as ws:
        async def send(**e):
            await ws.send(json.dumps(e))

        async def microphone():
            nxt = time.monotonic()
            while True:
                piece, mic[:] = bytes(mic[:RATE // 5]).ljust(RATE // 5, b"\0"), mic[RATE // 5:]
                await send(user_audio_chunk=base64.b64encode(piece).decode())
                nxt += 0.1
                await asyncio.sleep(max(0.0, nxt - time.monotonic()))

        def note(kind, number="", text=""):
            print(f"{time.monotonic() - t0:7.2f}  {kind:<26} {number!s:>5}  {text}", flush=True)

        async def read():
            async for raw in ws:
                m = json.loads(raw)
                kind = m.get("type")
                ev = next((v for k, v in m.items() if k != "type" and isinstance(v, dict)), {})
                if kind == "ping":
                    await send(type="pong", event_id=ev["event_id"])
                elif kind == "audio":
                    s = len(base64.b64decode(ev["audio_base_64"])) / 2 / 24_000
                    until[0] = max(until[0], time.monotonic()) + s
                    came[0] = time.monotonic()
                    said = "".join((ev.get("alignment") or {}).get("chars", []))
                    note("audio", ev["event_id"], f"{s:.2f} s {said!r}")
                    rows.append((time.monotonic(), "audio", int(ev["event_id"])))
                else:
                    if kind == "interruption":
                        until[0] = time.monotonic()
                        rows.append((time.monotonic(), kind, int(ev["event_id"])))
                    note(kind, ev.get("event_id", ""), json.dumps({k: v for k, v in ev.items() if k != "event_id"})[:160])

        await send(type="conversation_initiation_client_data", conversation_config_override={"agent": {"prompt": {
            "prompt": "You are Teddy, a calm little robot. Do what you are asked. Use no tools."}}})
        tasks = [asyncio.create_task(read()), asyncio.create_task(microphone())]
        sounds = {b: recorded(b, "Samantha").tobytes() for _, _, how, b in ROUNDS if how == "spoken"}
        await asyncio.sleep(2)
        for a, after, how, b in ROUNDS:
            print(f"\n--- {a} | after {after} s, {how}: {b}")
            came[0] = 0.0
            await send(type="user_message", text=a)
            end = time.monotonic() + 8
            while not came[0] and time.monotonic() < end:
                await asyncio.sleep(0.01)
            await asyncio.sleep(after)
            note("in between:", "", how)
            t, came[0] = time.monotonic(), 0.0
            if how == "typed":
                await send(type="user_message", text=b)
            else:
                mic += sounds[b]
            await asyncio.sleep(1.5 + len(mic) / 2 / RATE)
            end = time.monotonic() + 6
            while time.monotonic() < end and not (came[0] and time.monotonic() > max(until[0], came[0]) + 1):
                await asyncio.sleep(0.02)
            after_it = [(k, n) for at, k, n in rows if at > t]
            dead = max((n for k, n in after_it if k == "interruption"), default=None)
            last = max((i for i, (k, _) in enumerate(after_it) if k == "interruption"), default=-1)
            got = [n for k, n in after_it[last + 1:] if k == "audio"]
            print(f"=== interruption {dead}; pieces of sound after it {got}; dropped by us: "
                  f"{[n for n in got if dead is not None and n <= dead]}")
        for task in tasks:
            task.cancel()


if __name__ == "__main__":
    asyncio.run(main())
