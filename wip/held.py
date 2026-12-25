"""He has called a tool, and its answer does not come for some seconds. Does he still hear what is said to him, typed or
aloud, how soon does he answer, and what becomes of the late answer? The bare protocol, without the robot's code. Nothing is
heard and nothing moves.

    uv run python wip/held.py FILE [ROUNDS]       FILE: a signed address (wss://...), good for 15 minutes

Five ways, each in ROUNDS conversations of its own (at most ten at once): typed (a line typed 2 s after the call, its answer 6 s
later), spoken (the same aloud), let_go (spoken, and the call is answered as soon as the words are known), answer_news (after
3 s the answer to the call and right after it what he sees), news_answer (the other way round)."""
import asyncio
import base64
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RATE = 16000
PROMPT = ("You are a small robot with a calm voice. When somebody asks you to look, call the tool `see` with eye=\"head\" and a "
          "question, and say one short sentence about it. Its answer only says that it has begun: what you see you are told later, "
          "between <senses> and </senses>. Then say in one short sentence what is there. Whatever else you are asked, answer in one "
          "short sentence. Never use another tool.")
BEGUN = {"ok": True, "doing": "looking", "finished": False,
         "now": "If you have already said something about it, end your turn without another word."}
DONE = BEGUN | {"finished": True}
NEWS = "<senses>You have looked. A black cat sits on a chair and washes its face.</senses>"
ASK = "Never mind that. How much is two plus three?"


def spoken(line: str) -> bytes:
    if sys.platform != "darwin":
        return bytes(RATE * 2)
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        subprocess.run(["say", "-v", "Samantha", "-o", f.name, "--file-format=WAVE", f"--data-format=LEI16@{RATE}", line], check=True)
        raw = Path(f.name).read_bytes()
    return raw[raw.index(b"data") + 8:]


async def one(url: str, way: str, n: int, sound: bytes) -> str:
    from websockets.asyncio.client import connect

    log, t0, call, mic = [], time.monotonic(), asyncio.get_running_loop().create_future(), asyncio.Queue()

    def note(what: str) -> None:
        log.append(f"   {time.monotonic() - t0:6.2f} {what}")

    async with connect(url, max_size=None, compression=None) as ws:
        async def send(**m) -> None:
            await ws.send(json.dumps(m))

        async def microphone() -> None:
            """All the time, as from a real one: silence, or what is in the queue."""
            t, left = time.monotonic(), b""
            while True:
                left = left or (mic.get_nowait() if not mic.empty() else b"")
                chunk, left = left[:RATE // 5], left[RATE // 5:]
                await send(user_audio_chunk=base64.b64encode(chunk.ljust(RATE // 5, b"\0")).decode())
                t += 0.1
                await asyncio.sleep(max(0, t - time.monotonic()))

        async def answers(what: dict) -> None:
            note(f"-> the call is answered, finished: {what['finished']}")
            await send(type="client_tool_result", tool_call_id=call.result(), result=json.dumps(what), is_error=False)

        async def reads() -> None:
            async for raw in ws:
                m = json.loads(raw)
                kind, ev = m.get("type"), next((v for k, v in m.items() if k != "type" and isinstance(v, dict)), {})
                if kind == "ping":
                    await send(type="pong", event_id=ev["event_id"])
                elif kind == "audio":
                    if not log or "sound" not in log[-1]:
                        note("sound")
                elif kind == "client_tool_call":
                    note(f"calls {ev['tool_name']} {json.dumps(ev.get('parameters'))}")
                    if not call.done():
                        call.set_result(ev["tool_call_id"])
                    else:  # one that he should not have made
                        await send(type="client_tool_result", tool_call_id=ev["tool_call_id"], result=json.dumps(DONE), is_error=False)
                elif kind == "user_transcript":
                    note(f"hears: {ev['user_transcript']}")
                    if way == "let_go" and call.done() and not let_go.done():
                        let_go.set_result(None)
                elif kind == "agent_response":
                    note(f"says: {ev['agent_response']!r}")
                elif kind != "conversation_initiation_metadata" and kind != "agent_response_metadata":
                    note(f"{kind} {json.dumps(ev)[:100]}")
        let_go = asyncio.get_running_loop().create_future()
        await send(type="conversation_initiation_client_data", conversation_config_override={"agent": {"prompt": {"prompt": PROMPT}}})
        tasks = [asyncio.create_task(reads()), asyncio.create_task(microphone())]
        await asyncio.sleep(1)
        note("-> asks him to look")
        await send(type="user_message", text="Look ahead of you, please. What is there?")
        try:
            await asyncio.wait_for(asyncio.shield(call), 12)
            if way in ("typed", "spoken", "let_go"):
                await asyncio.sleep(2)
                if way == "typed":
                    note(f"-> types: {ASK}")
                    await send(type="user_message", text=ASK)
                else:
                    note("-> begins to speak")
                    mic.put_nowait(sound)
                    await asyncio.sleep(len(sound) / 2 / RATE)
                    note("-> has said it")
                if way == "let_go":
                    await asyncio.wait_for(let_go, 15)
                    await answers(DONE)
                    await asyncio.sleep(8)
                else:
                    await asyncio.sleep(8)
                    await answers(DONE)
                    await asyncio.sleep(5)
            else:
                await asyncio.sleep(3)
                for what in ("answer", "news") if way == "answer_news" else ("news", "answer"):
                    if what == "answer":
                        await answers(DONE)
                    else:
                        note("-> the news")
                        await send(type="user_message", text=NEWS)
                    await asyncio.sleep(0.03)
                await asyncio.sleep(7)
            note("-> asks once more")
            await send(type="user_message", text="And how much is four plus four?")
            await asyncio.sleep(5)
        except TimeoutError:
            note("-> gives up")
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return "\n".join([f"## {way} {n}", *log])


async def main() -> None:
    url, rounds = Path(sys.argv[1]).read_text().split()[0], int(sys.argv[2]) if len(sys.argv) > 2 else 2
    sound = spoken(ASK)
    print("\n".join(await asyncio.gather(*(one(url, way, n, sound) for way in ("typed", "spoken", "let_go", "answer_news", "news_answer")
                                          for n in range(rounds)))))


if __name__ == "__main__":
    asyncio.run(main())
