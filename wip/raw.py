"""Every event of a few answers with a tool call in them: which numbers do they carry, and how do the letters show where a
paragraph ends? Real conversations held as text. Nothing is heard and nothing moves.

    uv run python wip/raw.py FILE [ROUNDS [LINE...]]       FILE: a signed address (wss://...), good for 15 minutes"""
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["TONYPI_RUN_DIR"] = tempfile.mkdtemp(prefix="tony-", dir="/tmp")
sys.path[:0] = ["tools"]
import voice_check as vc  # noqa: E402

from tonypi.mind import models  # noqa: E402

LINES = ["Turn a quarter to the right.", "Turn around.", "Look to your left. What do you see there?", "Do a squat.",
         "How is your battery? And wave.", "What did I say about my car?", "Wave, and tell me a story in two paragraphs.",
         "Will it rain tomorrow?"]
url = Path(sys.argv[1]).read_text().split()[0]


async def one(n: int) -> str:
    out, brain, t0 = [f"## {n}"], vc.Brain(), time.monotonic()
    talk = vc.make(brain, next(r for r in models.routes("voice") if r.via == "eleven"), url, None)
    on, answer = talk._on, talk._answer

    async def noted(m):
        ev = next((v for k, v in m.items() if k != "type" and isinstance(v, dict)), {})
        if m.get("type") not in ("ping", "vad_score"):
            what = {k: v for k, v in ev.items() if k not in ("audio_base_64", "normalized_alignment", "alignment")}
            if m["type"] == "audio":
                a, b = ev.get("alignment") or {}, ev.get("normalized_alignment") or {}
                what |= {"ms": len(ev["audio_base_64"]) * 3 // 4 // 48, "chars": "".join(a.get("chars", [])),
                         "from_ms": (a.get("char_start_times_ms") or [None])[0]}
                if b.get("chars") != a.get("chars"):
                    what["normalized"] = "".join(b.get("chars", []))
            out.append(f"{time.monotonic() - t0:6.2f}  {m['type']:<24} {json.dumps(what, ensure_ascii=False)}")
        await on(m)

    async def noted_answer(call_id, name, result):
        out.append(f"{time.monotonic() - t0:6.2f}  -> result of {name}: {json.dumps(result)[:160]}")
        await answer(call_id, name, result)
    talk._on, talk._answer = noted, noted_answer
    mic = asyncio.create_task(vc.microphone(brain.audio))
    await talk.start()
    for line in sys.argv[3:] or LINES[n % 2::2]:
        out.append(f"{time.monotonic() - t0:6.2f}  SAID TO HIM: {line}")
        await talk.tell(line)
        t = time.monotonic()
        while time.monotonic() - t < (60 if sys.argv[3:] else 9) and not (brain.audio.speaker.until > t and time.monotonic() > brain.audio.speaker.until + 1.5):
            await asyncio.sleep(0.05)
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()
    return "\n".join(out)


async def main() -> None:
    for text in await asyncio.gather(*(one(n) for n in range(int(sys.argv[2]) if len(sys.argv) > 2 else 6))):
        print(text, end="\n\n", flush=True)
    os._exit(0)


if __name__ == "__main__":
    asyncio.run(main())
