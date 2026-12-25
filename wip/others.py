"""People talk to each other and on the phone, also about him, and now and then to him. Does he answer what is for him, and only
that? Real conversations held as text. The companion engine judges every sentence as on the robot, by a clock of its own, and its
doubts go to the voice. Nothing is heard and nothing moves.

    uv run python wip/others.py FILE [ROUNDS] [VERSIONS] [SCENES]       FILE: a signed address (wss://...), good for 15 minutes

before: cues, doubt and prompt as on 2026-12-23, 1 pm (attention_old.py) | judge: the new cues | all: and the words of voice.md
for them | those in WORDS: the new cues, and other words. "!" is for him and has to be answered, "-" is for somebody else, "." is
said to him but needs no answer. Everything goes to others.jsonl beside FILE."""
import asyncio
import collections
import importlib.util
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

os.environ["TONYPI_RUN_DIR"] = tempfile.mkdtemp(prefix="tony-", dir="/tmp")
sys.path[:0] = ["tools"]
import voice_check as vc  # noqa: E402

from tonypi.companion import engine as engine_py  # noqa: E402
from tonypi.mind import models  # noqa: E402

spec = importlib.util.spec_from_file_location("attention_old", Path(__file__).with_name("attention_old.py"))
old = sys.modules["attention_old"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
new_judge = engine_py.judge

SCENES = {
    "visitor": """
! Teddy, wave at my friend.
- See, I told you that he does that.
- He got a lot better since last week.
- Yeah, he's called Teddy. He used to have another name.
- It's the voice of the bear from that old film, you know, the one with the robot boy.
! Okay, lift both arms.
- That's so cool. How long did it take you?
- About three weeks, mostly in the evenings.
! Put them down again.
- And the best thing is, he
! Sit down, please.
- We're mostly
! What can you see right now?
- No, that's a bit too much. We'd rather
- The little Teddy runs on a very small computer.
! All right, stand up.
- Shall we get something to eat?
! Teddy, tell her which day it is.
- I'd like to get one of those for my sister.""",
    "phone": """
! Good morning, Teddy.
- Hey, sorry, I was on mute.
- Yeah, I sent it to her on Monday.
- Could you send me the numbers again?
- No, no, it's fine. Let's do it after lunch.
! Teddy, what's three times seventeen?
- Sorry, that was my robot.
- He's a little bear. Well, he has the voice of one.
- So what do you think about the second version?
- Right. Exactly. Uh-huh.
- I would take the blue one, but it's up to you.
- Let me check that. I think it's in the other
- Okay, talk to you tomorrow. Bye.
! So, Teddy, where were we?
! Do a squat.""",
    "alone": """
! Can you stand up straight?
! No, you're still leaning.
. That was me, I moved your leg.
! Is that better now?
. Okay, that looks good.
. I think the knee is the problem.
! Which one is your favourite film?
. I never liked that one.
! What did I say about my car?
. Oh, right.
! Lift your right arm.
! The other one.
. My brother called. He wants to visit on Sunday.
! Should I say yes?
! I'm so tired today.
! Tell me something nice.""",
    "mother": """
! Teddy, do you know a good soup?
- Hi, Mom. No, I'm at home.
- I ate something already.
- She's fine. She started at the new school.
- On the ninth, I think. Or the tenth.
- You don't have to bring anything.
- Are you still driving?
- Okay. Drive carefully. Love you.
! Teddy, do you like my mother?
! And what was the soup again?""",
    "sofa": """
! Hey Teddy, are you awake?
- And now to the weather for the weekend.
- You never told me that you were there that night.
- Did you lock the car?
- I thought you did.
! Teddy, bow.
- Can you pass me the blanket?
- This guy is so annoying. Why does he always shout?
! What was the last thing I asked you to do?
- Let's watch one more.
! Teddy, good night.""",
    "desk": """
! Teddy, how are your motors?
- Hello, everybody. Can you see my screen?
- Next slide, please.
- That was last quarter. This one is up by ten percent.
- Are there any questions?
- Great. Thanks, everyone. Have a nice evening.
! Finally. What time is it?
! Did I talk for too long?
. I need a coffee.
! Show me a little dance.""",
    "kitchen": """
! Teddy, say hello to Anna.
- Where do you keep the salt?
- Second drawer on the left.
- Does he understand everything we say?
- Most of it. He doesn't listen when he's busy.
! Are you listening, Teddy?
- Careful, the pan is hot.
- Do you want some wine?
- Just a little. Thanks.
! What did Anna ask about you?
! Can you do a push-up?
- No way. He's really doing it.""",
    "repair": """
! Is your left knee warm?
. Hold still for a second.
! Does that feel better?
! How about now?
. Hm, that should not be loose.
! Did you fall today?
! Why did you fall?
. Right.
! And how do you feel about it?
! Show me the squat.
. Good, that's better.
! Did you see that?""",
    "evening": """
! Hello there.
! What do you think about when nobody is here?
! I had a terrible day at work.
. They moved the deadline again.
! What would you do?
. I could just tell them no.
! Do you think that's wise?
! Make me laugh.
! Take a picture of me.
. My phone is broken again.
! How warm are your motors?
! Turn around.
. That was a nice turn.
! Go on, tell me a short story about a lighthouse.""",
}
file = Path(sys.argv[1])
url = file.read_text().split()[0]
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
versions = sys.argv[3].split(",") if len(sys.argv) > 3 else ["before", "judge", "all"]
scenes = sys.argv[4].split(",") if len(sys.argv) > 4 else list(SCENES)
OLD_PROMPT = ('- A greeting, a goodbye or a goodnight gets a word back. A television, a phone call, people talking to each other: that\n'
              "  is not for you. Stay silent.\n")
NEW_PROMPT = (Path(vc.models.__file__).parent / "roles/voice.md").read_text()
NEW_PROMPT = NEW_PROMPT[NEW_PROMPT.index("- A greeting, a goodbye"):NEW_PROMPT.index("## Doing things")].rstrip() + "\n"
CALL = NEW_PROMPT.replace("Then\n  `skip_turn`, and again", "Then\n  call the tool `skip_turn` and write no word, and again").replace(
    "All of these are `skip_turn`:", "For all of these you call `skip_turn`:")
assert CALL.count("call the tool") == CALL.count("you call `skip_turn`") == 1
WORDS = {"call": (CALL, "")}  # what stands in voice.md instead of its own words about it; what comes at the end of the prompt
DOUBT = {"before": "", "judge": "", "call": " Then call `skip_turn`."}  # what a doubt ends with, else as in live.py


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


class Effects:
    def __init__(self):
        self.doubts = []

    def attention(self, verdict, early=False):
        if early:
            self.doubts.append(", ".join(verdict.against))

    def body(self):
        return {}

    def reads_along(self):
        return True

    def voice_awake(self):
        return True

    def __getattr__(self, name):
        return lambda *a, **k: None


async def one(version: str, scene: str, n: int, rows: list):
    brain = vc.Brain()
    talk = vc.make(brain, next(r for r in models.routes("voice") if r.via == "eleven"), url, None)
    clock, fx = Clock(), Effects()
    engine = engine_py.CompanionEngine(fx, clock=clock)
    prompt = talk.prompt

    def with_words(why=""):
        text = prompt(why)
        assert NEW_PROMPT in text
        if version in WORDS:
            instead, last = WORDS[version]
            return text.replace(NEW_PROMPT, instead) + last
        return text if version == "all" else text.replace(NEW_PROMPT, OLD_PROMPT)
    talk.prompt = with_words
    says, call, said, calls, speaker = talk.says, talk.call, [], [], brain.audio.speaker

    def noted(text):
        said.append(text)
        says(text)

    async def noted_call(call_id, tool, args):
        calls.append(f"{tool} {json.dumps(args)}")
        await call(call_id, tool, args)
    talk.says, talk.call = noted, noted_call
    wrote, first, on = [], {}, talk._on

    async def raw(m):
        ev = next((v for k, v in m.items() if k != "type" and isinstance(v, dict)), {})
        if m.get("type") == "agent_response":
            wrote.append(ev["agent_response"])
        elif m.get("type") == "audio":
            first.setdefault(int(ev["event_id"]), "".join((ev.get("alignment") or {"chars": ["(none)"]})["chars"]))
        await on(m)
    talk._on = raw

    def sound(level, seconds):
        for _ in range(int(seconds / 0.02)):
            clock.t += 0.02
            engine.on_mic(np.full(320, level, np.int16).tobytes())
    mic = asyncio.create_task(vc.microphone(brain.audio))
    try:
        await talk.start()
        sound(20, 5)
        for line in SCENES[scene].strip().splitlines():
            whom, line = line.split(" ", 1)
            fx.doubts.clear(), said.clear(), calls.clear(), wrote.clear(), first.clear()
            engine_py.judge = (lambda *a, so_far=False, **k: old.judge(*a, **k)) if version == "before" else new_judge
            for i in range(len(words := line.split())):
                sound(1500, 0.3)
                engine.on_partial(" ".join(words[:i + 1]))
            for doubt in fx.doubts:
                await talk.tell(f"<senses>The words you hear now are probably not for you: {doubt}."
                                f"{DOUBT.get(version, ' Then `skip_turn`.')}</senses>", answer=False)
            t = time.monotonic()
            sound(20, 0.8)
            verdict = engine.on_utterance(line)
            engine_py.judge = new_judge
            await talk.tell(line)
            while time.monotonic() < t + 12 and not talk.over.is_set():
                await asyncio.sleep(0.02)
                began = speaker.until > t or calls
                if time.monotonic() > (max(speaker.until, t) + 0.8 if began and not talk.calls else t + 3):
                    break
            answered = bool(said or calls)
            if answered:
                engine.on_answered()
                sound(20, 1.0 + 0.06 * len(" ".join(said)))
                engine.on_tony_spoke(" ".join(said))
            sound(20, 1.5)
            rows.append({"version": version, "scene": scene, "n": n, "whom": whom, "line": line, "p": round(verdict.p, 2), "judged": verdict.addressed,
                         "doubts": list(fx.doubts), "answered": answered, "said": " ".join(said), "calls": list(calls),
                         "wrote": list(wrote), "first": list(first.values())})
            if talk.over.is_set():
                break
    except Exception as e:
        rows.append({"version": version, "error": f"{type(e).__name__}: {str(e)[:200]}"})
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


async def main():
    logging.disable(logging.WARNING)
    rows, t0 = [], time.monotonic()
    room = asyncio.Semaphore(9)

    async def turn(*what):
        async with room:
            await one(*what, rows)
    await asyncio.gather(*(turn(v, s, n) for n in range(rounds) for s in scenes for v in versions))
    good = [r for r in rows if "error" not in r]
    print(f"{len(good)} sentences in {time.monotonic() - t0:.0f} s; {dict(collections.Counter(r['error'] for r in rows if 'error' in r)) or 'no errors'}")
    file.with_name("others.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    share = lambda rs: f"{sum(r['answered'] for r in rs):3d} of {len(rs):3d}"  # noqa: E731
    print(f"\n{'answered:':<10} {'for him':>14} {'for others':>14} {'needs none':>14}      judged for him: yes/maybe/no, for others: yes/maybe/no")
    for v in versions:
        for s in (*scenes, None):
            rs = [r for r in good if r["version"] == v and s in (None, r["scene"])]
            by = {w: [r for r in rs if r["whom"] == w] for w in "!-."}
            j = [collections.Counter(r["judged"] for r in by[w]) for w in "!-"]
            print(f"{v:<7} {s or 'all':<8} {share(by['!']):>10} {share(by['-']):>14} {share(by['.']):>14}      "
                  + ", ".join("/".join(str(c[k]) for k in ("yes", "maybe", "no")) for c in j))
    unsaid = [r for r in good if r["wrote"] and not r["said"]]
    print("\nwrote the name of his silence, by version and whom:", dict(collections.Counter(f"{r['version']} {r['whom']}" for r in unsaid)))
    print("the first piece of the sound of those begins with:", dict(collections.Counter(f[:24] for r in unsaid for f in r["first"])))
    print("all that he wrote in them:", dict(collections.Counter(w for r in unsaid for w in r["wrote"])))
    print("said aloud with 'skip' in it:", [r["said"] for r in good if "skip" in r["said"].lower()])
    print("\nwrong (silent on '!', an answer to '-'), and '.' for comparison:")
    for scene in scenes:
        for line in SCENES[scene].strip().splitlines():
            whom, line = line.split(" ", 1)
            out = []
            for v in versions:
                rs = [r for r in good if r["version"] == v and r["scene"] == scene and r["line"] == line]
                wrong = [r for r in rs if r["answered"] != (whom == "!")]
                example = next((r["said"] or r["calls"][0] for r in wrong if r["answered"]), "")
                out.append(f"{v} {len(wrong)}/{len(rs)}" + (f" {example[:70]!r}" if example else ""))
                doubts = {d for r in rs for d in r["doubts"]}
                out[-1] += f" [{'; '.join(doubts)}]" if doubts else ""
            print(f"  {whom} {line[:60]:<60} " + " | ".join(out))


if __name__ == "__main__":
    asyncio.run(main())
