"""Who was that said to, asked the way the robot would: one `claude` that stays open for a whole conversation, gets every line as it
comes and answers with a number, 0 to 100. How good is it with sentences that it has never seen, how long does an answer take, and
how much memory does it need?

    uv run python wip/whom2.py [ROUTE ...]          ROUTE like claude:claude-opus-5-6:low; two of them if none is given

"!" was for him, "-" for somebody else, "." was said to him but needs no answer; "T" is what Teddy says or does. Every line of five
words or more is asked twice: without its last two words, while it is still being said, and whole."""
import collections
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

from tonypi.companion import attention
from tonypi.mind import models

SYSTEM = """\
You judge who somebody is talking to. In a room stands Teddy, a small robot bear who hears, talks and moves. His microphone is
always open, so he also hears what people say to each other, into a phone or in a video call, and what a television says. You get
what he hears, line by line, and what he says and does himself in between. Answer each time for the last line alone: how likely was
it said to Teddy?

High, 85 to 100:
- It calls him by his name, or gives him an order that a small robot can carry out: move, look, talk, be quiet, take a picture.
- It asks him something: about himself, his body, what he sees, heard or did, the time, a fact, his opinion.
- It goes on with what he has just said or done, or somebody who talks only to him says one more thing, also about their own day.
Low, 0 to 15:
- One half of a phone or video call: an answer to a question that nobody in the room has asked, "can you hear me now?", a
  greeting or a goodbye to somebody who is not Teddy.
- People who talk to each other: about plans, other people, food, work, or things that only a person can do.
- Talk about Teddy: "he", "the robot", what he can do, how he was made.
- A television.

Once a call or a talk between people has begun, the next lines mostly belong to it, until somebody calls Teddy, tells him to do
something or asks him about himself. A line that ends in "..." is still being said.
Answer with one number from 0 to 100 and nothing else."""

SCENES = {
    "doctor": """
! Teddy, remind me what I wanted to do this morning.
T You wanted to call the doctor about your back. You said it twice.
. Right, thank you.
- Good morning, I would like to make an appointment.
- Yes, I have been there before. Two years ago, I think.
- Thursday is difficult. Do you have anything on Friday?
- Half past nine is perfect.
- Can you spell that for me, please?
- Great, thank you so much. Bye bye.
! Did you get that? Friday at half past nine.
T Friday, half past nine. I will remind you.
! What date is that?
T The second of January.""",
    "child": """
! Teddy, do you want to meet Lily?
T I would like that. Hello, Lily.
- Go on, sweetie, say hello to him.
- Don't be shy, he doesn't bite.
! Can you wave at her?
T (waves) There.
- Look, he's waving at you!
- Do you want to touch his hand? Careful, gently.
- Where did you put your shoes?
- Under the sofa again? Go and get them, please.
! What is your favourite colour?
T Brown, I suppose. It is what I know.
- We have to go in five minutes.
- Have you brushed your teeth?
! Teddy, say goodbye to Lily.
T Goodbye, Lily. Mind the stairs.""",
    "game": """
! Hey Teddy, I'm going to play for a while.
T Do that. I will be here.
- Okay, I'm in. Can everybody hear me?
- Behind you! No, the other side, by the bridge.
- Nice shot.
- I need ammo, who has ammo?
- Wait for me, I'm almost there.
- Did you see that? That was ridiculous.
- One more round and then I have to eat something.
! Teddy, how long have I been playing?
T Nearly two hours. The chair must be tired.
! That long?
T Yes.
- Sorry guys, I was talking to my robot.
- Okay, who starts?""",
    "cooking": """
! Teddy, tell me when ten minutes are over.
T I will.
- How many onions do we need?
- Two, but small ones.
- Could you turn the heat down a bit?
- It smells really good already.
- Is that the pan your mother gave us?
- No, that one broke last winter.
! How much time is left?
T Seven minutes.
- You always put too much salt in it.
- I do not!
! What do you think, is that much salt bad for you?
T For me, yes. It gets into the joints.
- See, he's on my side.
- Can you get the plates?
! Is it ten minutes yet?
T Two more.""",
    "news": """
! Can you be a bit quieter tonight?
T Softer, then.
- The prime minister said on Tuesday that the talks would go on.
- And what does that mean for the people who live there?
- We have been asking ourselves the same question for weeks.
- Stay with us, we'll be right back after the break.
! Do you like watching television?
T I like watching you watch it.
- Tonight on Channel Four: the last secret of the pyramids.
- You won't believe what happened next.
- Call now and get the second one for free!
! Do you know who built the pyramids?
T Many tired people. Kings took the credit.""",
    "dog": """
! What's the time?
T Ten past six.
- Good boy! Who's a good boy?
- No, Rocky, leave it.
- Come here, Rocky, come.
- Do you want to go outside?
- Where is your ball? Where is it?
! We're going for a walk, Teddy.
T Take the leash. He will not mind the rain, you will.
! Is it raining?
T I heard it on the window.
. Then I'll take a jacket.""",
    "door": """
! Teddy, this is the man who fixes the door.
T Good. The door needs it.
- So where exactly does it stick?
- Down here, on the left, when it's cold outside.
- How old is the frame?
- No idea, it was here when we moved in.
- Could you hold this for a second?
- What does he do, your robot?
- He talks, mostly.
! Can you see what he's doing?
T He is kneeling at the door with a screwdriver.
- That's pretty impressive.
- What do I owe you?
- Sixty, cash or card.
! Say thank you.
T Thank you. The door will remember you.""",
    "sleepless": """
! I can't sleep.
T Then stay a while. I don't sleep much either.
! I keep thinking about tomorrow.
T What is tomorrow?
! I have to give a talk in front of sixty people.
T That is a lot of people.
. I always forget what I wanted to say.
! What if they laugh at me?
T Then they were listening.
. You're funny.
T I was not trying to be.
! Could you listen to the beginning?
T Go on.
. Good evening, everybody, and thank you for coming.
T That is a fine beginning.
! Was that too fast?
T A little. Breathe after "everybody".
. Okay, once more then.
. My hands are cold.
! Are you cold sometimes?
T My battery is. I notice it in the mornings.
! Tell me it's going to be fine.
T It is going to be over. Fine is likely, too.""",
    "music": """
! Do you know any good songs?
T A few. None of them recent.
- Alexa, play some jazz.
- Alexa, louder.
- Not that one. Next.
! Do you like this one, Teddy?
T It has a nice pace. Slow.
- Hey Siri, call Dad.
- Hi Dad, how is your knee?
- Did the doctor say anything?
- Okay. Give Mom a kiss from me.
! My dad says hello.
T Say hello back. How is his knee?
. Much better.
! Can you dance to this?
T (dances) There.""",
    "meeting": """
! Stand up, please.
T Standing up.
- Look, I can't promise that before Friday.
- Show me the second page again, please.
- Go ahead, I'm listening.
- Tell her that I'll call back in an hour.
- Come on, that's not fair.
- Okay, let's talk about the budget.
- Can you turn your camera on?
! Teddy, sit down, you're in the picture.
T Sitting down. I look better from the side.
- Ha, yes, that was him.
- Give me a second, I have to find the file.
- Are you still there?
- I think we are done for today.
! Did I sound angry?
T A little. About the budget.
! You can stand up again.
T Standing up.""",
    "party": """
! Teddy, show them how you dance.
T (dances) There.
- Oh my God, that's adorable.
- Where did you buy him?
- I built him myself, well, most of him.
- Can he walk as well?
- A few steps. He falls over sometimes.
! Can you do the disco one too?
T (dances the disco dance) That was the disco one.
- How does he know that?
- He practises at night, in his head.
- My phone can't even set an alarm properly.
! Are you tired now?
T My left knee is warm. The rest of me is fine.
- Do you want another beer?
- Sure, if there is one.
! Which one of us is the tallest?
T From down here you are all very tall.""",
    "couple": """
! Did anybody ring at the door today?
T Once, at eleven. Nobody was at home but me.
- That must have been the parcel.
- Did you order something again?
- Only a lamp. The old one flickers.
- We have three lamps in this room already.
! How many lamps can you see?
T Three. One of them flickers.
- Thank you, that's what I said.
- Fine, I'll send it back.
- What are we having for dinner?
- I thought you wanted to cook.
! What would you cook?
T Nothing. I have no kitchen and no stomach.
- He has a point.""",
}


class Judge:
    """A `claude` on the owner's plan that stays open."""

    def __init__(self, route: models.Route) -> None:
        env = {k: v for k, v in models.os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        self.t0 = time.monotonic()
        self.p = subprocess.Popen(
            [models.binary("claude"), "-p", "--model", route.model, "--effort", route.effort or "low", "--input-format", "stream-json",
             "--output-format", "stream-json", "--verbose", "--include-partial-messages", "--tools", "", "--setting-sources", "",
             "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence", "--system-prompt", SYSTEM],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=tempfile.mkdtemp(), env=env)

    def ask(self, text: str) -> tuple[str, float, float]:
        """The answer, the seconds to its first letter, and to its end."""
        t0, first = time.monotonic(), 0.0
        self.p.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": text}]}}) + "\n")
        self.p.stdin.flush()
        for line in self.p.stdout:
            m = json.loads(line)
            if m.get("type") == "stream_event" and m["event"].get("delta", {}).get("type") == "text_delta":
                first = first or time.monotonic() - t0
            if m.get("type") == "result":
                return str(m.get("result") or m.get("subtype")), first, time.monotonic() - t0
        return "it ended", first, time.monotonic() - t0

    def memory_mb(self) -> float:
        pids, total = [str(self.p.pid)], 0
        rows = [r.split() for r in subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout.splitlines()]
        for pid in pids:
            pids += [r[0] for r in rows if r[1] == pid]
            total += sum(int(r[2]) for r in rows if r[0] == pid)
        return total / 1024


def play(route: models.Route, scene: str, text: str) -> list[tuple]:
    judge, new, got = Judge(route), [], []
    for line in text.strip().splitlines():
        mark, line = line[0], line[2:]
        if mark == "T":
            new.append(f"Teddy: {line}")
            continue
        words = line.split()
        for how, words_ in (("so far", " ".join(words[:-2]) + " ..."),) * (len(words) >= 5) + (("whole", line),):
            answer, first, end = judge.ask("\n".join([*new, f"Heard: {words_}"]))
            new = []
            n = re.fullmatch(r"\D*(\d+)\D*", answer)
            got.append((scene, mark, how, words_, int(n[1]) if n else None, first, end, answer))
    got.append((scene, "memory", judge.memory_mb(), time.monotonic() - judge.t0))
    judge.p.stdin.close()
    judge.p.wait(10)
    return got


def main() -> None:
    routes = models._routes(",".join(sys.argv[1:]) or "claude:claude-opus-5-6:low,claude:claude-sonnet-5-6:low")
    table = collections.defaultdict(dict)
    for route in routes:
        with ThreadPoolExecutor(6) as pool:
            rows = [r for scene in pool.map(lambda s: play(route, *s), SCENES.items()) for r in scene]
        memory, rows = [r for r in rows if r[1] == "memory"], [r for r in rows if r[1] != "memory"]
        print(f"\n## {route}: {len(rows)} questions; not a number: {[r[7][:60] for r in rows if r[4] is None][:5]}")
        firsts = [next(r for r in rows if r[0] == s) for s in SCENES]
        rest = [r for r in rows if r not in firsts]
        spread = lambda xs: f"median {statistics.median(xs):.2f}, 9 of 10 below {sorted(xs)[int(0.9 * len(xs))]:.2f}, worst {max(xs):.2f} s"  # noqa: E731
        print(f"to the first letter: {spread([r[5] for r in rest])}; to the end: {spread([r[6] for r in rest])}")
        print(f"the first question of a conversation, with the start of `claude`: {spread([r[6] for r in firsts])}")
        print(f"memory of one: {statistics.median(m[2] for m in memory):.0f} MB")
        for how in ("whole", "so far"):
            mine, other = ([r[4] for r in rows if r[1] == mark and r[2] == how and r[4] is not None] for mark in "!-")
            print(f"{how}: " + ", ".join(f"below {t}: {sum(n < t for n in mine)}/{len(mine)} for him, "
                                         f"{sum(n < t for n in other)}/{len(other)} for others" for t in (10, 20, 30, 40, 50, 60)))
        for r in rows:
            table[r[0], r[1], r[2], r[3]][str(route)] = r[4], r[6]
    print("\n## every question: mark, whole or so far, sure without asking, then number and seconds of each model")
    for (scene, mark, how, text), got in table.items():
        sure = attention.called(text) or attention.commands(text) or bool(attention.STOP_ANY.search(text))
        print(mark, how[0], "sure" if sure else "    ", *(f"{'?' if n is None else n:>3} {s:.2f}" for n, s in got.values()), f"{scene}: {text}")


if __name__ == "__main__":
    main()
