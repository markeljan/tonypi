"""Who is Tony being talked to by? Addressee judgement from every cue the senses have, no wake word.

`judge()` scores one finished utterance (log-odds, summed cues, logistic) and returns a Verdict: "yes" (talk to
Tony: answer it), "maybe" (the brain decides, with the cues) or "no" (background: stay quiet). It is deterministic
and instant; the flagship brain, which receives every utterance together with the verdict, makes the final call on
"maybe". Stop and move intents are parsed here too: stopping is part of the engine, not an override layer.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

# A stop is a short imperative at the start of an utterance. Leading fillers and the name are allowed ("Whoa, stop!",
# "Hey, Tony. Stop."); "don't stop" / "walk until I say stop" / "stopwatch" are not stops. "Ready" and "Eddie" are how
# speech recognition writes "Teddy" now and then.
FIRST = (r"^\W*(?:(?:hey|hi|ok|okay|oh|whoa|wait|no|please)\W+)*(?:(?:tony|tedd(?:y|ie|i)|eddie|ready)\W+)?"
         r"(?:please\W+)?")
STOP_WORDS = re.compile(FIRST + r"(stop|halt|freeze|stop it|stop moving)\b", re.I)
WAIT_WORDS = re.compile(FIRST + r"(wait|hold on|hang on|hold it)\b", re.I)  # while he moves they mean the same
STOP_ANY = re.compile(r"\b(stop|halt|freeze)\b", re.I)
# He is Teddy and Tony. Speech recognition hears "Tony" as "tiny", "pony" and "ciao" too (docs/GPT_LIVE.md), and "Teddy"
# at the start as "Eddie".
NAME = re.compile(r"\b(ton(?:y|i|ey|ie)|tedd(?:y|ie|i)|tiny|pony|ciao)\b", re.I)
NAME_EDGE = re.compile(r"^\W*(?:(?:hey|hi|ok|okay|oh|yo)\W+)?(ton(?:y|i|ey|ie)|tedd(?:y|ie|i)|eddie|tiny|pony|ciao)\b|"
                       r"\b(ton(?:y|i|ey|ie)|tedd(?:y|ie|i))\W*$", re.I)
# Body verbs Tony knows: an imperative with one is very likely meant for him
ROBOT_VERBS = (r"walk|turn|wave|look|come|stand|sit|dance|bow|kick|go|step|move|follow|get up|lie down|squat|"
               r"show|tell|say|find|grab|face|stop|halt|freeze|wake up|sleep|rest|watch|listen")
# What people say before they come to it: "Hey, can you ...", "Yeah, just sit down."
SO = r"^\W*(?:(?:hey|hi|hello|ok|okay|oh|yeah|yes|yep|no|now|well|so|and|but|then|just|please|cool|alright|uh|um)\W+)*"
IMPERATIVE = re.compile(rf"{SO}(?:{ROBOT_VERBS})\b", re.I)
MOVE_INTENT = re.compile(rf"\b(?:{ROBOT_VERBS.replace('|stop|halt|freeze', '')})\b", re.I)
NOT_A_MOVE = re.compile(r"\b(don'?t|do not|stay|stand still|keep still|no more)\b", re.I)
SENTENCE = re.compile(r"(?<=[.!?])\s+")
SECOND_PERSON = re.compile(r"\b(you|your|you're|yourself)\b", re.I)
REQUEST = re.compile(SO + r"(can|could|would|will|do|did|are|have|what|where|how|why|who|when|is)\b.*\byou\b", re.I)
# "Hey Sarah," / "Mom, ..." at the start: talking to someone else. A word that is missing among those which are no names costs
# more than one too many: "Hey, can you dance?" was taken for talk to somebody called Hey.
OTHER_VOCATIVE = re.compile(r"^\W*(?:(?i:hey|hi|hello|ok|okay|oh)\W+)?([A-Z][a-z]{2,})\W*,", re.U)
NOT_NAMES = set("""Tony Toni Teddy Teddie Eddie Tiny Pony Ciao Robot Bear Buddy Dude Man Bro Friend
    Hey Hello Yes Yeah Yep Yup Nope Nah Okay Alright Right Sure Exactly Correct True Cool Nice Good Great Perfect Awesome Fine
    Well Now Then And But Also Anyway Actually Honestly Basically Seriously Maybe Please Sorry Thanks Thank Welcome Whoa Wow
    Damn Hmm Umm Uhh Huh Look Listen Wait Stop Come Again First Second Next Finally Today Tomorrow Tonight Yesterday Later
    Meanwhile Morning Afternoon Evening Night Goodnight There Here This That These Those What Where When Why How Who Which
    You They She For From With Because Since Although However Instead Still Just Only Not All Both Two Three Left Right
    The His Her Our Your Their Its One Some Any Every Each Many More Most Much Such Same Other Another Nothing Something Anything
    Everything Someone Somebody Everyone Everybody Anyone Anybody Nobody About Above After Around Before Behind Below Between
    During Inside Into Like Near Off Out Over Past Through Under Until Upon Within Without Unless Whether While Once Are Was Were
    Been Can Could Did Does Done Had Has Have Might Must Should Would""".split())  # and nobody is called Moving


@dataclass
class Social:
    """What the engine knows about the people around Tony (monotonic times; -inf = never)."""
    tony_spoke_t: float = -1e9  # Tony finished saying something
    tony_asked_t: float = -1e9  # ... and it was a question
    addressed_t: float = -1e9  # the last utterance judged "yes", or that he answered
    voice_db: float | None = None  # ... and how loud it was
    person_t: float = -1e9  # a person was seen
    facing_t: float = -1e9  # a person was seen facing Tony (looking at the camera)
    gesture_t: float = -1e9  # someone waved or pointed at Tony
    handled_t: float = -1e9  # someone touched / picked up / moved Tony
    ambient_since: float | None = None  # background speech without anyone talking to Tony since then
    typed_t: float = -1e9  # a typed request (the owner is at a keyboard: present)


@dataclass
class Verdict:
    text: str
    addressed: str  # "yes" | "maybe" | "no"
    p: float
    reasons: list[str] = field(default_factory=list)
    stop: bool = False  # a stop intent
    move: bool = False  # asks for a body movement (clears a stop latch when addressed)

    @property
    def against(self) -> list[str]:
        """The cues that spoke against him ("talking to Sarah")."""
        return [r.rpartition(" ")[0] for r in self.reasons if r.rpartition(" ")[2].startswith("-")]

    def note(self) -> str:
        """One line for the brain."""
        return (f'addressed={self.addressed} (p={self.p:.2f}: {", ".join(self.reasons) or "no cues"})')


def commands(text: str) -> bool:
    """Does one of the sentences tell a robot to do something?"""
    return any(map(IMPERATIVE.search, SENTENCE.split(text)))


def _since(now: float, t: float, window: float) -> float:
    """1 right after t, falling linearly to 0 at t + window."""
    dt = now - t
    return 0.0 if dt < 0 or dt > window else 1.0 - dt / window


def judge(text: str, social: Social, now: float, source: str = "mic", loud_db: float | None = None,
          ambient_db: float | None = None) -> Verdict:
    """Is `text` (one finished utterance) meant for Tony? source: mic | local_asr | phone_mic | typed."""
    text = " ".join((text or "").split())
    stop = bool(STOP_WORDS.match(text))
    move = bool(MOVE_INTENT.search(text)) and not NOT_A_MOVE.search(text) and not stop
    if source == "typed":
        return Verdict(text, "yes", 1.0, ["typed"], stop, move)
    words = re.findall(r"[\w']+", text)
    score, reasons = -1.5, []

    def cue(weight: float, why: str) -> None:
        nonlocal score
        if weight:
            score += weight
            reasons.append(f"{why} {weight:+.1f}")

    if NAME_EDGE.search(text):
        cue(3.5, "called by name")
    elif NAME.search(text):
        cue(1.5, "name mentioned")
    if (w := _since(now, social.tony_asked_t, 25.0)) > 0:
        cue(round(3.0 * w + 0.5, 1), "answers Tony's question")
    elif (w := _since(now, social.tony_spoke_t, 12.0)) > 0:
        cue(round(2.0 * w + 0.5, 1), "right after Tony spoke")
    same = None not in (loud_db, social.voice_db) and abs(loud_db - social.voice_db) < 6 and now - social.addressed_t < 180
    if (w := _since(now, social.addressed_t, 30.0)) > 0:
        cue(round(2.0 * w + 0.3, 1), "ongoing conversation")
    elif same:
        cue(0.7, "as loud as whoever talked to Tony")
    if (w := _since(now, social.facing_t, 8.0)) > 0:
        cue(round(1.5 * w + 0.3, 1), "someone facing Tony")
    elif (w := _since(now, social.person_t, 15.0)) > 0:
        cue(round(0.6 * w, 1), "someone in view")
    if _since(now, social.gesture_t, 8.0) > 0:
        cue(1.0, "gestured at Tony")
    if _since(now, social.handled_t, 15.0) > 0:
        cue(1.0, "touching Tony")
    if _since(now, social.typed_t, 60.0) > 0:
        cue(0.8, "owner just typed")
    asks = [s for s in SENTENCE.split(text) if REQUEST.search(s)]
    if stop:
        cue(1.5, "stop")
    elif commands(text):
        cue(2.5, "command for a robot")
    elif any(map(MOVE_INTENT.search, asks)):
        cue(2.4, "asks 'you' to move")
    elif asks:
        cue(1.0, "asks 'you'")
    elif SECOND_PERSON.search(text):
        cue(0.5, "says 'you'")
    m = OTHER_VOCATIVE.match(text)
    if m and m.group(1) not in NOT_NAMES and not m.group(1).endswith("ing") and not NAME.search(m.group(1)):
        cue(-2.5, f"talking to {m.group(1)}")
    if len(words) > 35 and not NAME.search(text) and not (same and SECOND_PERSON.search(text)):
        cue(-1.5, "long monologue")
    if len(words) <= 1 and not stop and not NAME.search(text):
        cue(-1.0, "a single word")
    if loud_db is not None:
        if loud_db >= 24:
            cue(0.5, "close and loud")
        elif loud_db < 12:
            cue(-0.5, "faint")
        if ambient_db is not None and loud_db < ambient_db + 4:
            cue(-1.0, "as loud as the background talk")
    if social.ambient_since is not None and now - social.ambient_since > 60 and not NAME.search(text):
        cue(-1.0, "background talk for a while")
    if source == "phone_mic":
        cue(-0.3, "heard by the phone")
    p = 1.0 / (1.0 + math.exp(-score))
    addressed = "yes" if p >= 0.7 else "maybe" if p >= 0.35 else "no"
    return Verdict(text, addressed, round(p, 3), reasons, stop, move)


def is_question(text: str) -> bool:
    return (text or "").rstrip().endswith("?")
