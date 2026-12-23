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
IMPERATIVE = re.compile(rf"^\W*(?:(?:hey|ok|okay|now|please|and|then|so)\W+)*(?:{ROBOT_VERBS})\b", re.I)
MOVE_INTENT = re.compile(rf"\b(?:{ROBOT_VERBS.replace('|stop|halt|freeze', '')})\b", re.I)
NOT_A_MOVE = re.compile(r"\b(don'?t|do not|stay|stand still|keep still|no more)\b", re.I)
SECOND_PERSON = re.compile(r"\b(you|your|you're|yourself)\b", re.I)
REQUEST = re.compile(r"^\W*(can|could|would|will|do|did|are|have|what|where|how|why|who|when|is)\b.*\byou\b", re.I)
# "Hey Sarah," / "Mom, ..." at the start: talking to someone else
OTHER_VOCATIVE = re.compile(r"^\W*(?:hey|hi|ok|okay|oh)?\W*([A-Z][a-z]{2,})\W*,", re.U)
NOT_NAMES = {"Tony", "Toni", "Teddy", "Teddie", "Eddie", "Tiny", "Pony", "Ciao", "Okay", "Well", "Yes", "Yeah", "Now", "Please", "So", "And",
             "Then", "Look", "Wait", "Stop", "Thanks", "Thank", "Sorry", "Hello", "Whoa", "Good", "Great", "Nice"}


@dataclass
class Social:
    """What the engine knows about the people around Tony (monotonic times; -inf = never)."""
    tony_spoke_t: float = -1e9  # Tony finished saying something
    tony_asked_t: float = -1e9  # ... and it was a question
    addressed_t: float = -1e9  # the last utterance judged "yes"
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
    if (w := _since(now, social.addressed_t, 30.0)) > 0:
        cue(round(2.0 * w + 0.3, 1), "ongoing conversation")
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
    if stop:
        cue(1.5, "stop")
    elif IMPERATIVE.search(text):
        cue(2.5, "command for a robot")
    elif REQUEST.search(text):
        cue(2.4 if MOVE_INTENT.search(text) else 1.0, "asks 'you'" + (" to move" if MOVE_INTENT.search(text) else ""))
    elif SECOND_PERSON.search(text):
        cue(0.5, "says 'you'")
    m = OTHER_VOCATIVE.match(text)
    if m and m.group(1) not in NOT_NAMES and not NAME.search(m.group(1)):
        cue(-2.5, f"talking to {m.group(1)}")
    if len(words) > 35 and not NAME.search(text):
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
