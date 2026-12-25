"""A voice with a head of its own: one live model that hears the room, answers in his voice and moves his body.

`Talk` is everything such a conversation needs whatever the provider is: who he is and what he knows (the prompt), what
he can do (the tools and their answers) and what is said going into the memory. eleven.py and gemini_live.py add the wire.

The model answers at once and by itself. What needs more thought it hands to the deep brain (`think`, live.py) and goes on
talking; the answer is spoken when it comes. Two things never depend on it: "stop" (the companion engine reads along and
stops the body itself) and the words he has to say exactly (`say`).
"""

from __future__ import annotations

import asyncio
import difflib
import itertools
import json
import logging
import re
import time
from collections import deque
from collections.abc import Callable, Coroutine, Iterable, Iterator
from concurrent.futures import Future, wait
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from functools import partial
from operator import itemgetter

import numpy as np

from tonypi.companion import sight
from tonypi.companion.sight import MODEST
from tonypi.core import bus
from tonypi.core.client import LOOKS, WAYS, BodyClient, BodyError
from tonypi.core.feed import BodyState
from tonypi.home import desk
from tonypi.mind import models, pictures, soul, when
from tonypi.mind import tools as memory_tools
from tonypi.mind.memory import memory, working_memory
from tonypi.mind.tools import Tool
from tonypi.motion.around import GLANCES, NEAR_DEG, QUIET_S, SIDE_DEG, Ended, Turning, bearing, pixels
from tonypi.motion.gait import WALK
from tonypi.motion.tunes import TUNES
from tonypi.tonyd.pulse import ports
from tonypi.voice.audio import LOUDEST, MIC_RATE, NEVER, NORMAL, SOFTEST
from tonypi.voice.hands import Hands
from tonypi.voice.songs import SONGS

log = logging.getLogger("tonypi.voice.talk")

MEMORY_CHARS = 8000  # of memory in the prompt; `recall` finds the rest
LESSONS = 4  # of what he has learned about himself: the deep half needs all of it, a conversation hardly any
LOOK_S = 15  # a look may take this long
CAMERA = "opening the desk camera"  # what he does before a film, in the place of a move
SAYING = "saying that first"  # ... or before a move for which his own words are no company: "Three. Two. One." and a clap
FIRST_WORDS, FIRST_LINES = 5, 3  # so many of them he has said that for, or so many sentences. "Very well." comes before that
WORD_S, SOUND_S = 0.4, 2.0  # his last word takes so long, and the next piece of his voice may be so late
WORDS_COME_S = 1.5  # after a call he goes on writing within this time, or he has nothing to say
FEELS_S = 0.2  # before he walks he stands still and feels how he leans (motion/gait.py)
AT_ONCE, MOST = 5, 20  # so often his body does a move at one go, and so often he may be asked to
NUMBERS = [f"{when.number(n).capitalize()}." for n in range(1, MOST + 1)]  # what he says when he counts
AROUND, ASIDE = "looking around", "looking to your"  # his head goes to both sides and back, or to one of them
FACE, FACING = "face_human", "turning to your human"  # a move for `act`: he turns until he looks at whoever is there
COME, COMING = "walk_to_human", "walking to your human"  # another one, up to 70 cm in front of them
HOME, GOING = "go_back", "walking back to your place"
ARMS_DOWN = "arms_down"  # one more: back into the pose he is in. Asked to stand he would get up from his knees
LOOK_AT = "look_human"  # another one: his head alone finds them
NECK, TESTING = "test_neck", "finding out how far your head goes"
NECK_S, NECK_REST_S = 60, 15  # one side may take so long, and then his neck rests: a servo of it broke once
FREE_NECK, FREEING = "free_neck", "trying your neck, one small step"  # after it has locked itself
TUNE = "play_tune"  # beside whatever else he does: any of his tunes, or one of these songs
SONG = {f"play_{name}": name for name in SONGS}
LOCKED = ("your neck has locked itself and goes neither up nor down ({}). Only your human can take that off: they have to "
          "look at your neck, and then tell you that it is free. Ask them for that")
# Names that the body's own list does not have
MADE_HERE = {FACE, COME, HOME, LOOK_AT, ARMS_DOWN, NECK, FREE_NECK, TUNE, *SONG, "get_up"}
MEASURES = {"knee_bends"}  # moves for tools/. Asked for squats he took this one, 2 of 3 times, 20 s each (2026-12-25)
TO_THE_FLOOR = ("lie_down", "sit_down", "kneel", "push_ups", "get_up")  # out of these he may want to get up at once
LEANING_DEG = 20  # from there on he does not stand any more
# Asked how he was while he walked, he once made up a fall, and getting up broke off his walk (2026-12-24)
ON_FEET, GOES_ON = "you are on your feet, there is nothing to get up from", ". What you are doing goes on"
BACK = "turn_back"  # and what comes after a look aside
SEES = "see"  # a look, as one of a row: from where the moves before it have taken him
TURNS = {"turn_left": "turning left", "turn_right": "turning right", BACK: "turning back"}  # by degrees, not by steps
TURN_DEG, LOOK_DEG, STEP_DEG = 45, 40, 15  # if nobody says how far; to look aside; of one step
ALL_OF_HIM = {FACE: FACING, COME: COMING, HOME: GOING} | TURNS
ASTRAY = {*ALL_OF_HIM.values(), *WAYS}  # when one of these goes wrong, he is not where the next way was to begin
LEADS = {*WAYS, *TURNS} - {BACK}  # the next way: one of these
ELSEWHERE = (*ALL_OF_HIM, *WAYS, *TO_THE_FLOOR, "stand", "rest", "look_")  # after these he sees something else than before
TO_SEE = "turn_", "look_", "face_", "get_up"  # with these he comes to see something
TO_SEE_MORE = "look_up", "look_down"  # ... and with these he looks for what was not in the picture
# With these his feet slip, or his carpet gives way (2026-12-24): his body has to do them so often before he offers them
LEARNING = {"turn_left", "turn_right", "walk_forward", "walk_backward", "kick_left", "kick_right", "one_leg_left",
            "one_leg_right", "pose_crane", "pose_disco", "dance_disco", "model"}
TAKES = {FACE: TURNS.keys(), COME: {*TURNS, "walk_forward"}, HOME: {*TURNS, *WAYS}}  # and what these are made of
OFTEN, SELDOM = 3, 10  # ... and whatever throws him over more than once in so many times he is still learning
HEAD = {"left": "turning your head to the left", "right": "turning your head to the right", "up": "looking up",
        "down": "looking down", "ahead": "looking ahead", "human": "looking for your human, not found yet"}
HEAD_MOVES = {f"look_{way}": way for way in HEAD} | {"look_center": "ahead"}  # the same as moves for `act`
POINTS = {*ALL_OF_HIM, *WAYS, *HEAD_MOVES}  # after these something else is ahead of him
THERE = "your head is there already"
SWINGS = {"nod": "nodding", "shake_head": "shaking your head"}
HEAD_ALONE = {*HEAD.values(), *SWINGS.values()}  # beside whatever the rest of him is doing
BY_NUMBER = {*MADE_HERE, *TURNS, *HEAD_MOVES, *SWINGS}  # what their number says is not how often
SAME_DEG = 2.0  # nobody sees a difference
GLANCE_DEG = GLANCES[1]  # his head turns so far to see what is on one side: his lens sees 45 degrees further
ASIDE_S = 120  # after so long, where he looks is ahead
REFUSED_S = 0.15  # so soon his body says that it may not
FILM_S = 120  # the desk camera stays open for a film
VIDEO_S = 3, 60  # a video through his own eyes: at least and at most
PAGE = "on your page, under Pictures and clips"  # the lab's dashboard, /desk/
NOT_YET = f"not taken yet, it will be {PAGE}"  # he has to turn first, or the desk camera to open
SAID = "If you have already said something about it, end your turn without another word."
SEEN_LATER = "What you see comes to you by itself, without another call. " + SAID
# In 2 of 9 conversations he began to do such things without a word, and then he did so each time: 3 to 18 s of silence
# (2026-12-25)
NOT_A_WORD = "They have not heard a word from you yet. Say something now, if only {}, unless you are to be silent."
IF_SILENT = {SAID: NOT_A_WORD.format("what you are doing"),
             SEEN_LATER: SEEN_LATER.removesuffix(SAID) + NOT_A_WORD.format("that you are looking")}
PATIENCE_S = 20  # so long a call may wait for its answer: ElevenLabs gives up after 30
IN_TURN = {"act", "look", "see"}  # one after the other, in the order in which he asks for them
STOPPED = {"ok": False, "why": "you have been stopped"}
GOODNIGHT = "Say a word of goodnight, if you have not said it yet. Then you are asleep."
LONG = 15  # words: a joke, and not "Looking."
# When he has told a story or a joke meanwhile. "What you have said already, do not say again" did not keep him from telling
# another one. Of two more ways to put it 12 of 32 answers were the news alone, of this one 16 of 16 (2026-12-24).
# "I will save the joke for when I am standing in front of you" (2026-12-25)
NOT_TWICE = (" Tell this and nothing else. Whatever else they wanted to hear, they have heard from you, unless you have put it "
             "off until now.")
FINISH = " Then finish what you had begun to say."  # "Let me look. The lighthouse was built by a man who..."
# Asked for the weather he said "A moment. I am looking at tomorrow", and nobody was looking (2 of 27 times, 2026-12-25)
PROMISE = re.compile(r"(?:\b(?:let me|i(?:'ll| will| am going to|'m going to)) (?:(?:just|quickly|have a|take a|go and) )*"
                     r"(?:look|check|find out|ask|show|see (?:what|whether|if|about))\b"
                     r"|\b(?:i am|i'm) (?:just |already )?(?:looking|checking|finding out|asking)\b|^(?:looking|checking)\b)"
                     r"(?! (?:after|forward|at you|for you|like|good|fine|well|me)\b)"
                     r"|^(?:just )?(?:a|one) (?:moment|second)$", re.I)
PROMISED = ("<senses>You have said \"{}\", but you have used no tool, so nothing has begun. Do it now. If there is nothing to "
            "do, end your turn without a word.</senses>")
# After a look, when he has said hardly anything yet: asked what he saw and for a story, 6 of 12 times he told no story
AND_THEN = " If they asked you for something else besides, do that now, too."
# Asked for what he sees and for the day he told them the day at once, and with what he saw once more, 4 of 4 times. And where
# nobody was to be waved at he kept quiet about it, 1 of 3 times (2026-12-25)
TELL = " Tell them. If they asked you for something else that you have not done or said yet, do that now, too."
# ... and with that line once more, 4 of 4 times, so he is told in his own words what they have heard. With NOT_TWICE he left
# out what he was to do afterwards, too: "tell me what is there, and then sit down"
HEARD = (" Tell them. This they have heard from you already, so leave it out: \"{}\" If they asked you to do something else "
         "that you have not done yet, do that now, too.")
# "Take a step back, and tell me what is there": told what he sees he took that step once more, 7 of 160 times, and up to
# three times over. Or he turned further, away from whom he was to wave at (2026-12-25)
DID = " You have done this already, so leave it out: {}."
# ... but to find something, or to get somewhere, he may have to
SEEKS = re.compile(r"\b(?:find|search|where|till|(?:to|towards?|at|for) (?:me|him|her|them|us|(?:the|your|my|an?) "
                   r"(?!left\b|right\b|side\b)\w+))\b", re.I)
WHATEVER = {*("a ahead am an and are at can do does for front here i in is it look looking me my now of on or right see tell "
              "that the there this to what where which who with you your").split()}
LATER = re.compile(r"\b(?:i['’]ll|i will|(?:i am|i['’]m) going to)\b", re.I)  # he says what he is about to do
SEEN_NOW = "{} That was just now, so look no further. Tell them."
IF_SO = " If that is what they meant, do now what you were to do then."
# "Turn right, and if somebody is there, wave": both calls came in one breath. He waved before he had looked, and said that
# somebody was there. And "If somebody is to your right, wave" he did without any look: 2 of 32 times (2026-12-25)
IF_SEEN = re.compile(r"\b(?:(?:if|unless|in case)\b[^.?!]*\b(?:see|holding|wearing|(?:is|are) there|there (?:is|are)|behind"
                     r"|in front|(?:some|any)(?:body|one)|(?:on|to) (?:your|the) (?:left|right))"
                     r"|when(?:ever)? (?:you (?:can )?see|(?:some|any)(?:body|one)))\b", re.I)
UNSEEN = {"ok": False, "why": "you do not know yet whether you are to. What you see comes to you by itself: after that do it, "
                              "or leave it"}
LOOK_FIRST = {"ok": False, "why": "you have not looked yet, so you do not know whether you are to. `see` first, and then do it "
                                  "or leave it"}
SILENT_S = 4  # he has mostly begun to answer 2 s after he was told something
WAITING = "<senses>They are still waiting to hear from you what you have seen. Tell them, also when nobody is there.</senses>"
# Told so in his instructions he said it of waving and bowing, 4 of 9 times, and of walking never. Told as well that he may
# fall, he thought a moment later that he had, 1 of 3 times (2026-12-24)
OWN_UP = "You are still learning {}: say so in a few words"
# "So I have not taken the steps, and I am not there", he added while he took them, 2 of 4 times (2026-12-25)
STILL_LEARNING = "You are still learning {}, and you are doing it all the same: say so in a few words." + AND_THEN
# With SAID alone he counted down twice, or said "You are good company" twice, 5 of 24 times (2026-12-25)
# Told that it is not done yet, because they have still to hear him out, he said all of it once more, 15 of 20 times, and
# with this never in 24 (2026-12-25)
SAID_IT = "They have heard what was to come before it. End your turn without another word."
THEN_YOU_DO = f"They have heard what was to come before it, and then you do it. {OWN_UP}, and nothing else."
SAY_IT = ("If they are to hear something from you before it, a countdown or a joke, say it now: your body waits until they "
          "have heard it.")
REST_OF_IT = "You have done that. Now do the rest of what they asked you for: {}."
# "Dancing. There once was a robot...": what he said too early was cut off, and later his story had no beginning (2026-12-25)
ANEW = " They have not heard a word of it yet, so begin at the beginning."
AT_IT = "<senses>You are in the middle of a move{}: {}. It goes on while you talk.</senses>"
# Asked how he was when his body was just about to begin, he said that his three steps had gone well (2026-12-25)
ABOUT_TO = "<senses>Your body is just about to begin: {}. It does that while you talk.</senses>"
# "I'm still learning to walk, so I may wobble" lasted as long as the walk: not one of his four steps was counted (2026-12-25)
YOU_COUNT = "Your body waits until they have heard you, and then you go and count."
THEN_YOU_COUNT = f"{OWN_UP}, and nothing else. {YOU_COUNT}"
JUST_COUNT = f"Say in a word or two that you are going. {YOU_COUNT}"
STEPS = "walk_", "step_"
# Squats beside a story he wants to count, too, 4 of 5 times. When the story was over "Four." came out of nowhere (2026-12-25)
COUNTING = re.compile(r"\bcount|\ba?loud\b|\bnumbers?\b", re.I)
COUNTS = "aloud, as your body goes, without doing anything more for it: do not say the numbers yourself"
# They want to hear what he sees when he is there: in what they have said, or in a wish of his row
SIGHT = re.compile(r"\b(?:describe|(?:look|see) around|(?:have|take) a look)\b|\b(?:what|who|whether|if|how many)\b[^.?!]*"
                   r"(?:\b(?:see|holding|wearing|behind|in front|in my hands?|(?:is|are) there|there (?:is|are)"
                   r"|(?:on|to) your (?:left|right))\b"
                   r"|['’]s there\b)|\b(?:some|any)(?:body|one)(?: else)? (?:there|here|around)\b"
                   r"|\bwhen(?:ever)? you (?:can )?see\b", re.I)
ROOM = re.compile(r"\b(?:(?:look|see) around|room)\b", re.I)  # ... and that is more than what is ahead
A_SIDE = re.compile(r"\b(?:on|to) your (left|right)\b", re.I)
LOOKS_ASIDE = re.compile(r"\blook\b[^.?!,]*?\b(left|right)\b", re.I)  # "Look to your left. What is there?"
# "When you see my shoes, bow": for that he opened the camera on the desk, which shows him, 1 of 410 times (2026-12-25)
OF_THEIRS = re.compile(r"\b(?:i|i['’]m|me|my|mine|we|us|our)\b", re.I)
FROM_OUTSIDE = re.compile(r"\b(?:desk|cameras?|outside|behind|yourself|pictures?|photos?|videos?)\b", re.I)
# "Turn back to me" he did by degrees, 5 of 11 times, and his human may be somewhere else by now (2026-12-25)
TO_ME = re.compile(r"\bturn(?: (?:back|a?round|again|yourself|a (?:little|bit)|now|please))* (?:to|towards?) (?:me|us)\b", re.I)
# "Do five squats and tell me a story meanwhile": the story he put behind the squats, 3 of 6 times (2026-12-25)
MEANWHILE = re.compile(r"\b(?:meanwhile|at the same time|(?<!\ba )while (?!i\b|we\b))", re.I)
TO_SAY = re.compile(r"\b(?:tell|say|sing|talk|recite|explain)\b", re.I)
SAY_NOW = "They want to hear this while you do that, so begin with it now: {}."
COUNTS_NOT = "nothing: for your body this is one move"
TALES = re.compile(r"\b(?:jokes?|stor(?:y|ies)|poem|rhyme|riddle|song|sing|while|meanwhile)\b", re.I)  # he has something to say
MORE = re.compile(r"\b(?:again|more|another|until|keep|every|go on)\b", re.I)  # the same move, and not in one go
BY_THE_WAY = re.compile(r"^\W*(?:and )?(?!\w+thing\b)\w+ing\b"  # "Turning."
                        r"|\b(?:look(?:s|ing)?|see|moment|still|learning|new to m[ey]|wobble|fall|neck)\b", re.I)
# "Sitting. And looking around now.", or "I am up.": what he sees he has not told them with that
AT_THAT = re.compile(r"^\W*(?:(?:and|now|still|i am|i['’]m|i have|i['’]ve) )*(?:"
                     r"(?!\w*thing\b|holding\b|wearing\b|looking at (?!you\b|it\b))\w+ing\b(?: (?!is\b|are\b)[\w'’-]+){0,5}"
                     r"|(?:up|down|there|here|back|done|closer|ready)(?: (?:now|again|here|there|on my feet))*"
                     r"|(?:turned|stepped|moved|bowed|waved|nodded|sat|got up)(?: [\w'’-]+){0,3})\W*$", re.I)
SOON_S = 5  # what he was told of the time may be so old when he is to remind them within the hour
PROMISE_S = 0.5  # what he does he mostly begins before he talks about it, and else at once
SENTENCE_S = 1.5  # what is read after so long is another sentence. The end of the one before was not listened to any more
REST_S = 1.5  # nobody has said a word for so long: whoever talked over him has his answer
ANSWERS_S = 0.7  # after a call he mostly says something within that time
REST = ("<senses>When they talked over you, you were about to say this, and nobody has heard it: \"{}\"{} Only when they "
        "ask you to go on: {}go on with exactly that, and tell all the rest.</senses>")
# "Do five squats and tell me a story meanwhile." "Wait." "Go on.": he went on with the story alone (2026-12-25)
UNDONE = " And your body had not done this yet: {}.", "call `act` for it, and "
REST_WORDS = 30  # hardly more of it: with 200 to 400 words he jumped somewhere into them, 3 of 18 times (2026-12-25)
REST_ALL = 80  # but so few of them whole, or he stopped where the piece did, 3 of 3 times (2026-12-25)
ENOUGH = "A word, or none. What you were telling is over, too, until your human asks you to go on."
MOVED_SINCE = ("<senses>Hands have moved your joints since you kept how you stand. This is another pose, and it is not "
               "saved.</senses>")

_S = {"type": "string"}
# His own tools. The moves are named in the prompt, not here: they change, and some providers keep a tool as it was
# registered. tonyd refuses what he cannot do and says why. What goes without saying is not `required`: a call that lacks
# something is refused by ElevenLabs before anybody here sees it, and another model answers 2 s later (3 of 3 "two more
# minutes", 2026-12-25).
TOOLS: dict[str, Tool] = {t.name: t for t in (
    Tool("act", "Do something with your body, now. It starts at once and takes over from what you were doing. It answers "
         "when the move has started, not when it is over.",
         {"move": {**_S, "description": "The name of one of your moves, exactly as listed in your instructions."},
          "count": {"type": "integer", "description": f"How many steps or repeats, 1 to {MOST}; nothing for a move that says "
                                                      "itself how many. For turning: how many degrees, 10 to 180. "
                                                      "For looking somewhere: how many degrees further than now."},
          "aloud": {"type": "boolean", "description": "true: when you are asked to count them. Then you say one, two, three "
                                                      "by yourself while your body goes."},
          "then": {"type": "array", "description": "What to do after it, when you are asked for more than one thing, in "
                                                   "that order, each one when the one before it is over.",
                   "items": {**_S, "description": "The name of a move, for walking with the number of steps and for "
                                                  "turning with the degrees: \"turn_left 90\". Or what they want to hear "
                                                  "from you at that point, like \"say something nice\", \"tell them what "
                                                  "you see\" or \"tell them that you are there\": then you hear when it is "
                                                  "time for that. A story to tell meanwhile does not belong here: you just "
                                                  "tell it."}},
          "after": {"type": "boolean", "description": "true: not now but when the move that you are doing is over, for \"and "
                                                      "then ...\" while you still move, or when they have heard from you what "
                                                      "is to come before it: a countdown, a joke, a story."},
          "film": {"type": "boolean", "description": "true: when you are asked for a video of it. The desk camera opens "
                                                     "first, which takes up to half a minute, and then you begin."}},
         (), None),
    Tool("stop", "Stand still at once, and do not move again until your human asks you to.", {}, (), None),
    Tool("look", "Turn your head. It answers with how far it goes, and says so when it goes no further. Turned to one "
         "side it comes back by itself after a while. Not to find out what is there: for that is `see`, which turns "
         "you by itself.",
         {"to": {**_S, "enum": list(HEAD), "description": "Which way. human: at whoever is there, wherever they are."},
          "further": {"type": "integer", "description": "For \"a little more\": how many degrees further than now, 5 or so."}},
         (), None),
    Tool("see", "Look through one of your eyes. Always do this before you say what you see. It answers when you have begun "
         "to look; what is there you notice a moment later.",
         {"question": {**_S, "description": "What you want to know about the picture."},
          "eye": {**_S, "enum": ["head", "left", "right", "around", "desk"],
                  "description": "head: what is in front of you (the usual one). left, right: what is on that side of you; "
                                 "you turn there for it, and back. around: the whole room, when you are asked to look "
                                 "around, for both sides or to find something. You look to both sides for it, which takes "
                                 "a while, and you will notice when it is over. desk: yourself and the room, seen "
                                 "from the desk camera."},
          "keep": {"type": "boolean", "description": "true: when you are asked to take a picture. Your human gets it."},
          "film": {"type": "integer", "description": "When you are asked for a video of your human, or of anything else in "
                                                     "front of you: how many seconds, 10 if nobody says. It runs from now "
                                                     "on while you go on talking, and you will notice when it is over."}},
         (), None),
    Tool("feel", "How your body is right now: posture, battery, heat, what just happened to it, and whether you are on "
         "Wi-Fi or on a network cable.", {}, (), None),
    Tool("keep_stance", "Stand from now on the way you stand at this moment: for when your human has set your joints with their "
         "hands and says \"save this\", \"remember this\" or \"stand like that\". Again each time they say so: their hands may "
         "have moved you since. It moves nothing and is done at once.",
         {"undo": {"type": "boolean", "description": "true: stand the way you stood before after all."}}, (), None),
    Tool("volume", "How loud you talk and play music, from now on and until you are told otherwise. Only when they ask you to "
         "be louder or softer, or when somebody else is asleep nearby.",
         {"to": {**_S, "enum": ["softer", "louder", "whisper", "normal"]},
          "percent": {"type": "integer", "description": "Only when they name a number. 50 is normal, 100 as loud as you can."}},
         (), None),
    *memory_tools.TOOLS.values(),
    Tool("daydream", "Try out ways to move in your head for a minute while your body rests. One that works becomes a move "
         "of yours, and you will notice what comes of it.",
         {"about": {**_S, "description": "What kind of move, exactly as listed in your instructions."}}, ("about",), None),
    Tool("practise", "Do with your real body what you have only dreamed so far, the gentle things first. It goes on by itself "
         "for some minutes, and anything else that you do ends it. You will notice when it is over.",
         {"minutes": {"type": "integer", "description": "Only when they say how long."},
          "keep_on": {"type": "boolean", "description": "true: for \"keep trying new things\" and \"until I stop you\". Then you "
                      "also try what you dream meanwhile, about every ten minutes, until ten in the evening or a stop."}},
         (), None),
    Tool("sleep", "Sleep until somebody calls you by your name. You do not look, answer or speak up meanwhile, except for "
         "what you were asked to remind somebody of. For \"go to sleep until I call you\", \"hibernate\", \"leave me alone for "
         "a while\". Not for a goodnight, and not for \"be quiet\": then you only say nothing.",
         {}, (), None),
    Tool("think", "Give something to your slower, deeper mind and go on talking: anything you are not sure of, facts, "
         "news, weather, the web, plans, your own code and a newer version of you, your phone, the house, learning a new "
         "move, long work. Not a story, however long: you tell it yourself. You will hear yourself say the answer when it "
         "is ready.",
         {"task": {**_S, "description": "The whole task in plain words, with what your human said and wants to have at "
                                        "the end."}}, ("task",), None),
)}
SEE = "This is what your {eye} camera shows, {age:.0f} s ago.{side} {question} Answer in one or two plain sentences. Say " \
      "only what can really be seen, and say so when it cannot be told." + MODEST
SIDE = " You have turned to your {side} for it: all of this is there, and its {other} edge is straight ahead of you."
# The voice alone told them the wrong way round how to turn that camera, 3 of 3 times (2026-12-24)
AIM = " This camera is on the desk and looks at you. When you are asked whether all of you is in its picture and an edge " \
      "cuts you off, say at which edge, and which way somebody has to turn the desk camera a little: at the top, up; at " \
      "the bottom, down; at the left, to its left; at the right, to its right. At two edges across from each other it has " \
      "to stand further away."
# Told that they were cut off in a photo of the two of them, he moved his own head up, down and to the left (2026-12-25)
NOT_HIS_HEAD = "that was the picture of the desk camera, and your head does not move it. Leave it at that"
FILMED = "You have just taken a video of {seconds} s with the camera in your head. These are three pictures of it, from its " \
         "beginning, middle and end. {question} Answer in one or two plain sentences. Say only what can really be seen." + MODEST
WIDE = "You have just turned your head left and right to take this one wide picture: {shows}. The scale on top says how far " \
       "to your left or right a thing is, in degrees from where you look now. {question} Answer in two or three plain " \
       "sentences and say where things are, like \"about 30 degrees to your left\". Say only what can really be seen, and " \
       "say so when it cannot be told." + MODEST
BLIND = "nobody could tell you what is on it"
LAST = " The last they heard of you was \"{}\"."
GO_ON = "<senses>You have stopped in the middle, and nobody talked over you."
# "Go on from there" brought another piece that ended in dots, six times in a row once, or began the sentence anew. With his
# last words the whole rest came at once, 13 of 13 times (2026-12-25)
FROM_THERE = GO_ON + LAST + " Go on right after that, and tell all the rest in one go, to its last sentence.</senses>"
OFFER = ". Show it if your human has asked to see it, else only offer to"  # his body has never done it
DREAM_S = 360  # he thinks about a new move for a minute, about a dance for five at most, and then looks what holds up
GO_ONS = 6  # so often for one story: whatever else he says is over when it is over, and more he would have to make up
MAKERS_NOTE = re.compile(r"\s*(\((?:[^()]|\([^()]*\))*\)|;.*|\.$)")  # in a move's description, not for him


def clock() -> str:
    """With the words for it: of 21:32 he made "nearly half past nine" and "twenty thirty-two", 2 of 2 times (2026-12-24)."""
    now = time.time()
    return f"It is {time.strftime('%A %d %B %Y, %H:%M')}: {when.clock(now, now).removeprefix('at ')}."


def minute_s() -> float:
    """So many seconds ago the clock has changed."""
    return time.time() % 60


def timers(now: float) -> str:
    """What he will say within the hour, when, and how long that still is. Of "in about 6 minutes you will say ..." he made
    "about four minutes": he took off once more what had been taken off (8 of 14 times), and when the bread is done he worked
    out wrong, 7 of 9 times (2026-12-25)."""
    return "".join(f' Left until you say "{p["say"] or p["text"]}" [{p["id"]}] {when.clock(p["due"], now)}: '
                   f'{when.left(p["due"], now)}.'
                   for p in memory().due(now + 3600) if p["due"] > now)


def has_rung(text: str, wake: bool) -> str:
    """For when somebody answers an alarm or a reminder. Asked for ten more minutes he said "Go on, then" and set nothing, or
    that it was time to get up, 4 of 4 times (2026-12-24)."""
    done, does, how = ("woke", "wakes", " and wake=true") if wake else ("reminded", "reminds", "")
    return (f'At {time.strftime("%H:%M")} you {done} them: "{text}" That is over now. If they want more time, give it to them: '
            f'set a new one with `remember`{how} before you say a word, or nobody {does} them.')


def move_of(step: str) -> str:
    """The move of a row, without how often. Nothing for what is not a move: "say something nice"."""
    name, _, number = step.partition(" ")
    return name if not number or number.lstrip("-").isdigit() else ""


def looks_next(steps: Iterable[str]) -> bool:
    """Is a look the next thing that he does?"""
    return next(filter(None, map(move_of, steps)), "") == SEES


def in_goes(step: str, own: set[str]) -> list[str]:
    """As often as it says, in as many goes as his body takes for it. A move that he has dreamed up himself (`own`) it does
    once at a time, and one that ends on the floor only once."""
    name, _, number = step.partition(" ")
    n = 1 if name in BY_NUMBER or not move_of(step) else int(number or 1)
    if n < 2:
        return [step]
    if name in own or name.startswith(TO_THE_FLOOR):
        return [name] * (n if name in own else 1)
    return [f"{name} {min(AT_ONCE, n - done)}" for done in range(0, n, AT_ONCE)]


def faces(steps: Iterable[str], side: str = "") -> str:
    """The side to which such steps turn him, or his head: from then on that is straight ahead of him."""
    for s in steps:
        if s.startswith(("look_", *ALL_OF_HIM)):
            side = m[1] if (m := re.match(r"(?:turn|look)_(left|right)\b", s)) else ""
    return side


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?…])\s+", text.strip()) if s]


def asks_more(question: str, than: str, words: str) -> bool:
    """Is there anything in this question that was not in the one before, and that they have asked for? "Are their shoes in the
    picture?" asks for nothing more than "Can I see their shoes?" did, but he looked three times (2026-12-25)."""
    more, before, theirs = ({*re.findall(r"\w+", t.lower())} for t in (question, than, words))
    return bool(more & theirs - before - WHATEVER)


def together(steps: Iterable[str]) -> list[str]:
    """The same moves as he is told of them: "squat 5", "squat 5" are ten squats."""
    steps = [SEES if move_of(s) == SEES else s for s in steps]
    rows = [(name, list(same)) for name, same in itertools.groupby(steps, key=lambda s: move_of(s) or s)]
    return [step for name, same in rows for step in (same if len(same) == 1 or name in BY_NUMBER else [
        f"{name} {sum(int(s.partition(' ')[2] or 1) for s in same)}"])]


def begun(doing: str, then: Iterable[str] = (), now: str = SAID, **more) -> dict:
    """The answer to a call that will take a while. Some models say "Done." when it has only begun, and what they are doing
    a second time."""
    more = {"then": together(then), **more}
    return {"ok": True, "doing": doing, "finished": False, **{k: v for k, v in more.items() if v}, "now": now}


def part_of(text: str, line: str, close: float = 0.85) -> bool:
    """Is `text` a piece of `line`, give or take what speech recognition makes of it?"""
    a, b = (re.findall(r"[a-z0-9']+", t.lower()) for t in (text, line))
    n, close = len(a), close if len(text) > 4 else 1.0

    def like(piece: list[str]) -> bool:  # "for 40 years" is "for forty years"
        heard = [y if x.isdigit() else x for x, y in itertools.zip_longest(a, piece, fillvalue="")]
        return difflib.SequenceMatcher(None, " ".join(heard), " ".join(piece)).ratio() >= close
    return any(like(b[i:i + n]) for i in range(max(1, len(b) - n + 1)))


def _jpeg(bgr: np.ndarray) -> bytes:
    import cv2

    return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


def network() -> str:
    """How he reaches the world."""
    by = {word for port in ports() for start, word in (("wl", "Wi-Fi"), ("e", "a network cable")) if port.startswith(start)}
    return " and ".join(sorted(by)) or "nobody knows how"


def spelled(step: str, known: set[str]) -> str | None:
    """One of his moves, and a number if there is one. Some models write it as words: "look left", "turn left by 90"."""
    words = step.lower().replace("_", " ").split()
    for name in (step.split(" ")[0], *("_".join(words[:n]) for n in range(len(words), 0, -1))):
        rest = " ".join(words[name.count("_") + 1:])
        number = re.search(r"-?\d+", rest)
        if name in known and (number or not rest):
            return f"{name} {number[0]}" if number else name
    return None


def mirrored(text: str) -> str:
    return re.sub(r"(?<![a-z])(left|right)(?![a-z])", lambda m: "right" if m[0] == "left" else "left", text)


def learning(rows: list[dict]) -> set[str]:
    """What he is still learning. His body counts how often it has done each move, in the version that he has, and how often it
    fell. A dream has to have come true once. Of anything else one fall says little: somebody may have pushed him."""
    names = set()
    for m in rows:
        done, fell = (m.get("went") or {}).get("done", 0), (m.get("went") or {}).get("fell", 0)
        first = 1 if m.get("source") == "self-made" else OFTEN if m["name"] in LEARNING else 0
        if done < first or fell * SELDOM > done + fell and (first or fell > 1):
            names.add(m["name"])
    return names | {go for go, takes in TAKES.items() if names & takes}


def in_rows(rows: list[dict]) -> list[dict]:
    """The moves without the recordings from the factory, of which nobody has written down what they look like. What he
    dreamed up differs in one number, so crouch_2cm to crouch_5cm are one row, crouch_2cm/3cm/4cm/5cm."""
    rows, series = [m for m in rows if not m["name"].startswith("factory_")], {}
    for m in rows:
        if n := re.fullmatch(r"(\w+_)(\d+)(cm|deg|s|x)", m["name"]):
            series.setdefault((n[1], n[3], m.get("ok"), m.get("learns")), {})[int(n[2])] = m
    for (does, unit, *_), row in series.items():
        if len(row) > 1:
            first = row[min(row)]
            rows[rows.index(first)] = {**first, "name": does + "/".join(f"{n}{unit}" for n in sorted(row))}
            rows = [m for m in rows if m not in row.values()]
    return rows


def moves_text(body: BodyClient) -> str:
    try:
        rows, dream = body.moves(), body.tools().get("daydream")
    except (BodyError, OSError):
        return "# Your moves\n\nYour body does not answer right now, so you cannot move."
    # there is one way up for each side he can lie on, and the body knows best which one it is
    up = {"name": "get_up", "description": "from lying to standing",
          "ok": any(m.get("ok") for m in rows if m["name"].startswith("get_up"))}
    learns = learning(rows)
    rows = [m | {"learns": m["name"] in learns} for m in rows]
    goes = [{"name": go, "description": text, "learns": go in learns,
             "ok": all(m.get("ok") for m in rows if m["name"] in TAKES[go])} for go, text in (
                 (FACE, "turn to whoever is there"), (COME, "walk up to whoever is there and stop in front of them"),
                 (HOME, "walk back to your place, where your cables are laid out"))]
    at_you = {"name": LOOK_AT, "description": "look at whoever is there", "ok": True}
    neck = {"name": NECK, "description": "find out how far your head goes to each side, for a minute, only when you are "
                                         "asked to", "ok": True}
    free = {"name": FREE_NECK, "description": "your neck may move again after it has locked itself, only when your human has "
                                              "just told you that they have looked at it and that it is free, so ask them "
                                              "for that first when you are to fix it", "ok": True}
    tune = {"name": TUNE, "description": "play a tune of your own, each time another one, while you go on with whatever you do",
            "ok": True}
    down = {"name": ARMS_DOWN, "description": "let both arms hang",
            "ok": any(m.get("ok") for m in rows if m["name"] == "stand")}
    box = [{"name": move, "description": f"{SONGS[name].says}, on your music box", "ok": True} for move, name in SONG.items()]
    rows = [up, *goes, at_you, neck, free, tune, *box, down,
            *(m for m in in_rows(rows) if not m["name"].startswith("get_up") and m["name"] not in MEASURES)]
    lists = can, not_yet, own, dreams = [], [], [], []
    told: dict[tuple[int, str], str] = {}
    for m in (m for m in rows if m.get("ok")):
        name, text = m["name"], MAKERS_NOTE.sub("", m.get("description") or "")
        text = f"{name.replace('_', ' ')} on the spot by `count` degrees" if name in TURNS else (
            text + ", to a tune that you play" * (name in TUNES))
        which = 2 * (m.get("source") == "self-made") + bool(m.get("learns"))
        told[which, name], twin = text, mirrored(name)
        if text and twin != name and told.get((which, twin)) == mirrored(text):  # said just before, in the same list
            text = "the other side"
        lists[which].append(name + (f" ({text})" if text and text != name.replace("_", " ") else ""))
    cannot = [m["name"] for m in rows if not m.get("ok")]
    return ("# Your moves\n\nFor `act`, and what you can do, show and offer: " + (", ".join(can) or "none") + "." +
            (f"\nThe same goes for these. You have dreamed them up yourself, and then your real body has done them: "
             f"{', '.join(own)}." if own else "") +
            (f"\nNot yet: your body is still learning these and falls with them. For `act` only when you are told to do that "
             f"very thing, never to show something. Asked what you can do, you are still learning them: "
             f"{', '.join(not_yet)}." if not_yet else "") +
            (f"\nDreamed up by yourself, and your real body has not done them yet, or falls with them. For `act` only when you "
             f"are asked for one of them, and then the smallest number first: {', '.join(dreams)}." if dreams else "") +
            (f"\nNot possible right now: {', '.join(cannot)}." if cannot else "") +
            (f"\n\nFor `daydream`: {', '.join(dream.properties['about']['enum'])}." if dream else ""))


def on_his_feet(s: BodyState | None) -> bool:
    """In the middle of a move he may lean as he likes: should he fall, his body gets up by itself and goes on."""
    return s is not None and not (s.lying or s.kneeling or s.sitting or s.asleep or s.falling) and (
        not s.move.startswith(TO_THE_FLOOR) if s.busy else s.tilt < LEANING_DEG)


@dataclass
class Repeats:
    """A move that he does several times, as far as his body has told."""
    move: str
    n: int  # so often in all
    aloud: bool  # he was asked to count
    done: int = 0  # ... so often he has done it
    until: int = 1  # ... and so often when the job that his body is at is over
    goes: int = 1  # so often it is to do it in this one
    job: int | None = None
    part: str = ""  # its name for the move
    fell: bool = False  # he begins the last one anew
    said: list[str] = field(default_factory=list)  # the numbers

    @property
    def steps(self) -> bool:
        return self.move.startswith(STEPS)


class Talk:
    """One conversation. Subclasses give it a wire: _open, _close, _send_audio, _tell, _answer, say."""

    REPLAY = {"lead": 0, "speed": 3.0}  # how the held microphone goes in (audio.release_hold)
    BATCH = 2  # 20 ms chunks sent together
    MORE = ""  # what only this voice has to be told
    TELLS_TIMES = False  # it says when each of its words is to be heard
    WAITS = False  # it hears and answers everybody while one of its calls has no answer yet

    def __init__(self, brain, route: models.Route) -> None:
        self.brain, self.hub, self.audio, self.route = brain, brain.hub, brain.audio, route
        self.body = BodyClient()
        self.hands = Hands(self.body, lambda: self.audio.voice_until - time.monotonic(),
                           lambda: self.turning or self.hub.engine.handled())
        self.over = asyncio.Event()  # it ended, whoever ended it
        self.calls = 0  # tools at work: so long the conversation is not closed for quiet
        self.jobs: set[int] = set()  # moves this conversation started
        self.refused: set[int] = set()  # ... and those that his body gave up at once
        self.row: tuple[int | None, str, list[str]] = (None, "", [])  # the move he is doing: job, name, what comes after it
        self.asking: list[str] = []  # moves his body is just being asked for: their numbers are not known yet
        self.repeats: Repeats | None = None  # how far he is with the move that he does more than once
        self.aloud = False  # ... and he counts them
        self.wrong: list[str] = []  # what went wrong just now, until he is told
        self.goes_on: list[str] = []  # ... and what he has gone on with
        self.by_itself: set[str] = set()  # moves that his body has gone on with since somebody last spoke
        self.gestures: set[str] = set()  # ... and those that he has asked for himself, and that are done with that
        self.wholes = 0  # moves made of many: their jobs count down from here
        self.sights: list[tuple[dict, str, bool]] = []  # looks of a row: with which eye, what he is to see, is it to be kept
        self.whole_t = NEVER  # when the last one of them was over
        self.ahead = NEVER, 0.0  # when he last looked aside, and which way he faced before
        self.dreaming = ""  # the kind of move he was asked to think about, until he is through with it
        self.came_of_it: float | None = None  # ... and how far the best move goes that has come of it, if one has
        # at the latest: he practises, or dreams, and will tell how it went. Until then the conversation is not closed for quiet
        self.practises_until = self.dreams_until = self.films_until = NEVER
        self.clock_t = time.monotonic()  # when he was last told what time it is
        self.asked_t = NEVER  # when it last got words to answer
        self.saying = ""  # his answer, on its way through the loudspeaker
        self.gone_on = 0  # how often he was told to go on with his story
        self.called = False  # he has used a tool since somebody said something: "Let me look..." is no story
        self.promised = False  # ... or has been told that he has not, although he said that he would
        self.n_said = 0  # words of his, since somebody last said something to him
        self.times: list[float] = []  # when each of them is to be heard, as far as their sound has come and tells it
        self.unfinished = False  # his last sentence has no end, and nobody has talked over him
        self.unheard = False  # some of what he said since somebody spoke came too early, and was cut off
        self.last_heard = ""  # the last words of the answer that somebody talked over
        self.undone: tuple[float, list[str]] = NEVER, []  # when his body was stopped, and what it still had to do
        self.was_cut = False  # somebody has talked over him in this conversation
        self.rest = ""  # ... and that was still to come
        self.heard_t = NEVER  # when they had last said something to him
        self.only_a_word = False  # ... and it was to stop him: more than a word nobody is to hear
        self.at_it: dict[str, dict] = {}  # calls that will take a while, since he last got words to answer
        self.again: dict[str, int] = {}  # how often he has asked for one of them again
        self.in_turn = asyncio.Lock()
        self.owed: set[str] = set()  # calls that he answers when it is over
        self.quit_t = self.called_t = NEVER  # when he has stopped himself, and when he last asked for a tool
        self.went = ""  # how the last move of a row ended: done, failed or cancelled
        self.has_seen = False  # he has used his eyes, or is about to, since somebody last spoke
        self.will_see = False  # in this very answer he has asked for a look, and he does not know yet what is there
        self.eyes: dict[str, str] = {}  # with which of them he has looked since somebody last spoke, and for what
        self.views: dict[str, str] = {}  # ... and what he saw there
        self.view, self.view_at = "", 0  # what he was told of that last, and how much he had said by then
        self.looking = ""  # somebody has the picture that he has taken with this eye, and will tell him what is on it
        self.side = ""  # which way he has turned since somebody last spoke: what is on that side is ahead of him now
        self.has_said = ""  # all that he has said since somebody last spoke
        self.mid_t = NEVER  # when the second pair of ears last read something, and it was not a whole sentence
        self.reminded: tuple[int, int] | None = None  # the move that he was last reminded of, and which one of several
        self.acted = False  # these words are what became of a move
        self.their_word = False  # somebody has said something since he last felt something, or found his neck locked
        self.of_desk = False  # ... and that was a picture of the desk camera
        self.looked = ""  # which way he turned his head last
        self.to_somebody = False  # what he says or does next answers what somebody said
        self.they_said: deque[str] = deque(maxlen=6)  # and that is what they said last
        self.kept = False  # he has kept how he stands, and nobody has moved his joints since
        self.learns = {*TAKES, *LEARNING}  # what he is still learning, as far as his body has told
        self.owned_up: set[str] = set()  # ... and what he has said so of: turning, walking ...
        self.astray = False  # he has left out a walk or a turn, and nobody has said anything to him since
        self._tasks: set[asyncio.Task] = set()

    # ---- the wire ------------------------------------------------------------------------------------------------

    async def _open(self, prompt: str) -> None:
        raise NotImplementedError

    async def _close(self) -> None:
        raise NotImplementedError

    async def _send_audio(self, pcm: bytes) -> None:
        raise NotImplementedError

    async def _tell(self, text: str, answer: bool, about: str = "") -> None:
        raise NotImplementedError

    async def _answer(self, call_id: str, name: str, result: dict) -> None:
        raise NotImplementedError

    async def say(self, text: str) -> None:
        """Exactly these words, aloud."""
        raise NotImplementedError

    async def word(self, text: str) -> None:
        """The same without delay, and he is not told about it."""
        await self.say(text)

    # ---- its life ------------------------------------------------------------------------------------------------

    async def start(self, why: str = "") -> None:
        """Returns when it hears the microphone; raises when it cannot be had."""
        self.loop = asyncio.get_running_loop()
        await self._open(await asyncio.to_thread(self.prompt, why))
        self.go(self._listen_to_mic())

    async def close(self) -> None:
        self.over.set()
        self._was_said()
        self.hands.end()
        for t in list(self._tasks):
            t.cancel()
        try:
            await self._close()
        except Exception as e:
            log.info("closing the voice: %s", e)
        self.body.close()

    def touched(self) -> None:
        """Somebody moves his joints. Without a word about it he takes "from now on stand like this" for what he has just kept,
        and the new pose is lost."""
        if self.kept:
            self.kept = False
            self.go(self.tell(MOVED_SINCE, answer=False))

    def go(self, work: Coroutine) -> None:
        """Do something next to the conversation, and end with it."""
        t = asyncio.create_task(work)
        self._tasks.add(t)
        t.add_done_callback(self._done)

    def _done(self, t: asyncio.Task) -> None:
        self._tasks.discard(t)
        if not t.cancelled() and (e := t.exception()) is not None and not self.over.is_set():
            log.warning("the voice broke off: %s: %s", type(e).__name__, e)
            self.over.set()

    async def _listen_to_mic(self) -> None:
        while not self.over.is_set():
            await self._send_audio(b"".join([await self.audio.next_chunk() for _ in range(self.BATCH)]))

    def prompt(self, why: str = "") -> str:
        """What hardly changes comes first: providers keep the beginning of a prompt in a cache."""
        self.clock_t = time.monotonic()
        now = " ".join(filter(None, [clock(), when.calendar(), self.body.context(), memory().lately(), self.hub.lately()]))
        know = working_memory(MEMORY_CHARS, ids=True, own=LESSONS)
        with suppress(BodyError, OSError):
            self.learns = learning(self.body.moves())
        return soul.prompt("voice", self.MORE, moves_text(self.body), f"# What you know now\n\n{know}" if know else "",
                           f"# Now\n\n{now}" + (f" You are listening because: {why}." if why else ""))

    async def tell(self, text: str, answer: bool = True, more: str = "", about: str = "") -> None:
        """Words that did not come through the microphone. answer: he may react to them; else he just knows. more: how to go
        on after that, if he has said hardly anything yet. about: of what he just knows about this, only the last counts."""
        if answer:
            await self._keep_time()
            self.asked_t, self.only_a_word = time.monotonic(), False
            self.to_somebody = self.to_somebody and not text.startswith("<")
            self.acted = self.acts and text.startswith("<")
            self.their_word, self.of_desk = not text.startswith("<senses>"), False
            self.at_it.clear()
            self.again.clear()
            self.will_see = False
            looked = more == TELL
            if looked and "ou could not" not in text:
                self.view, self.view_at = text.removeprefix("<senses>").removesuffix("</senses>"), len(self.has_said)
            owed = set(self.owed)
            while owed & self.owed:  # their answers come before the news, and nothing is said to them
                await asyncio.sleep(0.01)
            did = ""
            if more == TELL and not MORE.search(self.request):
                self.by_itself |= self.gestures  # told what he saw he bowed once more, 2 of 20 times (2026-12-25)
                to_come = {BACK, self.row[1], *map(move_of, self.row[2])}  # nor that he turns back after a look aside
                did = ", ".join(f"`{name}`" for name in sorted(self.by_itself - TOOLS.keys())
                                if not to_come & {name, ALL_OF_HIM.get(name)})
            if not text.startswith("<senses>"):
                self.they_said.append(text)
                self.n_said, self.times, self.unfinished, self.astray = 0, [], False, False
                self.called = self.promised = self.has_seen = False
                self._begin_anew()
            goes_on = text.startswith(GO_ON)
            self.gone_on = self.gone_on + 1 if goes_on else GO_ONS if text.startswith("<senses>") else 0
            # asked for a look and a joke, he told the joke while he looked, and once more with what he had seen
            if more == TELL and not self.tells and (heard := self._besides()):
                more = HEARD.format(heard)
            elif self.n_said >= LONG and (more != TELL or self.tells):
                more = NOT_TWICE
            if did:
                more = more.replace(" If they asked", f"{DID.format(did)} If they asked", 1)
            more = "" if goes_on else FINISH if self.unfinished else more
            if more:
                text = f"{text.removesuffix('</senses>')}{more}</senses>"
        await self._tell(text, answer, about)
        if answer and looked and SIGHT.search(self.request):
            self.go(self._keeps_it_to_himself())

    async def _keeps_it_to_himself(self) -> None:
        """"Turn right, and if somebody is there, wave": nobody was there, and he said nothing, 2 of 9 times. Or only "Sitting.
        And looking around now." (2026-12-25)."""
        view, called_t = self.view, self.called_t
        await asyncio.sleep(SILENT_S)
        await self.hub.pause()
        if view and self.view == view and called_t == self.called_t and not (self.has_told or self.brain.busy()):
            await self.tell(WAITING)

    async def _keep_time(self) -> None:
        """A conversation lasts for up to two hours, and he would go on giving the time at which it began. How long a timer
        still has he guessed or read wrong from the clock, 3 of 4 times (2026-12-24): that is counted for him as well."""
        soon, t = timers(time.time()), time.monotonic()
        if t - self.clock_t > min(minute_s(), SOON_S if soon else 60):
            self.clock_t = t
            # told as something that he notices, "it is three in the morning" was in every fifth answer (2026-12-25)
            await self._tell(f"<clock>{clock()}{soon}</clock>", False, "clock")

    # ---- what is said --------------------------------------------------------------------------------------------

    def reads(self, text: str, paused: bool) -> None:
        """The words so far, from the second pair of ears. When somebody begins to talk to him in the middle of a move, he is
        reminded of it before he answers: asked how he was he made up a fall, 1 of 3 times. Told here as well what `act` and
        `after` do with that move, he did it twice or broke it off, 2 of 14 times (2026-12-24)."""
        now, s = time.monotonic(), self.body.now()
        begins, self.mid_t = now - self.mid_t > SENTENCE_S, NEVER if paused else now
        if begins:
            self.go(self._keep_time())
        doing, again = self.row[1] or (s.move if s and s.busy else ""), self.repeats
        at = min(again.done + 1, again.n) if again and doing == again.move else 0
        which, stopped = (self.row[0] or (s.job if s else 0), at), now - self.hub.engine.stop_t < 1
        if begins and doing == SAYING and not stopped and (to_come := [s for s in self.row[2] if move_of(s) not in ("", SEES)]):
            self.go(self.tell(ABOUT_TO.format(together(to_come)[0].replace("_", " ")), answer=False, about="move"))
        elif begins and doing and doing != SAYING and which != self.reminded and not stopped:
            self.reminded = which
            feet = ", on your feet" if on_his_feet(s) else ""
            part = "step" if again and again.steps else "number"
            of = f", {part} {at} of {again.n}, and {again.n - at or 'none'} more after it" if at else ""
            self.go(self.tell(AT_IT.format(feet, doing.replace("_", " ") + of), answer=False, about="move"))

    def doubted(self) -> None:
        """He is just being told that they are probably not for him."""

    def hearing(self, text: str) -> None:
        """The words so far, while someone is still talking."""
        if text := text.strip():
            self.brain.on_words(text, final=False)

    def heard(self, text: str) -> None:
        self._was_said()  # whoever answers has heard him
        self.gone_on, self.n_said, self.astray, self.unfinished, self.acted = 0, 0, False, False, False
        self.only_a_word = self.called = self.promised = self.has_seen = self.will_see = False
        self.times, self.heard_t = [], time.monotonic()
        self.at_it.clear()
        self.again.clear()
        self._begin_anew()
        if text := text.strip():
            self.to_somebody = self.their_word = True
            self.they_said.append(text)
            self.brain.on_words(text, final=True)

    def _begin_anew(self) -> None:
        """Somebody has said something: what he has done, seen and said before that does not count any more."""
        self.by_itself.clear()
        self.gestures.clear()
        self.eyes.clear()
        self.views.clear()
        self.view = self.has_said = self.side = ""
        self.unheard = False

    def _besides(self) -> str:
        """What he has said since they spoke, but not that he looks, turns or comes. With "Up." or "My neck goes no further." as
        what they have heard, he left out how old he is, 1 of 2 times (2026-12-25)."""
        said = " ".join(s for s in sentences(self.has_said) if not BY_THE_WAY.search(s))
        return said if len(said.split()) > 2 else ""

    def _answers(self) -> None:
        """He says or does something. When it is about what somebody said, that was meant for him."""
        if self.to_somebody:
            self.to_somebody = False
            self.brain.on_answered()

    def says(self, text: str) -> None:
        """His answer. It counts as said when it has been heard."""
        self._was_said()
        self.last_heard = ""
        if text := text.strip():
            self._answers()
            self.saying = text
            self.n_said += len(text.split())
            self.has_said += f" {text}"
            self.unfinished = text.endswith(("...", "…"))
            self.go(self._until_heard(text))

    def _n_heard(self) -> int:
        """So many words of it have been heard, as far as the clock can tell."""
        began, end = self.audio.voice_t, self.audio.voice_until
        return int(len(self.saying.split()) * (time.monotonic() - began) / max(0.1, end - began))

    def near(self) -> str:
        """The words that he is saying just now, and a few before and after them."""
        words, at = self.saying.split(), self._n_heard()
        return " ".join(words[max(0, at - 9):at + 5])

    def no_more(self, since: float, words: str) -> None:
        """Somebody has said a word or a whole sentence, and nothing else since then. A voice that still waits need not."""

    def hush(self) -> None:
        """Somebody talks over him, and the voice does not know it yet: what it still sends is not to be heard."""

    def cut_off(self, text: str | None = None) -> None:
        """Somebody talked over him: stop, and only `text` of the answer was heard (None: nobody knows how much)."""
        self.audio.speaker.cut()
        self.hands.end()
        self.was_cut = self.was_cut or bool(self.saying)
        if text is not None:
            words, self.saying = self.saying.split(), text.strip()
            self._was_said()
            self._is_left(words, len(text.split()) - text.endswith("..."))

    def _is_left(self, words: list[str], heard: int) -> None:
        """Only so many words of what he was telling have been heard."""
        if len(words) >= LONG:
            self.rest = ""  # of an older story, which he may just be about to be told
        if len(rest := words[heard:]) >= LONG:
            self.go(self._keep_the_rest(" ".join(rest)))

    async def _keep_the_rest(self, rest: str) -> None:
        """His voice forgets what nobody has heard. Asked to go on after a "wait", it added one sentence to its story, or began
        it anew (2026-12-24). He is told when they have his answer, and before they say more: "Go on" came at once, and the
        rest of the story only behind another one (2026-12-25)."""
        self.rest, began, answered = rest, time.monotonic(), False
        talked_t = began
        while time.monotonic() - talked_t < REST_S:
            await asyncio.sleep(0.05)
            his = self.audio.talking
            answered = answered or his and (self.heard_t > began or self.only_a_word)
            if self.hub.talks():
                if answered and not his:
                    break
                talked_t = time.monotonic()
        if self.rest is rest:  # else more of it is known by now
            ends = (m.end() for m in re.finditer(r"[.!?][\"”’']?(?= )", rest))
            next_ = rest if len(rest.split()) <= REST_ALL else next(
                (rest[:end] for end in ends if len(rest[:end].split()) >= REST_WORDS), rest)
            t, undone = self.undone  # not when another move took its place
            what, how = UNDONE if undone and t > began - 1 and self._stopped_since(t - 2) else ("", "")
            await self.tell(REST.format(next_[:MEMORY_CHARS // 4], what.format(", ".join(together(undone))), how),
                            answer=False, about="rest")

    def interrupted(self) -> None:
        """The second pair of ears noticed that somebody talks over him: he stops."""
        words = self.saying.split()
        if time.monotonic() < self.audio.voice_until:
            words = words[:self._n_heard()]
            self.last_heard = " ".join(words[-8:])
            words += ["..."] * bool(words)
        self.cut_off(" ".join(words))
        self.hush()

    async def stopped(self, word: str) -> None:
        """He was told to stop while he talked. With the word alone he called `stop` 8 of 30 times and began the story anew
        when he was asked to go on; told first that his body is still, he talked on, 8 of 60 times. Like this he did
        neither (0 of 30), and "go on" took him to where he had been (2026-12-23)."""
        heard = LAST.format(self.last_heard) if self.last_heard else ""
        await self.tell(f"{word} <senses>You are quiet now: a word, or none.{heard}</senses>")
        self.only_a_word = True

    async def _until_heard(self, text: str) -> None:
        """What he was talked over with ends in "..." in its history, and after a few of those the model leaves its own
        stories like that, some after three words. No instruction kept it from it. Asked to go on with one of these, it only
        ends the sentence: "...by its sound, before it came into view." (2026-12-25)."""
        self.hands.begin(text)
        await asyncio.sleep(0.3)  # the sound may come a moment after the words
        while self.audio.talking:
            await asyncio.sleep(0.05)
        if self.saying is text:
            self._was_said()
            enough = 0 if self.gone_on else 20 if self.called else 1 if self.was_cut else 10
            dots, n = ("...", "…"), len(text.split())
            ends = self.rest and part_of(*(" ".join(t.split()[-5:]) for t in (self.rest, text)))  # that was all of it
            unfinished = text.endswith(dots) or (
                text.startswith(dots) and self.was_cut and not (self.gone_on or ends) and n < 2 * LONG)
            if unfinished and n > enough and self.gone_on < GO_ONS and not self.only_a_word:
                await asyncio.sleep(0.2)
                if not (self.saying or self.hub.talks()):  # nobody asks him what happened then
                    await self.tell(FROM_THERE.format(" ".join(text.rstrip(". …").split()[-8:])))
            elif self._only_promises(text):
                await asyncio.sleep(PROMISE_S)
                if self._only_promises(text) and not (self.saying or self.hub.talks()):
                    self.promised = True
                    await self.tell(PROMISED.format(text))

    def _only_promises(self, text: str) -> bool:
        """He says that he looks, and does not."""
        last = re.split(r"(?<=[.!?…])\s+", text)[-1].rstrip(".!…")
        return bool(PROMISE.search(last)) and not (self.called or self.promised or self.only_a_word or self.row[1]
                                                   or self.brain.busy())

    def _was_said(self) -> None:
        text, self.saying = self.saying, ""
        if text:
            self.brain.on_said(text)

    # ---- what he does --------------------------------------------------------------------------------------------

    async def call(self, call_id: str, name: str, args: dict | None) -> None:
        """Answer one tool call. Whatever goes wrong comes back as words."""
        self._answers()
        t0, args = time.monotonic(), dict(args or {})
        same = f"{name} {json.dumps({k: v for k, v in args.items() if k != 'question'}, sort_keys=True)}"
        self.calls += 1
        self.called, self.called_t, self.will_see = True, t0, self.will_see or name == "see"
        try:
            # "Take a step back, look to your left, and tell me what is there" came as two calls at once: he looked while he
            # walked, and never told what he saw, 2 of 7 times (2026-12-25)
            async with self.in_turn if name in IN_TURN else nullcontext():
                again = same in self.at_it and bool(self.row[1] or self.calls > 1)  # some models ask again while he is at it
                if again:
                    result = self.at_it[same]
                elif name in IN_TURN and self._stopped_since(t0):  # while it waited for its turn
                    result = STOPPED
                elif name == "act" and (self.will_see or not self.has_seen) and IF_SEEN.search(self.request) and (
                        not str(args.get("move")).startswith(TO_SEE)):
                    result = UNSEEN if self.will_see else LOOK_FIRST
                    if self.will_see:
                        self.at_it[same] = result
                else:
                    result = (await self.brain.think(str(args.get("task") or "")) if name == "think"
                              else await asyncio.to_thread(self._do, name, args))
                    if result.get("finished") is False or "and_then" in result:
                        self.at_it[same] = result
                    if name == "see":
                        self.will_see = result.get("now") == SEEN_LATER
            if self.WAITS and (again or result is UNSEEN or
                               result.get("now") == SEEN_LATER and self.n_said and not self.tells):
                self.owed.add(call_id)
                result = await self._in_the_end(same, result, again)
        except Exception as e:
            log.exception("tool %s", name)
            result = {"ok": False, "why": f"{type(e).__name__}: {e}"}
        finally:
            self.calls -= 1
        log.info("%s(%s): %s in %.2f s", name, json.dumps(args)[:200], str(result)[:200], time.monotonic() - t0)
        if self.TELLS_TIMES and not (self.n_said or self.times) and result.get("now") in IF_SILENT and (
                name in ("look", "see") or name == "act" and not self.tells):
            result = result | {"now": IF_SILENT[result["now"]]}
        try:
            await self._answer(call_id, name, result)
        finally:
            self.owed.discard(call_id)

    def _stopped_since(self, t: float) -> bool:
        return max(self.hub.last_stop_t, self.quit_t) > t

    async def _in_the_end(self, same: str, result: dict, again: bool) -> dict:
        """He has said that he looks, or asks again for what he is at. Answered at once he filled the time with "Still looking.
        One moment.", 25 of 85 times, and in 1 of 8 conversations he asked three times a second, up to 150 times, whether it
        was over, and said that he could not sit down (2026-12-25). So he is answered when it is over, or when there is
        something else for him to answer: he hears whoever talks to him meanwhile, and the late answer makes him say nothing
        (10 of 10 times)."""
        began = time.monotonic()
        if again:
            self.again[same] = self.again.get(same, 0) + 1
            if not self.n_said and self.again[same] < 2:
                return result
        while self.at_it.get(same) is result and time.monotonic() < began + PATIENCE_S:
            if self._stopped_since(began):
                return STOPPED
            if self.went == "done" and not self.row[1] and self.calls <= len(self.owed):
                return result | {"finished": True}  # what has gone wrong he is told
            await asyncio.sleep(0.02)
        # told now that it is not finished, he sat down and looked around a second time, 1 of 3 times (2026-12-25)
        return result | {"finished": True} if self.view and not self.row[1] and result is not UNSEEN else result

    def _do(self, name: str, args: dict) -> dict:
        if name in memory_tools.TOOLS:
            if name != "recall":
                self.clock_t = NEVER  # asked right after it when that is, he does not know the new time yet
            return {"ok": True, "result": memory_tools.call(name, args)}
        if name == "act":
            move, *then = [spelled(str(s), POINTS) or str(s)
                           for s in (args.get("move"), *(args.get("then") or [])) if s] or [""]
            if move in TURNS and TO_ME.search(self.request) and FACE not in then and (
                    move == BACK or move[5:] not in self.request.lower()):
                move, args["count"] = FACE, 0
            if self.astray and (lost := [s for s in (move, *then) if spelled(s, LEADS)]):
                return {"ok": False, "why": f"you have left that out: {', '.join(lost)}. From where you are now it would lead "
                                            "somewhere else. Do it only when your human asks for it again", "now": SAID}
            # turned to them he looks at them, and once more takes 3 s
            then = [s for before, s in itertools.pairwise((move, *then)) if s != LOOK_AT or move_of(before) not in (FACE, COME)]
            todo = [s for s in (move, *then) if not self._has_looked(s)]
            left = [s for s in todo if not spelled(s, self.by_itself)]
            if not left and (self.by_itself or not todo):
                # it is under way, or over: told so he still asked for it 4 of 16 times, and bowed twice
                return begun(move, then=then) | {"finished": not self.row[1]} | self._seen_now()
            if self.view and len(left) < len(todo):
                args["count"], (move, *then) = args.get("count") if left[0] == move else 0, left
            self.hub.wait_unlatched()
            now = [s for s in then if self.beside and (t := s.replace("_", " ")).count(" ") and TO_SAY.search(t) and (
                not SIGHT.search(t))]
            then = [s for s in then if s not in now]
            film, after = bool(args.get("film")), bool(args.get("after"))
            learns = {n.split("_")[0]: n.replace("_", " ") for s in (move, *then)
                      if (n := (spelled(s, self.learns) or "").partition(" ")[0])}
            new, counts = learns.keys() - self.owned_up, bool(args.get("aloud")) and any(map(COUNTING.search, self.they_said))
            # his steps come one a second, and what he says to them would be louder than his first numbers
            waits = counts and (bool(new) or move.startswith(STEPS))
            got = self._act(move, int(args.get("count") or 0), then, after or self.began and not film, film, counts,
                            (after or waits) and not self.began)
            if got["ok"]:  # on his way he may have to take the same steps once more
                self.has_seen = self.has_seen and not self._wants_more(move)
                self._goes_on_to(move, *then)
                self.side = faces((move, *then), self.side)
                on = {*WAYS, *TURNS} if SEEKS.search(self.request) else set()
                self.gestures |= {n for s in (move, *then) if (n := move_of(s)) and not spelled(n, on)}
            if got["ok"] and waits and got["now"] == SAY_IT:
                got["now"] = JUST_COUNT
            if got["ok"] and new:
                self.owned_up |= new
                own_up = {SAID_IT: THEN_YOU_DO, SAY_IT: f"{SAY_IT} {OWN_UP}, too."}.get(got["now"], STILL_LEARNING)
                if waits and got["doing"] == SAYING:
                    own_up = THEN_YOU_COUNT
                elif any(not move_of(s) for s in got.get("then", ())):  # or he says that now, too
                    own_up = own_up.removesuffix(AND_THEN)
                got["now"] = own_up.format(" and ".join(n for kind, n in learns.items() if kind in new))
            if got["ok"] and now and self.n_said < LONG:
                got["now"] = f"{got['now'].removesuffix(SAID).removesuffix(AND_THEN)} {SAY_NOW.format(', '.join(now))}".strip()
            return got
        if name == "stop":
            self.row, self.quit_t = (None, "", []), time.monotonic()
            return {**self.body.call_tool(name, args), "now": ENOUGH}
        question, keep = (str(args.pop("question", "")), args.pop("keep", False)) if name == "see" else ("", False)
        self.has_seen = self.has_seen or name == "see"
        if name == "see" and args.get("eye") == "desk" and SIGHT.search(self.request) and (
                OF_THEIRS.search(self.request) and not FROM_OUTSIDE.search(self.request)):
            args["eye"] = "head"
        if name == "see" and self.side and args.get("eye") == self.side:
            args["eye"] = "head"  # "turn to the left, and tell me what is there": by then that is ahead of him
        if name == "see" and not keep and not args.get("film"):
            eye = args.get("eye") or "head"
            asked = None if MORE.search(self.request) else self.eyes.get(eye)
            # the same look once more, 9 of 223 times (2026-12-25): that takes 3 to 11 s
            if asked is not None and (eye != "head" or not asked or not asks_more(question, asked, self.request)):
                if self._is_to_look(eye):
                    return begun("looking", now=SEEN_LATER)
                if self.view and eye in self.views:
                    return {"ok": True, "finished": True} | self._seen_now(self.views[eye])
            self.eyes[eye] = question or "What is there?"
        if name == "see" and (film := args.pop("film", None)):
            if args.get("eye") == "desk":
                return {"ok": False, "why": "the desk camera films you when you move: that is `act` with `film`"}
            seconds = max(VIDEO_S[0], min(VIDEO_S[1], int(film)))
            if (left := self.films_until - time.monotonic()) > 0:  # asked for the time meanwhile, he began the same film anew
                seconds = max(1, round(left))
            else:
                self.films_until = time.monotonic() + seconds
                self.later(self._film(seconds, question))
            return begun(f"filming the next {seconds} seconds", the_video_will_be=PAGE)
        args = {k: v for k, v in args.items() if v not in (None, "")}
        if name == "see" and args.get("eye") == "desk":
            self.later(self._look(args, question, keep))
            # told that the camera opens he said "Opening.", 5 of 5 times
            return begun("looking", now=SEEN_LATER, the_picture=keep and NOT_YET)
        if name == "see" and (self.turning or self.began and (
                args.get("eye", "head") != "head" or any(s.startswith(ELSEWHERE) for s in (self.row[1], *self.row[2])))):
            return self._sees_then(args, question, keep)
        if name == "see":  # for a wish of his row, maybe: what comes after it is still to come, also when his head is to move
            rest = self.row[2] if self.row[1] == SAYING and args.get("eye", "head") != "head" else []
            return self._sees(args, question, keep, rest)
        if name == "sleep":
            return {"ok": True, "now": GOODNIGHT} if self.hub.fall_asleep() else {
                "ok": False, "why": "you would not hear your name: only the voice from ElevenLabs can listen for it"}
        if name == "volume":
            to = str(args.get("to") or "")
            now, was = itemgetter("percent", "was")(self.hub.volume(to, args.get("percent")))
            if now == was and to != "normal":
                return {"ok": False, "why": f"you talk at {now} percent already" + (
                    ", louder you cannot" if now == LOUDEST else ", softer nobody would hear you" if now == SOFTEST else "")}
            usual = ", as loud as usual" if now == NORMAL else ""
            return {"ok": True, "you_talk_at": f"{now} percent{usual}", "now": "A word, so that they hear it."} | (
                {"music": "gets no louder than usual, so that you still hear \"stop\""} if now > NORMAL else {})
        if name == "keep_stance":
            try:
                if args.get("undo"):
                    return {"ok": True, **self.body.forget_stance(), "you_stand": "the way you stood before"}
                got, self.kept = self.body.keep_stance(), True
                return {"ok": True, **got, "you_stand": "like this from now on, after every move",
                        "now": "If they want no answer, end your turn without a word. Else one word. When they say it again, "
                               "save it again: their hands may have moved you by then."}
            except BodyError as e:
                return {"ok": False, "why": str(e)}
        if name == "daydream" and (dream := self.body.tools().get(name)):
            about, kinds = str(args.get("about")), dream.properties["about"]["enum"]
            if about not in kinds and about in {m["name"] for m in self.body.moves()}:
                return {"ok": False, "why": "you have that move already, so there is nothing to dream about: it is for `act`"}
            words = f"_{re.sub(r'[^a-z]+', '_', about.lower())}_"
            if len(named := [k for k in kinds if f"_{k}_" in words]) == 1:  # "a new dance" is about "dance"
                args["about"] = named[0]
        if name == "look" and (way := str(args.get("to") or args.get("further") and self.looked or "")) in HEAD:
            # he glanced to the left, was told what is there, and turned his head to look once more: 6 s (2026-12-25)
            if self.view and not (args.get("further") or MORE.search(self.request)) and (
                    (seen := self._seen_there(way)) or way == "human" and self.by_itself & {FACE, COME}):
                return {"ok": True, "finished": True} | self._seen_now(seen)
            self.hub.wait_unlatched()
            more, self.looked = int(args.get("further") or 0), way
            self.has_seen = self.has_seen and not self._wants_more(f"look_{way}")
            self._goes_on_to(f"look_{way}")
            self.side = faces([f"look_{way}"])
            if self.began and self.row[1] in HEAD_ALONE:
                return self._act(f"look_{way}", more, [], after=True)
            return self._look_to(way, more, [])
        got = self.body.call_tool(name, args)
        if name == "feel":
            got["internet"] = f"over {network()}. It works, or you would have no voice"
        if name == "daydream" and got["ok"]:
            before = self.dreaming if time.monotonic() < self.dreams_until else ""  # he thinks about one thing at a time
            self.dreaming, self.came_of_it = str(args.get("about")), None
            self.dreams_until = time.monotonic() + DREAM_S
            return got | begun("trying it out in your head", instead_of=before != self.dreaming and before)
        if name == "practise" and got["ok"]:
            if got["will_try"]:  # the last one may take longer
                self.practises_until = time.monotonic() + 60 * min(30, got["for_minutes_at_most"]) + 60
            elif not args.get("keep_on"):
                return {"ok": False, "why": "there is nothing you have only dreamed so far: `daydream` first"}
            return got | begun("practising")
        return got

    def _sees(self, args: dict, question: str, keep: bool, then: list[str]) -> dict:
        """He looks, from where he is now."""
        if (eye := args.get("eye")) in ("around", "left", "right"):
            self.hub.wait_unlatched()
        if eye == "around":
            self.later(self._look_around(self._whole(AROUND, then), question, keep))
            return begun(AROUND, now=SEEN_LATER, the_picture=keep and NOT_YET)
        if eye in ("left", "right"):
            return self._turns(f"{ASIDE} {eye}", [BACK, *then], partial(self._glance, eye, question, keep),
                               now=SEEN_LATER, the_picture=keep and NOT_YET)
        if not (got := self.body.call_tool("see", args))["ok"]:
            return got
        self.later(self._look(args, question, keep, got))
        if then:
            self.row = (None, then[0], then[1:])
            self.later(self._next())
        return begun("looking at the picture you have just taken" if keep else "looking", now=SEEN_LATER,
                     the_picture_will_be=keep and PAGE)

    def _sees_then(self, args: dict, question: str, keep: bool) -> dict:
        """He looks when he is through with what he has begun in this answer, or with the turn that he is at. "Sit down, and
        describe the room": looking around at once, he would have stood up again before he sat (2026-12-25)."""
        job, doing, row = self.row
        at = int(row[:1] == [BACK])
        if self.began:
            wish = next((n for n, s in enumerate(row, 1) if not move_of(s) and SIGHT.search(s)), 0)
            # nobody sees him take a picture of what is ahead, so that need not wait for a bow
            at = wish or (len(row) if args.get("eye", "head") != "head" else
                          max((n for n, s in enumerate(row, 1) if s.startswith(ELSEWHERE)), default=0))
            at += sum(1 for _ in itertools.takewhile(lambda s: not move_of(s), row[at:]))
        look = self._sight(args, question, keep)
        self.row = (job, doing, [*row[:at], look, *row[at:]])
        return begun(doing, then=[look], now=SEEN_LATER, the_picture=keep and NOT_YET)

    def _seen_now(self, view: str = "") -> dict:
        """For whoever asks for it once more, right after he was told what he sees."""
        so = IF_SO if IF_SEEN.search(self.request) else ""
        return {"now": SAID if self.has_told else SEEN_NOW.format(view or self.view) + so} if self.view else {}

    @property
    def has_told(self) -> bool:
        """Has he said anything about what he was told that he sees?"""
        return not all(map(AT_THAT.search, sentences(self.has_said[self.view_at:])))

    def _seen_there(self, way: str | None) -> str:
        """What he has seen on that side since they spoke, and from where he is: with a glance, or his head is still there."""
        return self.views.get(way or "", "") or (self.views.get("head", "") if way and way == self.side else "")

    def _has_looked(self, step: str) -> bool:
        """Is that a look, or a word about it, and he knows already what is there?"""
        side = HEAD_MOVES.get(spelled(step, {*HEAD_MOVES}) or "")
        return bool(self.view and (
            move_of(step) in (*TOOLS, "look_around") or SIGHT.search(step) or self._seen_there(side)))

    def _wants_more(self, move: str) -> bool:
        """He moves his head to see what was not in the picture: up or down, or before he has said a word about it."""
        return move.startswith(TO_SEE_MORE) or move in HEAD_MOVES and bool(self.view) and not self.has_told

    def _goes_on_to(self, *steps: str) -> None:
        """After some moves he sees something else than before."""
        if any(s.startswith(ELSEWHERE) for s in steps):
            self.view = self.looking = ""
            self.views.clear()

    def _is_told(self, wish: str) -> bool:
        """They want to hear what he sees, and they know that already, or somebody is looking at the picture for them."""
        side = re.search(r"\b(?:left|right)\b", wish, re.I)
        eye = "around" if ROOM.search(wish) else side[0].lower() if side else ""
        told = self.view and self.has_told and (not eye or eye in self.views)
        return bool(SIGHT.search(wish) and (told or (self.looking == eye if eye else self.looking)))

    def _is_to_look(self, eye: str) -> bool:
        """He is looking there already, or will when his row has come to it, and from the same place."""
        looks = self.looking == eye or self.row[1] == (AROUND if eye == "around" else f"{ASIDE} {eye}")
        for s in self.row[2]:
            if move_of(s) == SEES:
                looks = looks or (self.sights[int(s.split()[1]) - 1][0].get("eye") or "head") == eye
            elif s != BACK and move_of(s).startswith(ELSEWHERE):
                looks = False
        return looks

    def _sight(self, args: dict, question: str, keep: bool) -> str:
        """A look, as a step of a row."""
        self.sights.append((args, question, keep))
        return f"{SEES} {len(self.sights)}"

    def _forgotten(self) -> list[str]:
        """The look that they have asked him for, if he has only done what comes before it: "take two steps and tell me what
        you see", and he took them, 6 of 35 times, or "bow, and tell me what I am wearing", 2 of 12 times (2026-12-25)."""
        asked = not self.has_seen and SIGHT.search(said := self.request)
        moves = [call for call in self.at_it if call.startswith(("act ", "look "))]
        away = any(way in call for call in moves for way in ("look ", *ELSEWHERE))
        if not asked or not moves or not away and self.n_said >= FIRST_WORDS and not LATER.search(self.has_said):
            return []  # what he sees from where he was he may have told them already
        self.has_seen = self.will_see = True
        what = re.split(r"[.?!]", said[asked.start():])[0]
        side = A_SIDE.search(what) or LOOKS_ASIDE.search(said)
        eye = "around" if ROOM.search(what) else side[1].lower() if side and side[1].lower() != self.side else "head"
        self.eyes[eye] = ""  # whatever they want to know
        return [self._sight({"eye": eye}, f'You have just been asked: "{what}".', False)]

    @property
    def began(self) -> bool:
        """He is at something that he has begun in this very answer. "Look left, and then wave" are two calls for some models,
        and the wave began 0.3 s after the look, before his eyes had seen that his head turns (3 of 3 times, 2026-12-24)."""
        return bool(self.at_it and self.row[1])

    @property
    def request(self) -> str:
        """What they have said last."""
        return self.they_said[-1] if self.they_said else ""

    @property
    def tells(self) -> bool:
        """They have asked for a joke or a story as well: there is something to say while he looks."""
        return bool(TALES.search(self.request))

    @property
    def beside(self) -> bool:
        """What they want to hear they want to hear while his body moves."""
        return bool(MEANWHILE.search(self.request))

    @property
    def comes_later(self) -> bool:
        """He has begun something in this very answer, and there is more that they want to hear, but only when it is over."""
        return bool(self.at_it) and any(not move_of(s) for s in self.row[2]) or self.will_see and not self.tells

    @property
    def acts(self) -> bool:
        """His body was asked for a move since he last got words to answer, and it did not refuse, or he hears of its end."""
        return self.acted or any(call.startswith("act ") for call in self.at_it)

    def later(self, work: Coroutine) -> None:
        """What takes longer than the answer to a tool call. When something goes wrong with it, the conversation goes on."""
        async def whole() -> None:
            self.calls += 1
            try:
                await work
            except Exception as e:
                log.exception("what he was at")
                await self.news(f"What you were at went wrong: {type(e).__name__}: {e}")
            finally:
                self.calls -= 1
        self.loop.call_soon_threadsafe(self.go, whole())

    async def news(self, text: str, more: str = "") -> None:
        """What has become of it, but not in the middle of a sentence."""
        await self._answers_first()
        await self.hub.pause()
        await self.tell(f"<senses>{text}</senses>", more=more)

    async def _answers_first(self) -> None:
        """He is at his place already: told so in the very moment in which he called for it, before he had said a word, he got
        what they had asked him once more, in front of their next words: "Go home. Wait.", 2 of 707 times (2026-12-25)."""
        while not (self.n_said or self.times) and time.monotonic() < self.called_t + ANSWERS_S:
            await asyncio.sleep(0.02)

    def _act(self, move: str, count: int, then: list[str], after: bool = False, film: bool = False,
             aloud: bool = False, talks_first: bool = False) -> dict:
        """The first move begins now, after the one that he is doing, when he has said what comes before it, or when the camera
        is open that is to film it; the others when the one before them is over."""
        job, doing, row = self.row
        steps, words = [f"{move} {count}" if count else move, *then], self.says_first(talks_first)
        if then or film or after and doing or words or count > 1 or " " in move:
            rows = self.body.moves()
            known = {m["name"] for m in rows} | MADE_HERE | HEAD_MOVES.keys()
            if strange := [s for i, s in enumerate(steps)
                           if not spelled(s, known) and (not i or move_of(s) and s not in (*TOOLS, "look_around"))]:
                return {"ok": False, "why": f"no such move: {', '.join(strange)}"}
            steps = [spelled(s, known) or (f"use `{s}`" if s in TOOLS else s.replace("_", " ")) for s in steps]
            own = {m["name"] for m in rows if m.get("source") == "self-made"}
            if any(int(s.partition(" ")[2] or 1) > MOST for s in steps if (name := move_of(s)) and name not in BY_NUMBER):
                return {"ok": False, "why": f"that is too often: {MOST} times at one go is the most you do"}
            steps = [go for s in steps for go in in_goes(s, own)]
        self.aloud = aloud or self.aloud and after and bool(doing)
        if after and doing:
            self.row = (job, doing, row + steps)
            return begun(doing, then=row + steps)
        if self.repeats and self.repeats.move == steps[0].partition(" ")[0]:
            self.repeats = None  # he begins it anew
        if film:
            self.row = (None, CAMERA, steps)
            self.later(self._open_camera())
            return begun(CAMERA, then=steps, the_film_will_be=PAGE)
        if words or talks_first and self.TELLS_TIMES:
            self.row = (None, SAYING, steps)
            self.later(self._when_said(words))
            return begun(SAYING, then=steps, you_count=aloud and count > 1 and COUNTS) | {
                "now": SAID_IT if words else SAY_IT}
        move, _, number = steps[0].partition(" ")
        got = self._begin(move, int(number or 0), steps[1:])
        if not got["ok"] and steps[1:]:
            left, rest = self._what_is_left(ALL_OF_HIM.get(move, move), steps[1:])
            if rest:
                self.row = (None, rest[0], rest[1:])
                self.later(self._next())
                left += f" You have gone on with: {', '.join(together(rest))}."
            got["and_then"] = left.strip()
        return got

    def _begin(self, move: str, count: int, then: list[str]) -> dict:
        if move == SEES:
            self.row, began, got = (None, SEES, then), time.monotonic(), {"ok": True}
            self.looking = eye = self.sights[count - 1][0].get("eye") or "head"  # asked for once more now, it is the same look
            time.sleep(QUIET_S)  # he still sways
            _, doing, then = self.row
            if doing == SEES:  # else he was told something else meanwhile
                self.row = (None, "", [])
                if self.hub.last_stop_t <= began and (got := self._sees(*self.sights[count - 1], then))["ok"] and (
                        eye in ("head", "desk")):
                    return got  # whoever looks at the picture for him ends that
            self.looking = "" if self.looking == eye else self.looking
            return got
        if move != BACK and move in {*ALL_OF_HIM, *WAYS}:
            self.ahead = NEVER, 0.0
        if move in ALL_OF_HIM:
            return self._turn(move, count, then)
        if move == TUNE or move in SONG:
            seconds, what = self.hub.play_music(SONG.get(move, ""))
            if not seconds:
                return {"ok": False, "why": "you cannot play anything right now: nobody would hear a \"stop\" beside it"}
            if then:
                self.row = (None, then[0], then[1:])
                self.later(self._next())
            return begun(f"playing {what}", then, takes_about_s=round(seconds))
        if move in HEAD_MOVES:
            return self._look_to(HEAD_MOVES[move], count, then)
        if move == "get_up" and on_his_feet(s := self.body.now()):
            return {"ok": False, "why": ON_FEET + GOES_ON * (s.busy and not then)}
        if move == NECK:
            return self._turns(TESTING, then, self._test_neck)
        if move == FREE_NECK:
            return self._turns(FREEING, then, self._free_neck) if self.their_word else {
                "ok": False, "why": "nobody has told you that your neck is free. Ask your human to look at it, and to say so"}
        if move in SWINGS:
            return self._turns(SWINGS[move], then, partial(self._head_swings, move, count))
        self.row = (None, "", [])
        s = self.body.now()
        name = move if move != ARMS_DOWN else "kneel" if s and s.kneeling else "sit_down" if s and s.sitting else "stand"
        again = self._again(move, max(1, count), then)
        self.asking.append(name)
        try:
            got = self.body.call_tool("act", {"move": name, **({"count": count} if count else {})})
            if got["ok"] and (why := self._gives_up(got.get("job"), s and s.goals)):
                got = {"ok": False, "why": why}
            if got["ok"]:
                self.jobs.add(got.get("job"))
                self.row = (got.get("job"), move, then)
            else:
                self.repeats = None
        finally:
            self.asking.remove(name)
        if got["ok"]:
            doing = got["doing"] if name == move else "letting both arms hang"
            if s and (s.lying and not name.startswith("lie_down") or s.sitting and name != "sit_down"):
                # that takes him 5 to 16 s, and he said "Up." when he had only begun (2026-12-23)
                got.pop("takes_about_s", None)
                up = "getting up from the floor"
                doing = up if name in ("stand", "ready", "get_up") else f"{up}, and then {doing}"
            if again and "takes_about_s" in got:
                got["takes_about_s"] = round(got["takes_about_s"] * again.n / again.goes, 1)
            return got | begun(doing, itertools.dropwhile(lambda s: move_of(s) == move, then), times=again and again.n,
                               you_count=self.aloud and (COUNTS if again else "" if then else COUNTS_NOT))
        return got

    def says_first(self, after: bool) -> int:
        """He has written so much before he asked for a move that so many words of his are to be heard first: a joke and then a
        bow, or "Three. Two. One." and a clap, which came with the first number, 3 of 3 times (2026-12-25). "Down with the
        right one, then. Left arm going up." he says while he does it, unless he has asked for it `after` that."""
        words, now = max(self.n_said, len(self.times)), time.monotonic()
        left, lines = words - sum(t < now for t in self.times), len(re.findall(r"[.!?…]+(?=\s|$)", self.saying))
        return words if self.TELLS_TIMES and not self.beside and (
            left >= (FIRST_WORDS if after else LONG) or left > 1 and lines >= FIRST_LINES) else 0

    async def _when_said(self, words: int) -> None:
        """The move begins when so many words have been heard, or when somebody has talked over them, but not after a stop.
        None: he has yet to write them. The sound of a long story comes first, and all that he has written only later."""
        times, cuts, wrote, began = self.times, self.audio.speaker.cuts, self.n_said, time.monotonic()
        heard, end = len(times), began + WORDS_COME_S
        while not words and self.n_said == wrote and self.times is times and time.monotonic() < end:
            await asyncio.sleep(0.02)
            end = times[-1] + SOUND_S if len(times) > heard else end
        words, end = words or max(self.n_said, len(times)), time.monotonic() + SOUND_S
        while words and time.monotonic() < end and self.times is times and self.audio.speaker.cuts == cuts:
            await asyncio.sleep(0.05)
            end = times[words - 1] + WORD_S if len(times) >= words else max(end, times[-1] + SOUND_S) if times else end
        if self.audio.speaker.cuts != cuts:
            await self.hub.pause()  # they may want something else
        self.moved(None, SAYING, "cancelled" if self.hub.last_stop_t > began else "done")

    def _again(self, move: str, count: int, then: list[str]) -> Repeats | None:
        """He is about to begin a move, maybe for more than one time, and maybe the first ones are done already."""
        more = [int(s.partition(" ")[2] or 1) for s in itertools.takewhile(lambda s: move_of(s) == move, then)]
        again = self.repeats
        if not (again and again.move == move and 0 < again.done < again.n):
            n = count + sum(more)
            again = Repeats(move, n, self.aloud) if n > 1 else None
        if again:
            again.goes, again.until, again.job = count, again.done + count, None
        self.repeats = again
        return again

    def body_says(self, ev: bus.Event) -> None:
        """A part of a move begins, or all of it is over. Of a move that he does several times each one is a part: now one more
        is done, and he says so if he was asked to count them. With a sentence for it he had counted to five before his first
        squat was over, 3 of 3 times (2026-12-25)."""
        again, job, part = self.repeats, ev.data.get("job"), str(ev.data.get("move"))
        if not again:
            return
        if ev.topic == "fell":
            again.fell = True
        elif ev.topic == "moved" and job == again.job and ev.data.get("result") == "done":
            self._counts(again, again.until)
        elif ev.topic == "moving" and part != "stand" and not part.startswith("get_up"):
            if job != again.job:
                again.job, again.part = job, part
            elif part == again.part and not again.fell:
                self._counts(again, again.done + 1)
            if part == again.part:
                again.fell = False
                if "gait" in ev.data:
                    self.go(self._counts_steps(again, job))

    def _counts(self, again: Repeats, n: int) -> None:
        """He has done it so often. While he or somebody else talks he leaves the number out."""
        if n <= again.done:
            return
        again.done = n
        if again.aloud and not self.hub.talks():
            again.said.append(NUMBERS[n - 1])
            self.brain.last_lines.append(NUMBERS[n - 1])  # or his own ears take it for somebody else's word
            self.go(self._number(NUMBERS[n - 1]))
        if n == again.n and again.said:
            self.brain.on_said(" ".join(again.said))

    async def _number(self, text: str) -> None:
        try:
            await self.word(text)
        except Exception as e:  # that is no reason to end the conversation
            log.warning("he does not count aloud: %s", e)

    async def _counts_steps(self, again: Repeats, job: int | None) -> None:
        """For his body a walk is one part, and it begins and ends with swaying from side to side: so here he goes by the
        clock. After a fall he walks all of it once more."""
        done = again.done = again.until - again.goes
        began = time.monotonic() + FEELS_S + WALK.rock * WALK.period
        for n in range(1, again.goes + 1):
            await asyncio.sleep(began + n * WALK.period - time.monotonic())
            if self.repeats is not again or again.job != job or again.fell:
                return  # he does not walk any more
            self._counts(again, done + n)

    def how_often(self, ev: bus.Event) -> str:
        """For what he is told of a move that is over. "I may fall over", he had said of a kick that he is still learning, and
        when it was done: "I fell over, but only a little", 1 of 6 times (2026-12-25)."""
        again, went_well = self.repeats, ev.data.get("result") == "done"
        stood = went_well and not ev.data.get("recoveries") and spelled(str(ev.data.get("move")), self.learns)
        stood = ", without a fall" * bool(stood)
        if not again or ev.data.get("job") != again.job:
            return stood
        if not went_well or again.done >= again.n:
            self.repeats = None
        if again.done < again.n:
            if ev.data.get("result") == "cancelled":
                self.undone = time.monotonic(), [f"{again.move} {again.n - again.done}"]
            if not went_well and again.said:
                self.brain.on_said(" ".join(again.said))
            return f" ({again.done} of {again.n} done)"
        aloud = ", and you have counted them aloud" * bool(again.said)
        return f", {again.done} {'steps' if again.steps else 'times'}{stood}{aloud}"

    def _gives_up(self, job: int | None, goals: tuple | None) -> str:
        """His body says yes before it has asked every joint how hot it is. If it gives up before his motors begin, this says
        why, and that is the answer to the call: as news it came when he was just about to speak, and he forgot the story he
        was asked for beside the move, 3 of 4 times (2026-12-24)."""
        end = time.monotonic() + REFUSED_S
        while job and time.monotonic() < end:
            time.sleep(0.01)
            got = self.body.tonyd.job(job)
            if got["state"] == "failed":
                self.refused.add(job)
                return got["error"] or "it did not work"
            if got["state"] not in ("queued", "running") or (s := self.body.now()) and s.goals != goals:
                break
        return ""

    def _whole(self, doing: str, then: list[str]) -> int:
        """He begins something that is made of many moves. Only its end is news."""
        self.wholes -= 1
        self.row = (self.wholes, doing, then)
        return self.wholes

    @property
    def turning(self) -> bool:
        """He is at one of those, or about to turn back: what he sees now is not yet what he is to look at."""
        return (self.row[0] or 0) < 0 or self.row[1] == BACK

    def _turn(self, move: str, count: int, then: list[str]) -> dict:
        """To somebody, to his place, or by so many degrees."""
        if go := {FACE: self._to_human, COME: self._up_to_human, HOME: self._to_his_place, BACK: self._back}.get(move):
            return self._turns(ALL_OF_HIM[move], then, go)
        deg = (count * STEP_DEG if count <= 5 else count) or TURN_DEG
        if deg == 180 and (cable := self.body.tonyd.state()["tether"])["on"]:  # the same on both sides, but for his cable
            move = "turn_right" if cable["turned_deg"] > 0 else "turn_left"
        return self._turns(TURNS[move], then, partial(self._by_degrees, deg if move == "turn_left" else -deg))

    def _turns(self, doing: str, then: list[str], turn: Callable[[], tuple[bool, str]], **more) -> dict:
        """He begins something that takes as many turns as it takes. turn: whether he got there, and what he notices. His
        head does it beside what the rest of him is doing."""
        def turns() -> tuple[bool, str]:
            try:
                return turn()
            except (BodyError, OSError) as e:
                return False, f"{doing} did not work: {e}"
        beside, began = self.row[1] and not then and doing in HEAD_ALONE, time.monotonic()
        job = None if beside else self._whole(doing, then)
        going = asyncio.run_coroutine_threadsafe(asyncio.to_thread(turns), self.loop)
        if wait([going], REFUSED_S).done and not (got := going.result())[0]:
            self.row = self.row if beside else (None, "", [])
            return STOPPED if self._stopped_since(began) else {"ok": False, "why": got[1]}
        self.later(self._turned(job, going, began))
        return begun(doing, then=then, **more)

    def _to_human(self) -> tuple[bool, str]:
        """Whether he looks at somebody now, and what he notices."""
        got = self.body.face()
        if got["found"]:
            return (True, "Your human is in front of you now, and you look at them.") if not got["why"] else (
                False, f"You have seen where your human is, but you do not look at them: {got['why']}")
        return False, f"You have not found your human: {got['why']}" if got["why"] else (
            "You looked ahead, left and right for your human, and nobody is there. You are back where you began.")

    def _up_to_human(self) -> tuple[bool, str]:
        got = self.body.come()
        if got["there"]:
            return True, "You stand in front of your human now." if got["walked_cm"] else (
                "Your human is right in front of you already, so you have not walked.")
        return False, (f"You have walked {got['walked_cm']:.0f} cm to your human and are not there yet" if got["walked_cm"] else
                       "You have not walked to your human") + f": {got['why']}"

    def _to_his_place(self) -> tuple[bool, str]:
        got = self.body.go_back()
        went = round(got["walked_cm"])
        if got["there"]:
            text = "You are back at your place." if went else "You are at your place already."
            if self.body.tonyd.state()["tether"]["on"]:  # it had stopped him, and he went on saying that it did (2026-12-25)
                text += " From here you can walk again as far as your cable goes."
            return True, text
        return False, f"You {f'have walked {went} cm and ' if went else ''}are not back at your place: {got['why']}"

    def _by_degrees(self, deg: float) -> tuple[bool, str]:
        got = self.body.turn(deg)
        went, why = got["turned_deg"], got["why"]
        text = f"You have turned {abs(went):.0f} degrees to the {'left' if went > 0 else 'right'}"
        if not why or abs(went) > 0.8 * abs(deg):  # told that his cable ended a few degrees short of it, he turned back
            return True, text + "."
        if abs(went) <= 3:
            return False, f"You have not turned: {why}"
        return False, f"{text}: {why.removesuffix('. I can turn the other way')}"  # it leads nowhere near there, and he tried

    def _look_to(self, way: str, more: int, then: list[str]) -> dict:
        """His head goes there, or `more` degrees further than now, and he is told how far that is: told only "ok", he went on
        saying that he turned it while it was at its limit (2026-12-23). While his neck may not turn to the side, all of
        him does."""
        if self.of_desk and not self.their_word and way not in ("human", "ahead"):
            return {"ok": False, "why": NOT_HIS_HEAD, "now": SAID}
        head = self.body.tonyd.state()["head"]
        if way == "human":
            return self._turn(FACE, 0, then) if "pan" in head["locked"] else self._turns(HEAD[way], then, self._at_human)
        (pan, tilt), how_far = LOOKS[way], ""
        if tilt and "tilt" in head["locked"]:
            self.their_word = False  # whoever asked for this did not know that his neck is locked
            return {"ok": False, "why": LOCKED.format(head["locked"]["tilt"])}
        if way == "ahead" and abs(self._aside(way)) >= NEAR_DEG or pan and "pan" in head["locked"]:
            if way == "ahead":
                self.body.look(pan, tilt)
            off = self._aside(way) if not more else max(more, STEP_DEG) * (1 if way == "left" else -1)
            if abs(off) < NEAR_DEG:
                return {"ok": True, "looking": way}
            return self._turns(TURNS.get(f"turn_{way}", TURNS[BACK]), then, partial(self._by_degrees, off))
        if way != "ahead":
            axis, goal = ("pan", pan) if pan else ("tilt", tilt)
            sign, now = 1 if goal > 0 else -1, head["head_deg"][axis]
            if head["moving"]:
                now = sign * max(sign * now, sign * head["goal_deg"][axis])
            limit = head["range_deg"][axis][sign > 0]
            goal = now + sign * more if more else goal if sign * (goal - now) >= SAME_DEG else limit
            goal = sign * min(sign * goal, sign * limit)
            how_far = f"{abs(goal):.0f} degrees {self._side(axis, goal)}, " + (
                "which is as far as your neck goes" if goal == limit else f"and it goes {abs(limit - goal):.0f} further {way}")
            if sign * (goal - now) < SAME_DEG and not then:
                return {"ok": False, "why": f"{THERE}: {how_far}"}
            pan, tilt = (goal, None) if axis == "pan" else (None, goal)
        return self._turns(HEAD[way], then, partial(self._head_goes, pan, tilt), how_far=how_far)

    @staticmethod
    def _side(axis: str, deg: float) -> str:
        return ("to the left" if deg > 0 else "to the right") if axis == "pan" else "up" if deg > 0 else "down"

    @contextmanager
    def _keeping_still(self) -> Iterator[None]:
        """A nod while he speaks would end a look, and his own arms in the picture would, too."""
        still, self.hands.still = self.hands.still, True
        try:
            yield
        finally:
            self.hands.still = still

    def _head_goes(self, pan: float | None, tilt: float | None) -> tuple[bool, str]:
        """In small steps that the camera checks, for a second or two."""
        with self._keeping_still(), bus.subscribe("looked") as ends:
            goal = self.body.look(pan, tilt, stays=True)
            asked = {axis: round(goal[axis], 1) for axis, deg in (("pan", pan), ("tilt", tilt)) if deg is not None}
            while (end := ends.get(LOOK_S)) and "stop" in end.data["why"]:  # this look, or the one before it?
                time.sleep(0.1)
                head = self.body.tonyd.state()["head"]
                if not head["moving"] or asked.items() - head["goal_deg"].items():
                    return False, ""  # he was stopped, or is to look somewhere else
        why = end.data["why"] if end else "your neck does not answer"
        if "confirm" in why:
            return True, "You have moved your head, but it is too dark for you to see how far."
        return not why, f"Your head did not get there: {why}" if why else ""

    def _test_neck(self) -> tuple[bool, str]:
        """To each side in small steps that the camera checks, and never further than 40 degrees (motion/neck.py)."""
        job, goes = self.row[0], []
        for side in ("left", "right"):
            if goes:
                time.sleep(NECK_REST_S)
                if self.row[0] != job:
                    return False, ""  # he was stopped, or does something else by now
            with self._keeping_still(), bus.subscribe("looked") as ends:
                self.body.explore_neck(side)
                while (end := ends.get(NECK_S)) and end.data.get("explored") != side:
                    pass
            if why := end.data["why"] if end else "your neck does not answer":
                return False, "" if "stop" in why else f"You could not find out how far your head goes to the {side}: {why}"
            goes.append(f"{abs(end.data['pan']):.0f} degrees to the {side}")
        return True, f"You have found out how far your head goes: {' and '.join(goes)}."

    def _free_neck(self) -> tuple[bool, str]:
        """His human has looked at it and says that it is free. It goes one step beyond the middle and back while the camera
        watches, and what still does not follow is locked again (motion/neck.py)."""
        with self._keeping_still(), bus.subscribe("looked") as ends:
            if not self.body.free_neck():
                return False, "your neck is not locked"
            while (end := ends.get(NECK_S)) and "freed" not in end.data:
                pass
        if why := end.data["why"] if end else "your neck does not answer":
            return False, "" if "stop" in why else f"You have tried your neck, and it is still locked: {why}"
        return True, "You have tried your neck, and it is free again."

    def _head_swings(self, move: str, count: int) -> tuple[bool, str]:
        began = time.monotonic()
        for _ in range(max(1, min(AT_ONCE, count))):
            if self.hub.last_stop_t < began and (why := self.body.act(move, wait=True)["look"]["why"]):
                raise BodyError(why)
        return True, ""

    def _at_human(self) -> tuple[bool, str]:
        """His head finds whoever is there, best somebody who looks at him, and stays with them. His feet do nothing for it:
        nearly every turn on the spot had ended on the floor (2026-12-23)."""
        eyes = Turning(self.body)
        try:
            for pan in GLANCES:
                with self._keeping_still():
                    view = eyes.glance(pan)
                if people := sight.look(_jpeg(view.bgr)).people:
                    break
            else:
                self._head_goes(0, None)
                return False, "You have looked ahead, left and right for your human, and nobody is there."
        except models.NoModel:
            return False, "You have looked, but the part of you that makes out who is there is out of reach."
        except Ended:
            return False, ""  # he was stopped, or is to look somewhere else
        them = min(people, key=lambda p: (not p["facing"], p["distance_m"] or 99.0))
        at = view.heading + bearing(them["x"], view)
        low, high = self.body.tonyd.state()["head"]["range_deg"]["pan"]
        there, why = self._head_goes(max(low, min(high, at)), None)
        if not there or why:
            return there, why
        return True, "You look at your human now." if low - SIDE_DEG / 2 < at < high + SIDE_DEG / 2 else (
            f"Your human is {abs(at):.0f} degrees {self._side('pan', at)}, further than your neck goes. You just see them.")

    def _aside(self, to: str) -> float:
        """How far he has to turn to look there. His neck cannot, so all of him does; but left and right are where they
        were before he looked aside."""
        s, (t, ahead), now = self.body.now(), self.ahead, time.monotonic()
        here = s.heading if s else 0.0
        self.ahead = now, (ahead := ahead if now - t < ASIDE_S else here)
        return ahead + {"left": LOOK_DEG, "right": -LOOK_DEG}.get(to, 0) - here

    def _back(self) -> tuple[bool, str]:
        if abs(off := self._aside("ahead")) < NEAR_DEG:  # it was his head alone
            there, text = self._head_goes(0, None)
            return there, text or "You look ahead again." * there
        why = self.body.turn(off)["why"]
        return not why, f"You still look aside: {why}" if why else "You look ahead again."

    def _glance(self, side: str, question: str, keep: bool) -> tuple[bool, str]:
        """To that side, for a picture. Somebody with eyes looks at it while he turns back. Meanwhile he may have been asked
        for something to do after it."""
        job = self.row[0]
        if "pan" in self.body.tonyd.state()["head"]["locked"]:
            if why := self.body.turn(self._aside(side))["why"]:
                return False, f"You could not look to your {side}: {why}"
            time.sleep(QUIET_S)
            got = self.body.call_tool("see", {"eye": "head"})
        else:
            try:
                got = {"ok": True, "eye": "head", "age_s": 0.0, "jpeg": self._from_the_side(side)}
            except (BodyError, Ended) as e:
                return False, f"You could not look to your {side}: {e}"
        if self.row[0] != job:
            return False, ""  # he does something else by now
        self.later(self._look({}, question, keep, got, side))
        return True, ""

    def _from_the_side(self, side: str) -> bytes:
        """His head goes there, and nothing else of him. What is straight ahead and beyond is cut off: asked for his left he
        would tell of whoever asks."""
        with self._keeping_still():
            view = Turning(self.body).glance(GLANCE_DEG if side == "left" else -GLANCE_DEG)
        ahead = int(pixels(view, np.array([view.heading - view.pan]), np.zeros(1))[0][0])
        return _jpeg(view.bgr[:, :ahead] if side == "left" else view.bgr[:, ahead:])

    async def _turned(self, job: int | None, going: Future, began: float) -> None:
        there, text = await asyncio.wrap_future(going)
        if job and self.row[0] != job:
            return  # he does something else by now
        _, doing, then = self.row
        stopped = (s := self.body.now()) and s.latched
        wrong, left = self.moved(job, "", "done" if there and not stopped else "failed")
        if stopped or not text or self.hub.last_stop_t > began:
            return  # he knows that already
        # "I'm here." comes too early if he then walks there. Asked to look at somebody and to tell a joke, he told it while
        # he looked for them, and once more when he had found them (6 of 6 times, 2026-12-24)
        told = self.n_said >= LONG
        found = not self.row[1] and (doing in (TESTING, COMING, GOING) or doing in (FACING, HEAD["human"]) and not told)
        if not left and (doing == TURNS[BACK] or there and not found):
            await self.tell(f"<senses>{text}</senses>", answer=False)
        elif wrong:
            self.went_wrong(text, wrong, left)
        else:
            await self.news(text, AND_THEN if doing in (COMING, GOING) else "")

    def went_wrong(self, news: str, wrong: str = "", steps: Iterable[str] = ()) -> None:
        """A move has failed. He is told, and does what was to come after it."""
        left, rest = self._what_is_left(wrong, steps)
        self.wrong.append(news + "." * (news[-1] not in ".!?…") + left)
        self.goes_on = rest
        if rest:
            self.row = (None, rest[0], rest[1:])
        if len(self.wrong) == 1:
            self.later(self._go_on(time.monotonic()))

    def _what_is_left(self, wrong: str, steps: Iterable[str]) -> tuple[str, list[str]]:
        """What of the moves after one that went wrong he leaves out, in words, and what he does all the same. Asked whether
        they still made sense he dropped them 4 of 16 times, a wave because of a hot knee. But a walk or a turn would begin at
        the wrong place: asked about that he walked, 4 of 4 times, and told that he has left it out he began it by himself 3
        of 8 times, so it is refused until somebody says something (2026-12-24). And nothing after a stop, or while he lies
        on the floor and cannot get up."""
        names = {wrong, *(name for name, doing in ALL_OF_HIM.items() if doing == wrong)}
        self.by_itself, self.gestures = self.by_itself - names, self.gestures - names  # he may try it once more
        self.side = "" if wrong in ASTRAY else self.side
        steps = list(itertools.dropwhile(lambda s: move_of(s) == wrong, steps))  # by itself it goes no better
        lost = [s for s in steps if wrong in ASTRAY and spelled(s, LEADS)]
        rest, said = [s for s in steps if s not in lost], ""
        if lost:
            self.astray = True
            said = f" So you have left out {', '.join(lost)}: from here it would lead somewhere else."
        if rest and (self.hub.last_stop_t > time.monotonic() - 1 or (s := self.body.now()) and s.lying):
            said, rest = f"{said} What was to come after that you have not done: {', '.join(together(rest))}.", []
        if now := list(itertools.takewhile(lambda s: not move_of(s), rest)):
            said, rest = f"{said} Then do the rest of what they asked you for: {', '.join(now)}.", rest[len(now):]
        self.by_itself |= {move_of(s) for s in rest} - {""}
        return said, rest

    async def _go_on(self, began: float) -> None:
        """The next move may be refused as well: he hears of all that at once, and not in the middle of a sentence. Asked how
        his turn went before he had seen anything he made up what he saw, 1 of 6 times: with a look to come he just knows
        (2026-12-25)."""
        known, looks = 0, False
        try:
            while known < len(self.wrong):
                known, looks = len(self.wrong), looks_next(self.goes_on)
                if self.goes_on:
                    await self._next()
                if not looks:
                    await self._answers_first()
                    await self.hub.pause(unless=lambda: len(self.wrong) > known)
        finally:
            news, rest, self.wrong, self.goes_on = self.wrong, self.goes_on, [], []
        if rest:
            news.append(f"You have gone on with: {', '.join(together(rest))}.")
        if self.hub.last_stop_t < began:
            text = " ".join(news)  # "No joke for now", he said once when a squat had failed (2026-12-25)
            more = AND_THEN if self.tells and "the rest of what they asked" not in text else ""
            await self.tell(f"<senses>{text}</senses>", answer=not looks, more=more)

    def moved(self, job: int | None, move: str, result: str) -> tuple[str, list[str]]:
        """A move is over. The next one of the row begins, unless this one was cut short. Returns what went wrong and what was
        to come after it."""
        mine, name, then = self.row
        if not (job == mine if mine else move == name):  # the lab does not tell the number of the job
            return "", []
        self.went = result
        if result == "cancelled":
            self.gestures.clear()
            t, left = self.undone
            left = left if time.monotonic() - t < 0.5 else [name] if " " not in name and name != SEES else []
            self.undone = time.monotonic(), [s for s in (*left, *then) if move_of(s) != SEES]
        if not then and result != "cancelled":
            then = self._forgotten()
        if self.turning:
            self.whole_t = time.monotonic()
        self.row = None, "", []
        if then and result == "done":
            self.row = (None, then[0], then[1:])
            self.later(self._next())
        return (name, then) if result == "failed" else ("", [])

    def dreamed(self, ev: bus.Event) -> bool | None:
        """A move has come of what he tries out in his head, or he is through with it. Is that worth a word? None: not even
        worth knowing. He dreams all night, and only what he was asked for is news: the first move that comes of it, one that
        goes further, or that there is none. Of the others he just knows."""
        if ev.topic == "dreamed":
            self.learns.add(str(ev.data.get("name")))  # his body has never done it
        if not self.dreaming or self.dreaming not in (ev.data.get("effect"), ev.data.get("about")):
            return None
        if ev.topic == "dreamed":
            far = float(ev.data.get("value") or 0)
            if further := self.came_of_it is None or far > self.came_of_it:
                self.came_of_it = far
            return further
        if ev.data.get("state") != "over":
            return None
        self.dreaming, self.dreams_until = "", NEVER
        return True if self.came_of_it is None else None

    async def _next(self) -> None:
        _, move, then = self.row
        if not move:
            return  # he was stopped just now
        self.row = (None, "", [])  # else a look would take itself for one beside something, and never end
        if not move_of(move) and self._is_told(move):
            self.row = (None, then[0], then[1:]) if then else self.row
            return await self._next()
        if not move_of(move):  # "Take five steps, and say something nice when you are there" he had said at the first step
            rest = REST_OF_IT.format(move) + ANEW * self.unheard
            if looks_next(then):  # what he sees he will be told, and this with it
                await self.tell(f"<senses>{rest}</senses>", answer=False)
                self.row = (None, then[0], then[1:])
                return await self._next()
            self.row = (None, SAYING, then) if then else self.row
            await self.news(rest)
            if then:
                await self._when_said(0)
            return
        name, _, count = move.partition(" ")
        if name == "get_up" and on_his_feet(self.body.now()):  # "wave, and get up": there it is as good as done
            self.row = (None, then[0], then[1:]) if then else self.row
            return await self._next()
        self.by_itself.add(name)  # told what he saw he bowed once more, and he was just bowing, 1 of 5 times (2026-12-25)
        self._goes_on_to(name)
        got = await asyncio.to_thread(self._begin, name, int(count or 0), then)
        if not got["ok"] and got["why"].startswith(THERE):  # as good as done
            self.row = (None, name, then)
            self.moved(None, name, "done")
        elif not got["ok"]:
            self.by_itself.discard(name)
            self.went_wrong(f"{name.replace('_', ' ')}: did not begin. {got['why']}", ALL_OF_HIM.get(name, name), then)

    async def _open_camera(self) -> None:
        """The desk camera takes some seconds to open. Whatever he does then, the home service cuts out as a clip."""
        def wait() -> None:
            desk.post("watch", seconds=FILM_S, why="a film")
            desk.get("picture", wait=30, timeout=40)

        try:
            await asyncio.to_thread(wait)
        except desk.HomeError as e:
            self.moved(None, CAMERA, "failed")
            await self.news(f"The desk camera does not open, so you have not begun: {e}")
        else:
            self.moved(None, CAMERA, "done")

    async def _film(self, seconds: int, question: str) -> None:
        """A video of what is in front of him, with what he hears but without his own voice."""
        heard: list[tuple[float, bytes]] = []

        def listen(chunk: bytes) -> None:
            heard.append((time.monotonic(), chunk))

        def film() -> str:
            mp4, stills = pictures.film(seconds, heard, MIC_RATE)
            try:
                seen = models.ask(FILMED.format(seconds=seconds, question=question or "What happens?"), stills, job="look",
                                  timeout=LOOK_S)
            except models.NoModel:
                seen = BLIND
            pictures.keep(stills[0], "head", seen, mp4)
            return seen

        self.audio.open_listeners.append(listen)
        self.hands.still = True
        try:
            news = f"Your video is finished. It is {PAGE}. On it: {await asyncio.to_thread(film)}"
        except Exception as e:
            log.exception("a video")
            self.films_until = NEVER
            news = f"There is no video: {e}"
        finally:
            self.hands.still = False
            self.audio.open_listeners.remove(listen)
        await self.news(news)

    async def _look(self, args: dict, question: str, keep: bool, got: dict | None = None, side: str = "") -> None:
        """What he sees comes to him by itself. The model with eyes takes two or three seconds, and the desk camera up to
        half a minute to open: too long to be silent. got: the picture, when there is one already, taken to that side."""
        def look() -> str:
            here = got or self.body.call_tool("see", args)
            if not here["ok"]:
                return f"You could not look: {here['why']}"
            try:
                where = SIDE.format(side=side, other=mirrored(side)) if side else ""
                seen = models.ask(SEE.format(eye=here["eye"], age=here["age_s"], side=where,
                                             question=question or "What is there?") + AIM * (here["eye"] == "desk"),
                                  [here["jpeg"]], job="look", timeout=LOOK_S)
            except models.NoModel:
                if not keep:
                    return "You have looked, but the part of you that makes out what is there is out of reach."
                seen = BLIND
            if keep:
                pictures.keep(here["jpeg"], here["eye"], seen)
                return f"The picture{' of the desk camera' * (here['eye'] == 'desk')} is {PAGE}. On it: {seen}"
            return f"You have looked{f' to your {side}' if side else ''}. {seen}"

        self.looking = eye = side or args.get("eye") or "head"
        try:
            news = await asyncio.to_thread(look)
        except Exception as e:
            log.exception("a look")
            news = f"You could not look: {e}"
        await self._tells_what_he_saw(eye, news)
        self.of_desk = eye == "desk"

    async def _tells_what_he_saw(self, eye: str, news: str) -> None:
        """He is told, and it is kept for as long as they talk about nothing else."""
        await self.news(news, TELL)
        self.looking = "" if self.looking == eye else self.looking
        if news.startswith("You have looked"):
            self.views[eye] = news

    async def _look_around(self, job: int, question: str, keep: bool) -> None:
        """His head goes to both sides and back, and somebody with eyes tells him what is on the wide picture."""
        def look() -> str:
            try:
                seen = models.ask(WIDE.format(shows=got["shows"], question=question or "What is there?"), [got["jpeg"]],
                                  job="look", timeout=LOOK_S)
            except models.NoModel:
                seen = BLIND
            if keep:
                pictures.keep(got["jpeg"], "head", f"I looked around. {seen}")
                return f"The wide picture is {PAGE}. On it: {seen}"
            return seen

        got, why = None, ""
        try:
            got = await asyncio.to_thread(self.body.look_around)
            why = got["why"] or ""
        except (BodyError, OSError) as e:
            why = str(e)
        if self.row[0] != job:
            return  # he does something else by now
        stopped = (s := self.body.now()) and s.latched
        wrong, left = self.moved(job, "", "done" if got and not stopped else "failed")
        if stopped:
            return
        if got:
            self.looking = "around"
            text = f"You have looked around. {await asyncio.to_thread(look)}"
            await self._tells_what_he_saw("around", text + (f" What kept you from seeing more: {why}" if why else ""))
        else:
            self.went_wrong(f"You could not look around, so you have not seen anything: {why}", wrong, left)
