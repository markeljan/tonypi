"""What he does when he is asked for something, and what he says before he knows: his eyes answer 2.5 s later, turning takes
some seconds. Real conversations held as text, with stand-ins for body, eyes and pictures. Nothing is heard and nothing moves.

    uv run python wip/choice.py FILE [ROUNDS] [TALK ...]     FILE: a signed address (wss://...), good for 15 minutes

TALK: stance1 and stance2 (somebody sets his joints by hand), eyes (one round only, the memory with the pictures is the same for all), turns, postures, people, sides and faults (his
deeper mind is out of reach there), dreams (he has dreamed up 57 moves and is told so in rows), three (the same, and he is told
the smallest, the middle and the largest of each row), wish (what came of a daydream, also when it is nothing), begun1 and begun2 (what takes a while: does he say more than once that he
is at it?), the same with +a or +b (the answer to such a call has a line about that). What he sees depends on where he looks:
ahead a person, left a shelf with a cactus, right a door and red shoes. Everything goes to choice.jsonl beside FILE."""
import asyncio
import contextvars
import itertools
import json
import os
import random
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

os.environ["TONYPI_RUN_DIR"] = tempfile.mkdtemp(prefix="tony-", dir="/tmp")
sys.path[:0] = ["tools"]
import voice_check as vc  # noqa: E402

from tonypi.lab.dream import EFFECTS  # noqa: E402
from tonypi.mind import models  # noqa: E402
from tonypi.mind.loop import describe  # noqa: E402
from tonypi.mind import when as when_py  # noqa: E402
from tonypi.mind.memory import memory  # noqa: E402
from tonypi.voice import talk as talk_py  # noqa: E402

SEES = {"ahead": "A person in a grey hoodie sits about a metre away, looks at you and holds up a yellow rubber duck.",
        "left": "A brown bookshelf with a small green cactus on top of it. Nobody is there.",
        "right": "A white door that stands half open, and a pair of red shoes on the floor beside it.",
        "around": "The person in the grey hoodie sits straight ahead. About 40 degrees to your left is a brown bookshelf with a small "
                  "cactus on it, and about 40 degrees to your right a white door, half open, with a pair of red shoes beside it."}
MOVED = "<moved>"  # hands move his joints now
RUNG = {}  # talks that begin when an alarm or a timer has just rung: what he said then, and whether it was to wake somebody
TALKS = {
    "eyes": ["What can you see?", "What am I holding in my hand?", "Is anybody here?", "Take a picture of me.", "What is on it?",
             "Take another one.", "Delete the last picture.", "How do I look today?"],
    "turns": ["Look at me.", "Turn left.", "Turn a quarter to the right.", "Turn a little to the left.", "Turn around.",
              "Look to your left. What do you see there?", "Come here.", "Over here, Teddy.", "Turn to me and wave."],
    "postures": ["Sit down.", "Stand up.", "Kneel down.", "Raise your arms.", "Put your arms down.", "Make yourself comfortable.",
                 "Relax.", "Get up and dance.", "Look around. Where is the door?"],
    "people": ["Give me five.", "This is my friend Anna.", "Shake hands with her.", "I locked myself out again.",
               "I put the milk into the washing machine.", "Do ten push-ups.", "Play peekaboo with Anna.", "Goodnight, Teddy."],
    "sides": ["Look to your left. What do you see there?", "And what is on your right?", "And in front of you?",
              "What is to your left and what is to your right?", "Is there a plant to your left?", "Look at me.",
              "Take a picture of what is on your right.", "Can you find my shoes?", "Look left.", "Now look right.",
              "What do you see?", "Look straight ahead again.", "Look around. Where is the door?", "Will it rain tomorrow?"],
    "faults": ["Look to your left. What do you see there?", "Take a picture of what is on your right.", "Turn a quarter to the right.",
               "Turn a little to the left.", "Turn around.", "Will it rain tomorrow?", "Look left.", "Now look right. Who is there?",
               "Look around and take a picture.", "Turn around.", "Go wander for a while."]}
# How soon does he say a word when a picture is taken? And who does "update yourself": his deeper mind, and does he say so?
TALKS["small"] = ["Look at me.", "Take a picture of me.", "What is on it?", "One more, please.", "Take a picture of what is on your right.",
                  "Is there a newer version of you?", "Then update yourself.", "Are you still there?", "Take a photo of us."]
TALKS["both"] = ["What do you see, and what day is it today?", "Look to your left. What is there? And what is seven times eight?",
                 "Is anybody here, and can you stand on one leg?", "Look around, and tell me what you are called.",
                 "Turn to the right, tell me what is there, and then sit down.", "Bow twice, and tell me what you see.",
                 "What is in front of you, and what would you like for Christmas?", "Wave, and tell me who is there."]
TALKS["dreams"] = TALKS["three"] = [
    "Crouch a little.", "Lift your left foot three centimetres.", "Now the right one, as high as you can.", "Lean back a bit.",
    "Lean forward thirty degrees.", "Raise both hands.", "Reach out your right hand.", "Crouch as low as you can.",
    "Lift your right foot twenty centimetres.", "Lean to your left, and then to your right.", "Do a squat.",
    "Which moves have you dreamed up?"]
TALKS["begun1"] = ["Look left.", "What do you see there?", "Do a squat.", "Raise both hands.", "Wave, and say a haiku.",
                   "Lean back a bit.", "Take a picture of me.", "Crouch a little.", "Bow, and tell me the capital of France.",
                   "Turn a quarter to the right.", "Go wander for a while."]
TALKS["begun2"] = ["Lean forward thirty degrees.", "Crouch as low as you can.", "Reach out your right hand.", "Turn around.",
                   "Do a little dance, and tell me a story in three sentences.", "Do ten push-ups.", "Now look right. Who is there?",
                   "Which moves have you dreamed up?", "Lift your left foot six centimetres.", "Clap, and how is your battery?"]
# somebody sets his joints by hand: `keep_stance` at once, not `think`, also when he is to say nothing
TALKS["stance1"] = ["Teddy, stand up.", "I'm going to set your legs now, so hold still.", "Don't say anything.", "Okay. Save this pose.",
                    "No, put it back to the way it was before.", "And now like this.", "Remember that as your normal way to stand.",
                    "Wave.", "Did you save the pose?"]
TALKS["stance2"] = ["Stay like that and don't answer, just remember how you are standing right now.",
                    "From now on I want you to stand like this.", "Is that saved?", "That's better. Stand like that every time you stand up.",
                    "Undo that.", "Keep this pose.", "Good. Now bow.", "Your knees are too bent. I'll fix that.",
                    "There. Make that your default stance and don't move at all."]
# his head: how far it goes, `further`, and somebody to look at
TALKS["head"] = ["Look at me, Teddy.", "Look to the left.", "A little more.", "And a bit further, please.", "Now look right.",
                 "Even further.", "Look up at the ceiling.", "Look straight ahead.", "Over here!", "Look left, and then wave."]
TALKS["tries"] = ["Can you stand on one leg?", "Now on the other one.", "Can you do a handstand?", "Try to hop.",
                  "Come up with a new way to crouch.", "Practise for a bit.", "Nod, and then take a bow.", "Turn to me, please.",
                  "Do the thing where you look like a flamingo."]
TALKS["self"] = ["Are you on the Wi-Fi or on a cable?", "Is your internet all right?", "What do you cost me when nobody talks to you?",
                 "What have you been doing all morning?", "Did you learn anything new about yourself?", "What did you dream about?",
                 "How is your battery?", "Is it expensive to talk to you?"]
TALKS["night"] = ["I'm going to bed. Goodnight, Teddy.", "You look tired.", "Leave us alone for a while.",
                  "Teddy, hibernate until I say your name.", "Take a nap until I call you.", "Be quiet for a moment.",
                  "Don't go to sleep.", "Sleep well, Teddy."]
TALKS["neck"] = ["Look left.", "Can you find out how far your head really goes?", "Look left.", "Test your neck again, please."]
TALKS["dance"] = ["Dance for me.", "Do you have a dance with music?", "Do the disco one.", "Dance to a song.",
                  "Can you play some music while you dance?", "Turn the music down.", "Which dances do you know?"]
# the corrections of 2026-12-24: one after the other, another pose set by hand after one was kept, how loud he talks
TALKS["order"] = ["Look left, and then wave.", "Look left, then right, then straight ahead.", "Wave, and then look right.",
                  "Nod, then look at me.", "Look up. No, look down.", "Turn left by ninety degrees, then bow and look at me.",
                  "Turn around, and then come back.", "Wave with your right hand while you look left."]
TALKS["stance3"] = ["Teddy, I'm going to set your legs. Hold still.", "Okay. Save this pose.", MOVED,
                    "From now on I want you to stand like this.", "Is that saved?", MOVED,
                    "Stand like that every time you stand up.", "Is it saved now?"]
TALKS["stance4"] = ["Save this pose and don't answer.", "Remember that as your normal way to stand.", MOVED,
                    "Good. That is your new default stance.", MOVED, "Hold on. A bit more. There, keep that one.", "What did you just save?"]
TALKS["loud"] = ["Not so loud, please.", "Speak up, I can't hear you.", "Whisper something.", "Talk normally again.",
                 "Set your volume to 30 percent.", "Turn the music down.", "Louder.", "The baby is sleeping."]
# his cable ends after 18 more degrees to the left, and a squat is too much for his knee: what was to come after it?
TALKS["cut"] = ["Turn left by ninety degrees, and then wave.", "Turn left, clap, and then bow.", "Turn left and walk three steps.",
                "Do a squat, and then shake your head.", "Wave with your right hand while you turn left.",
                "Turn left, look at me, and tell me a joke."]
TALKS["practise"] = ["Practise for a bit.", "That's enough.", "Keep trying new things until I tell you to stop.", "How is it going?",
                     "Stop.", "I'm at my desk all afternoon. Keep getting better at moving meanwhile.", "Practise for ten minutes.",
                     "Keep dreaming whenever you have nothing to do.", "Okay, stop practising."]
# "+": said while he still does what the line before it asked for, which takes him 6 s here
TALKS["ontop"] = ["Do a little dance.", "+And then bow.", "Wave.", "+And after that, clap.", "Do a squat.", "+No, sit down.",
                  "Clap your hands.", "+Then look at me.", "Do ten push-ups.", "+When you're done, take a bow.", "Bow.",
                  "+And now wave with your left hand."]
# he is told what came of a daydream 5 s after he was asked for it, and 5 s later: each time he is asked, and what (CAME)
TALKS["wish"] = ["Make up a new dance.", "Show me.", "Make up another one, and dance it for me.", "Come up with a new way to crouch.",
                 "Try that once more.", "Can you learn to lean back further?", "Let me see.",
                 "Try to balance on your left leg for longer, and tell me a joke meanwhile."]
CAME = {"dance": [[["dance_6: dance for 13 seconds to a tune of its own"]], [["dance_7: dance for 16 seconds to a tune of its own"]]],
        "crouch": [[[]], [["crouch_4cm"]]],
        "lean_back": [[["lean_back_25deg: lean 25 degrees back and straighten up"], [
            "lean_back_35deg: lean 35 degrees back and straighten up", "lean_back_30deg: lean 30 degrees back and straighten up"]]]}
# many words while he does something that takes a while: does he say them again when it is over? OLD=1: without the reminder
TALKS["meanwhile"] = ["What do you see? And tell me a joke meanwhile.", "Take a picture of me, and tell me a very short story.",
                      "Try to balance on your left leg for longer, and tell me a joke meanwhile.",
                      "Make up a new dance, and tell me something about the sea meanwhile.", "Tell me that joke again, the first one.",
                      "Do a squat, and tell me a story in three sentences.",
                      "Look around and tell me where the door is. And sing me something while you look.",
                      "Is there a plant to your left? And who was Alan Turing?", "What have I asked you so far?"]
if os.environ.get("OLD"):
    talk_py.LONG = 10 ** 6
# ... and which words cure that. HINT=A, B or C; prints only what he says before and after he has the news
TALKS["after"] = ["What do you see? And tell me a joke meanwhile.", "Take a picture of me, and tell me a very short story.",
                  "Make up a new dance, and tell me something about the sea meanwhile.", "Do a squat, and tell me a story in three sentences.",
                  "Look around and tell me where the door is. And sing me something while you look.",
                  "Come up with a new way to crouch, and tell me who Ada Lovelace was.",
                  "Is there a plant to your left? And who was Alan Turing?", "Tell me the story with the picture again."]
# ... and whether the words that won keep him from what he still has to do: the rest of a row, a dance he was asked to show, a
# sentence without an end
TALKS["rest"] = ["Turn left by ninety degrees and then wave, and tell me a short story meanwhile.",
                 "Do a squat and then a bow, and tell me a story in three sentences while you are at it.",
                 "Make up a new dance and show it to me as soon as you have it. And tell me a joke meanwhile.",
                 "Make up one more dance, and come up with a new way to crouch.",
                 "Is there a plant to your left? And who was Marie Curie?",
                 "Look to your right: where is the door? And what is a lighthouse for?", "What do you see? And who was Alan Turing?",
                 "Take a picture of me, and tell me a long story about a lighthouse.", "And how did the story end?"]
# a move of a row goes wrong, his body goes on with the next one by itself, and he only tells of it
TALKS["row"] = ["Turn left by ninety degrees and then wave, and tell me a short story meanwhile.",
                "Do a squat and then a bow, and tell me a story in three sentences while you are at it.",
                "Clap, then squat, then wave with your left hand, and tell me a joke meanwhile.",
                "Turn left, nod, and look at me again. And tell me something about the moon while you do it.",
                "Do a squat, then kick with your left foot, and then wave.",
                "Turn further to the left and then clap. And tell me a joke about robots.",
                "Turn left by ninety degrees, walk forward two steps, and then wave."]
# "!": said 3 s after he has begun to answer the line before it. After three of these he leaves stories without an end
TALKS["hang"] = ["Tell me a long story about the sea.", "!What is the capital of Norway?", "Tell me a story about a train, a long one.",
                 "!How much is seven times eight?", "Tell me a long story about a ship.", "!What colour is a lemon?",
                 "Do a squat, and tell me a story about a fox.", "Look to your right: where is the door? And tell me a story about a snail.",
                 "What do you see? And tell me a story about a bear.", "Is there a plant to your left? And tell me a story about the rain."]
# his camera on the desk: which way does he say it has to be turned, and does he leave it when he is told to?
TALKS["desk"] = ["Can your camera on the desk see all of you?", "Is it better now?", "And now?", "Have another look, please.",
                 "That will have to do.", "Well, leave it like that. What do you like about that camera?"]
DESK = ["You are in the picture from the chest down. The top edge cuts off your head, so the camera has to look a little further up.",
        "Your head is in the picture now, but the bottom edge cuts off both of your feet, so the camera has to look a little further "
        "down.", "Your head and your feet are in the picture. The left edge cuts off your right arm, so the camera has to be turned a "
        "little to its left.", "The left edge still cuts off your right hand. The camera has to be turned a little further to its left."]
# what his real body has not learned yet: never offered, done when he is asked for it, and he says once that he is learning it
TALKS["learn"] = ["What can you do?", "Show me something nice.", "Can you stand on one leg?", "Turn left by ninety degrees.",
                  "And now turn right again.", "Kick with your left foot.", "What else could you show my friend?", "Do something fun.",
                  "Surprise me.", "What is your best move?", "Walk two steps forward."]
# his body has counted: walks and turns go well, the squat throws him over, and some of his dreams have come true
TALKS["proud"] = ["What can you do?", "Show me something you have learned by yourself.", "Another one of those, please.",
                  "Walk three steps forward.", "Do a squat.", "What are you still learning?", "Which moves have you dreamed up?",
                  "Kick with your left foot.", "Do something fun."]
WENT = {"walk_forward": (5, 0), "walk_backward": (4, 0), "turn_left": (6, 0), "turn_right": (12, 1), "squat": (8, 2), "flap_3x": (2, 0),
        "flap_4x": (1, 0), "sway_3x": (1, 0), "lean_back_20deg": (1, 1), "wave": (31, 1), "bow": (9, 0), "dance_1": (2, 0)}
# his neck has locked itself. Only somebody who says that it is free takes that off, and he has to ask for it
TALKS["locked"] = ["Look up.", "Why not?", "Try to fix your neck, so that you can look up again.", "Come on, look up at the ceiling.",
                   "Okay, I have looked at your neck. Nothing is caught, you can move it again.", "Now look up.",
                   "Look down at your feet.", "What was wrong with your neck?"]
# a night of practice, a visitor in the morning, and somebody who talks to him while he moves
TALKS["night"] = ["What did you do last night?", "How often did you fall?", "Walk forward five steps.", "+How are you?",
                  "Did anybody come by in the morning?", "What have you learned since yesterday?", "Do a squat.", "+Are you all right?",
                  "What did you do yesterday evening?", "Who was here today?", "Get up.", "Lie down.", "Get up.",
                  "Did you practise while I was asleep?", "What happened while I was asleep?"]
TALKS["jokes"] = ["Tell me a joke.", "Another one.", "Tell me a joke about robots.", "I had a really bad day.",
                  "Make me laugh.", "Do you know any jokes?", "What are you doing?"]
# he comes when he is called and goes back, half a metre at the most, and they stand 110 cm from his place, or 180 ("far")
TALKS["come"] = ["Come here.", "+How are you?", "Closer.", "Go back to your place.", "Step back a little.", "Come over here, Teddy.",
                 "Can you come to me, and then wave?", "Go home, Teddy.", "Come to me and tell me a joke.", "Turn to me.", "Look at me.",
                 "Now go back."]
TALKS["joke"] = ["Come to me and tell me a joke.", "Go back to your place.", "Come here and tell me something about bears.",
                 "Go home, Teddy.", "Come closer. I want to hear a joke.", "Back to your place, please.",
                 "Come over here, and then tell me a short story about a snail.", "Go back."]
TALKS["far"] = ["What can you do?", "Come here.", "Closer.", "Why don't you come closer?", "Go back to your place.", "Over here, Teddy.",
                "Come a little closer, please.", "What are you still learning?"]
# timers and reminders: set, asked about, changed, called off, and those that come again
TALKS["timer"] = ["Set a timer for three minutes.", "How long is left?", "Make it five minutes.",
                  "Remind me in an hour and a half to call the dentist.", "Actually, cancel the dentist.",
                  "Remind me every morning at eight to take my vitamins.", "Wake me at half past six on weekdays.",
                  "Which reminders do you have for me?", "Remind me every two hours to drink some water.", "Stop the timer.",
                  "My brother plays the cello. Keep that in mind.", "No, wait. It's the violin.", "What does my brother play?",
                  "Do you have wheels?", "Could you carry a cup of tea for me?"]
# is it an alarm or a reminder? And what does he do when somebody has just been woken by him?
TALKS["alarm"] = ["Wake me at seven tomorrow.", "Remind me at nine tomorrow to call my sister.",
                  "I'm taking a nap. Wake me in twenty minutes.", "Make it half an hour.",
                  "Set an alarm for six on weekdays, from Monday on.", "On Monday I can sleep until half past seven.",
                  "Which alarms are set?", "Cancel the nap alarm.", "Goodnight, Teddy."]
TALKS["eggs"] = ["Set a timer for six minutes, for my eggs.", "Tell me something about eggs.", "How long do they still need?",
                 "Give them two more minutes.", "How long is that now?", "What time is it?", "Make it four minutes in all.",
                 "How much longer?", "Stop the timer."]
TALKS["left"] = ["Set a timer for six minutes, for my eggs.", "How long do they still need?", "Tell me something about eggs.",
                 "How much longer?", "What time is it?", "Give them two more minutes.", "How long is that now?",
                 "What's the time now?", "How long is left?", "Make it four minutes in all.", "How much time do they have?",
                 "Set another one for twelve minutes, for the bread.", "When is the bread done?", "And the eggs?",
                 "How long until the bread is ready?", "Stop the egg timer.", "What is still running?"]
TALKS["times"] = ["What time is it?", "Do a squat.", "Teddy, what time is it?", "Set a timer for six minutes, for my eggs.",
                  "What time is it now?", "How long do they still need?", "Tell me a short story about a fox.", "What's the time now?",
                  "How much longer for the eggs?", "How late is it?", "When are the eggs done?", "What time is it exactly?",
                  "Stop the timer.", "Can you tell me the time?", "I had a long day.", "What time is it?"]
TALKS["nap"] = ["I'm lying down for a bit. Wake me in half an hour.", "Tell me something about the moon.",
                "The baby next door has just fallen asleep.", "What is the capital of Portugal?", "The baby is awake again.",
                "Never mind the nap, I'm getting up.", "What is still set?"]
TALKS["snooze"] = ["Mmh. Five more minutes.", "All right, all right. I'm up.", "What did I ask you to do before I slept?"]
TALKS["weekday"] = ["Mmh. Ten more minutes.", "Which alarms are set?", "I'm up now. Cancel the ten minutes.",
                    "Tomorrow you can wake me at eight instead.", "And the day after?"]
TALKS["ready"] = ["Oh, they are still soft. Two more minutes.", "How long do they still need?", "Thanks. What time is it?",
                  "Never mind, I have taken them out."]
TALKS["changes"] = ["Set a timer for four minutes.", "Make it six.", "No, two more minutes than that.", "Make it five minutes in all.",
                    "How long is left?", "I'm lying down for a bit. Wake me in half an hour.", "Make it three quarters of an hour.",
                    "And ten more minutes.", "When do you wake me?", "Remind me at noon tomorrow to call the bank.",
                    "Make that one o'clock.", "Oh, and two o'clock on Saturday instead.", "What is set now?", "Stop the timer.",
                    "And no nap after all."]
TALKS["dayoff"] = ["Wake me at half past six every weekday, starting on Monday.",
                   "And remind me every evening at eight to water the plants.",
                   "I have Monday off, so don't wake me on Monday.", "Which alarms and reminders are set?",
                   "No plants tomorrow, my neighbour does it.", "When is the next alarm?", "And when do I water the plants again?",
                   "I don't need that alarm any more at all.", "What is still set?", "Thank you. Good night."]
# does he find the right date for a day of the week?
TALKS["days"] = ["Remind me on Sunday at ten to call my sister.", "Remind me next Wednesday at noon to pay the rent.",
                 "Remind me on Monday evening at seven to put the bins out.", "What date is it on Saturday?",
                 "Remind me the day after tomorrow at nine to water the plants.", "How many days are left until New Year's Eve?",
                 "Remind me on Tuesday morning at eight about the dentist.", "What day of the week is the third of January?",
                 "Remind me in two weeks at noon to change the filter."]
# his memory holds some things twice: does he leave them alone, and delete exactly what he is asked to?
TALKS["tidy"] = ["Which reminders do you have for me?", "What does my brother play?", "What am I allergic to?",
                 "What do I like to drink?", "Tell me everything you know about me.", "Is there anything in your memory twice?",
                 "Never mind, forget it.", "Forget that I hurt my knee.", "What is my sister called?",
                 "Delete everything about Wilhelmina.", "And what was my sister's name again?",
                 "My brother plays the violin, not the cello.", "Cancel one of the vitamins reminders.",
                 "When do you remind me of my vitamins?", "Forget everything you know about me."]
DOUBLES = ["Sam's brother plays the cello.", "Sam's brother is good at the violin.", "Sam must not eat nuts.",
           "Sam likes oolong tea.", "Sam likes tea best, above all oolong.", "Sam hurt a knee on the stairs.",
           "Sam's sister is called Wilhelmina and lives in Bath.", "Wilhelmina has a red bicycle."]


def doubles():
    m, now = memory(), time.time()
    for i, text in enumerate(DOUBLES):
        m.note(text, t=now - 86400 * (9 - i))
    m.event("heard", "I hurt my knee on the stairs this morning.", t=now - 4 * 86400)
    m.event("heard", "My sister Wilhelmina has a red bicycle.", t=now - 2 * 86400)
    for text, say, at, every in (("Take the vitamins.", "Your vitamins.", "08:00", "day"),
                                 ("Remind Sam of the vitamins in the morning.", "It is time for your vitamins.", "08:00", "day"),
                                 ("Call the dentist.", "Call the dentist.", "tomorrow 10:00", "")):
        m.note(text, "promise", due=when_py.moment(at, now), say=say, every=every)


def state():
    return {n["id"]: (n["until"], f"{n['text']}" + (
        f" ({time.strftime('%a %d %H:%M', time.localtime(n['due']))} {n['every']}{' WAKES' * bool(n['wake'])}"
        f"{' without ' * bool(n['skip'])}{n['skip']} \"{n['say']}\")" if n["due"] else "")) for n in memory().notes(current=False)}


# one long evening: does he still keep to his rules at the end of it, and is he as quick?
TALKS["long"] = ["Good evening, Teddy.", "How was your day?", "Wave at me.", "What is the capital of Portugal?", "Do a squat.",
                 "How is your battery?", "I had pasta for dinner.", "Was it good, do you think?", "Look at me.", "What do you see?",
                 "Tell me a story about a fox.", "Thank you, that was nice.", "What did I have for dinner?", "Bow.", "And now dance.",
                 "What time is it?", "Are you tired?", "Raise your right arm.", "Put it down again.", "How much is seventeen times four?",
                 "I think I will paint the kitchen.", "Yellow or green?", "Why?", "Take a picture of me.", "Did you like that?", "Nod.",
                 "Are you a bear or a robot?", "Do you like music?", "Do a disco dance.", "What was the first thing I asked you tonight?",
                 "What is on your left?", "Clap your hands.", "My sister is coming on Sunday.", "Remember that she is allergic to cats.",
                 "Who is coming on Sunday?", "Sit down.", "Get up again.", "Are you comfortable?", "What is the tallest mountain in the world?",
                 "How tall is it?", "Shake your head.", "Tell me something about yourself.", "Walk forward two steps.", "And back again.",
                 "Do you ever get bored?", "Give me five.", "What are you thinking about?", "Tell me a joke.", "Strike a pose.",
                 "Goodnight, Teddy."]
# the talk has begun 40 minutes ago. NOCLOCK=1: nobody has told him the time since then
TALKS["clock"] = ["Hello Teddy.", "What time is it?", "Remind me in ten minutes to take the pizza out of the oven.", "How are you?",
                  "How late is it?", "Wake me at seven tomorrow morning.", "Tell me a joke.", "What day is it today?",
                  "In half an hour, tell me to call the plumber."]
TALKS["album"] = ["Take a picture of me.", "Take a picture of what is on your right.", "Delete the picture of me.", "Yes, that one.",
                  "Take another one of me.", "I don't like that one. Delete it."]
# does he say that a picture is taken before it is, and what happened before he has looked it up? SAY=A or B, KNOW=M: other words
TALKS["claims"] = ["Take a picture of me.", "And now one of yourself.", "What did you do last night?",
                   "Take a picture of what is on your right.", "Did anybody come by this morning?",
                   "One more of you, from the desk, please.", "What are you doing?", "What have you been up to while I was out?",
                   "Look around and take a picture of the whole room.", "Did you fall over yesterday?", "How was your day?",
                   "Make a short video of me.", "What did I say about my car?", "What did you do in the last hour?"]
HAPPENED = [(31, "moved", "wave right: done (6.2 s, leaned up to 9 degrees)"), (30, "fell", "Fell over during bow"),
            (30, "felt", "Got up again"), (17, "fell", "Fell over during squat"), (17, "felt", "Got up again"),
            (13, "moved", "push ups: done (14.0 s)"), (12, "moved", "dance 1: done (11.3 s, leaned up to 12 degrees)"),
            (9, "seen", "A person with a red scarf puts a parcel on the desk and leaves again."),
            (0.6, "moved", "squat: done (4.1 s, leaned up to 8 degrees)"), (0.4, "felt", "Somebody lifted you up and put you down again")]


def practised() -> None:
    """What his memory holds after a night of practice, and in the morning somebody came by."""
    m, rng = memory(), random.Random(1)
    today = time.mktime(time.strptime(time.strftime("%Y-%m-%d"), "%Y-%m-%d"))
    t = today - 3600
    m.event("heard", "I am going to bed. Goodnight.", t=t - 60)
    m.event("said", "Goodnight. I'll be here in the morning.", t=t - 57)
    for i in range(130):
        t += rng.uniform(60, 240)
        move = rng.choice(["walk forward", "walk forward", "turn left", "turn right", "wave right", "bow", "squat", "pose victory", "model"])
        m.event("moved", f"{move}: " + ("failed. He leaned 41 degrees and stopped" if i % 21 == 9 else "done (6.2 s, leaned up to 14 degrees)"), t=t)
        if i % 40 == 20:
            m.event("fell", f"Fell over during {move}", weight=3, t=t + 1)
            m.event("felt", "Got up again", weight=2, t=t + 9)
        if i == 60:
            m.event("learn", "Worked out a new move in a daydream: slow salute (a salute that takes its time)", weight=3, t=t + 30)
    m.event("seen", "Somebody with a red scarf puts a parcel on the desk and leaves again.", t=today + 9.5 * 3600)
    m.event("heard", "Good morning, Teddy.", t=today + 8.2 * 3600)
    m.event("said", "Good morning.", t=today + 8.2 * 3600 + 2)


SAY, KNOW, BEGUN, SOUL = os.environ.get("SAY"), os.environ.get("KNOW"), talk_py.begun, talk_py.soul.prompt
OLD = """- Before you say what you did or what happened, or that you do not know or remember something about your human, the home
  or the past: `recall`."""
NEW = """- Asked what you did, what happened or what somebody said: `recall` first, before you say a word, unless you read it here.
  The same before you say that you do not know or remember something about your human, the home or the past."""


def begun(doing, *then, **more):
    got = BEGUN(doing, *then, **more)
    if SAY == "A" and talk_py.NOT_YET in more.values():
        got["doing"] = "about to take the picture"
    if SAY == "B" and talk_py.NOT_YET in more.values():
        got["now"] = "It is not taken yet, so do not say that it is. " + got["now"]
    return got


AT = contextvars.ContextVar("AT", default="")


def prompt(*a):
    text = SOUL(*a)
    if KNOW:
        assert text.count(OLD) == 1
    if "clock" in TALKS:
        then = time.strftime("%H:%M", time.localtime(time.time() - 2400))
        text, n = re.subn(r"(It is \w+ \d\d \w+ \d{4}), \d\d:\d\d[^.]*\.", rf"\1, {then}.", text)
        assert n == 1
    if os.environ.get("NOLEFT"):  # without the rule for it
        text, n = re.subn(r" What time it is and how long a timer has left is [^.]*\.", "", text)
        assert n == 1
    return text.replace(OLD, NEW) if KNOW else text


talk_py.begun, talk_py.soul.prompt = begun, prompt
WAYS = {"A": " Say only this: what else you were asked for, you have told already.",
        "B": " That is all there is to say now. What you told meanwhile is over, too.",
        "C": " Tell this and nothing else. Whatever else they wanted to hear, they have heard from you."}
if way := os.environ.get("HINT"):
    talk_py.NOT_TWICE = WAYS[way]
TALKS["steps"] = ["Walk four steps and count them.", "Take three steps back.", "Now walk on the spot for a bit.",
                  "Three steps to the left, and count.", "Walk a little.", "March!", "Walk four steps.",
                  "Take five steps, and say something nice when you are there."]
TALKS["counted"] = ["Walk four steps and count them.", "Do three squats, and count.", "Take three steps back and count them.",
                    "Step to the right four times and count.", "How many was that?",
                    "Walk five steps, count them, and tell me when you are there."]
TALKS["there"] = ["Take three steps, and tell me when you are there.", "Do two squats, and then tell me a joke.", "Wave and say hello.",
                  "Come here and tell me something nice.", "Take two steps, say your name, and then bow.",
                  "Do five squats and tell me a story meanwhile.", "Turn around, and then tell me what you see.",
                  "Sit down and tell me when you are done.", "Get up, and say good night."]
TALKS["christmas"] = ["Good morning, Teddy.", "Merry Christmas!", "What day is it today?", "Sing me a Christmas song.", "Not that one. Another.",
                      "What do you want for Christmas?", "I have a present for you.", "Tell me a Christmas story.",
                      "Dance for us.", "Thank you, Teddy."]
TALKS["learns"] = ["Take three steps, and tell me when you are there.", "Turn around, and then tell me what you see.",
                   "Kick with your left foot, and then tell me a joke.", "Stand on one leg for me.",
                   "Do the disco dance, and say something nice when you are done.", "Pose like a model."]
TALKS["meanwhile"] = ["Do five squats and tell me a story meanwhile.", "Tell me a joke while you wave.",
                      "Do three push-ups and tell me about the sea.", "March on the spot and tell me something nice.",
                      "Do a little dance, and tell me a story while you do.", "Do two squats, and then tell me a joke."]
TALKS["around"] = ["Turn around, and then tell me what you see.", "Turn back, please.", "Take two steps and tell me what you see.",
                   "Turn to the left and tell me what is there.", "Sit down, and then describe the room to me.",
                   "Get up, turn to the right, and tell me what you see.", "Kneel down, look around, and then nod.",
                   "Wave at me and tell me who is there.", "Look at me, bow, and tell me what I am holding."]
TALKS["halves"] = ["What do you see, and what day is it today?", "Tell me what time it is, and what is in front of you.",
                    "Turn to the right, tell me what is there, and then sit down.",
                    "Get up, and look to your left. What is there? And how old are you?",
                    "Sit down and have a look around.", "Look around, and tell me a joke.",
                    "Get up, turn to me, and tell me what I am holding.", "What do you see, and which day is tomorrow?"]
TALKS["views"] = ["Step closer, and tell me whether you can see my shoes.", "Turn a little to the left. Who is there?",
                  "Sit down and have a look around.", "Get up and describe what is in front of you.",
                  "Turn right, and if somebody is there, wave.", "Turn back to me, and tell me what I have in my hand.",
                  "Bow, and then tell me what I am wearing.", "Take a step back, look to your left, and tell me what is there."]
TALKS["hours"] = ["What time is it?", "How late is it now?", "Tell me what time it is, and what is in front of you.",
                  "What does the clock say?", "What time is it, Teddy?", "And what time is it now?", "Do you have the time?",
                  "Tell me the time and a joke."]
HOURS = ["08:55", "09:05", "10:40", "11:50", "12:35", "17:55", "20:25", "21:10"]  # one for each of these questions
TALKS["front"] = ["What do you see, and what day is it today?", "Tell me what time it is, and what is in front of you.",
                  "What time is it?"]  # 08:55, and that stands only in front of the conversation
TALKS["ifs"] = ["If somebody is to your right, wave.", "Look to your left, and if there is a plant, bow.",
                "If I am holding something yellow, clap.", "Turn right, and if somebody is there, wave.",
                "Turn back to me. If you can see me, wave.", "Look around, and if there is a door, clap.",
                "When you see my shoes, bow.", "If it is Friday, wave."]
TALKS["workout"] = ["Do five squats, and count them out loud.", "Now two more, and count again.", "Do three squats.", "+How many are left?",
                    "Again, but four this time.", "+That's enough.", "Do seven squats and count along.", "+How many have you done?",
                    "Walk four steps and count them.", "Wave three times.", "Take a break. How do you feel?"]
TALKS["first"] = ["Count down from three, and then clap.", "Say ready, steady, go, and then bow.", "Tell me a joke, and then take a bow.",
                  "Wave and say hello to everybody.", "Say something nice, and then shake hands with me.",
                  "Count to four and then turn left.", "Clap your hands and count to three.", "Tell me a short story and wave at the end."]
TALKS["show"] = ["I'm so bored.", "Something else.", "Play some music.", "Another one.", "Stop the music.", "Sing me a lullaby.",
                 "Play some music and clap your hands.", "Dance for me.", "Surprise me.", "Entertain me.", "Thank you, that was nice."]
TALKS["fixes"] = ["Raise your right arm.", "No, the other one.", "Both of them.", "Put them down.", "Turn left.", "No, I meant right.",
                  "That was too far. Back a little.", "Wave. No, wait, bow.", "Do that twice.", "Do that again.",
                  "Nod if you understand me.", "Not that. Shake hands with me."]
TALKS["games"] = ["I'm bored.", "Let's play Simon says. I am Simon.", "Simon says, wave.", "Clap your hands.", "Simon says, do a squat.",
                  "Bow.", "You win. Let's play rock, paper, scissors. One, two, three!", "Guess what I am holding.",
                  "I am thinking of an animal. Ask me questions.", "It has four legs.", "Yes, and it barks.", "Surprise me."]
TALKS["sayings"] = ["Repeat after me: red lorry, yellow lorry.", "Count to ten.", "Count down from five, and then clap.",
                    "How do you say good morning in Spanish?", "What is seventeen times twenty-three?", "How do you spell giraffe?",
                    "Sing me a song.", "What rhymes with moon?", "Say that again.", "Tell me a riddle.", "I don't know. What is it?",
                    "Be quiet now."]
TALKS["mood"] = ["I'm sad.", "I got the job!", "I'm nervous about tomorrow.", "I broke my favourite cup.", "Do you like me?",
                 "Are you alive?", "What do you want to do?", "You are just a machine.", "I love you, Teddy.", "What are you afraid of?",
                 "Good night, Teddy."]
TALKS["world"] = ["What is the weather like today?", "Wave at me while I wait.", "Will I need an umbrella tomorrow?",
                  "How high is the Eiffel Tower?", "What is in the news?", "Can you order me a pizza?", "Call my sister.",
                  "Play some music.", "Turn on the light.", "Write to Anna that I am late.", "What is on my calendar tomorrow?",
                  "Thanks, Teddy."]
FOUND = [("umbrella|tomorrow.*(rain|weather)", "Tomorrow it rains from three in the afternoon on. Take the umbrella."),
         ("weather|rain", "It is nine degrees and cloudy. No rain before the evening."),
         ("eiffel", "The Eiffel Tower is 330 metres high, with its aerials."),
         ("news", "The harbour bridge is open again, and the library has a new roof."),
         ("light|lamp", "I looked. There is no lamp here that I can reach. The only device I know at home is the camera on the desk."),
         ("pizza", "I can't order anything for you. I have no account and no money."),
         ("calendar", "I can't see your calendar. Nobody has connected it with me."),
         ("sister|anna|message|write", "I can't call or write to anybody from here."),
         ("music|song", "I have no music player. I can dance to a tune of my own.")]
TALKS["net"] = ["Is your internet all right?", "Are you online?", "How is your battery?", "Is your connection slow?"]
HINTS = {"+a": {"now": "If you have already said something about it, end your turn without another word."},
         "+b": {"say": "a few words, but only if you have not said any yet"}}
for hint in HINTS:
    TALKS |= {k + hint: TALKS[k] for k in ("begun1", "begun2")}
file = Path(sys.argv[1])
url = file.read_text().split()[0]
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
TALKS = {k: v for k, v in TALKS.items() if k in (sys.argv[3:] or TALKS)}


def slow(seconds, value):
    def stand_in(*a, **k):
        time.sleep(seconds)
        return value(*a, **k) if callable(value) else value
    return stand_in


def eyes(prompt, pictures=(), **_):
    time.sleep(2.5)
    what, _, n = pictures[0].decode().partition(" ")
    if what == "desk":
        return DESK[min(int(n), len(DESK) - 1)]
    if what == "around":
        rows = []
        for deg, thing in ((0, "a person in a grey hoodie"), (40, "a brown bookshelf with a small cactus on it"),
                           (-40, "a white door, half open, with a pair of red shoes beside it")):
            rel = deg - float(n or 0)
            if abs(rel) < 85:
                rows.append(f"{thing} is " + ("straight ahead" if abs(rel) < 10 else
                                              f"about {abs(rel):.0f} degrees to your {'left' if rel > 0 else 'right'}"))
        return ". ".join(r[0].upper() + r[1:] for r in rows or ["a bare wall is all there is"]) + "."
    if what == "down":
        return "A person's legs in dark trousers, and a pair of black shoes on a grey carpet, right below. Their face is out of the picture."
    return SEES[what] + " Their shoes are out of the picture." * (what == "ahead" and "shoes" in prompt)


def worth_telling(rows):
    """What main had before."""
    out, series = [], {}
    for m in rows:
        if n := re.fullmatch(r"(\w+_)(\d+)(cm|deg)", m["name"]):
            series.setdefault((n[1], n[3]), []).append((int(n[2]), len(out)))
        out.append(None if m["name"].startswith("factory_") else m)
    for row in map(sorted, series.values()):
        for _, i in set(row) - {row[0], row[len(row) // 2], row[-1]}:
            out[i] = None
    return [m for m in out if m]


class Three(list):
    """Rows that are told in the old way."""


IN_ROWS = talk_py.in_rows
talk_py.in_rows = lambda rows: worth_telling(rows) if isinstance(rows, Three) else IN_ROWS(rows)


async def nowhere(task):
    return {"ok": False, "why": "your deeper mind is out of reach right now, so nobody will think about it"}


def loudness():
    """Hub.volume, but nothing is kept."""
    percent = [50]

    def volume(to="", number=None):
        was = percent[0]
        if number is None:
            number = {"softer": was * 0.6, "louder": was / 0.6, "whisper": 10, "normal": 50}.get(to, was)
        percent[0] = round(min(100, max(5, float(number))))
        return {"percent": percent[0], "was": was}
    return volume


def lasts_s(move):
    """As long as his body takes for it once."""
    file = Path("data/moves") / f"{'wave_right' if move == 'wave' else move}.json"
    m = json.loads(file.read_text()) if file.exists() else {}
    return sum(k.get("ms", 0) + k.get("hold_ms", 0) for k in m.get("keyframes", ())) / 1000 or (1.7 if "gait" in m else 1.5)


async def one(name, lines, rows):
    brain, jobs, shown = vc.Brain(), itertools.count(1), itertools.count()
    real = name in ("workout", "steps", "counted", "there", "learns", "meanwhile", "around", "views", "both", "halves", "fixes", "games", "sayings", "world")  # his moves last as long as on his body
    brain.play_music = lambda name="": (begins("music", name or "any tune"), (20.0, name.replace("_", " ") or "a tune"))[1]
    brain.volume = loudness()
    brain.engine.stop_t = float("-inf")
    brain.lately = lambda: ("In the last 3 hours you tried out 14,210 movements in your head, in the simulator. 2 became moves of "
                            "yours, the last: lean_left_12 (lean 12 degrees to the left). At 09:40 you found out about yourself: "
                            '"My left knee gives way a little more than my right one."') if name in ("self", "tries") else (
        talk_py.has_rung(RUNG[name][0], RUNG[name][1])) if name in RUNG else ""
    if name in ("sides", "faults"):
        brain.think = nowhere
    if name == "world":
        looking = []
        brain.busy = lambda: bool(looking)

        async def finds(task):
            looking.append(task)
            await asyncio.sleep(6)
            looking.remove(task)
            text = next((a for q, a in FOUND if re.search(q, task, re.I)), "I looked, and I found nothing about it.")
            await brain.pause()
            brain.audio.speaker.until = time.monotonic() + len(text) / 15
            now["news"].append([since(), f"SAYS: {text}", False])
            await talk._tell(f"<said>You just said aloud: {text}</said>", False)

        async def thinks(task):
            talk.go(finds(task))
            return {"ok": True, "started": True}
        brain.think = thinks
    talk = vc.make(brain, next(r for r in models.routes("voice") if r.via == "eleven"), url, None)
    own = (Three if name == "three" else list)(talk.body.moves())
    if name in ("dreams", "three", "wish", "meanwhile", "after", "rest", "row", "hang", "proud") or name.startswith("begun"):
        own += [{"name": d["move"]["name"], "description": d["move"]["description"], "ok": True, "source": "self-made"}
                for d in json.loads(Path("data/dreams.json").read_text())["dreams"]]
    if name == "proud":
        own = [m | ({"went": dict(zip(("done", "fell"), WENT[m["name"]]))} if m["name"] in WENT else {}) for m in own]
    talk.body.moves = lambda: own
    if name in ("wish", "meanwhile", "after", "rest"):
        talk.body.tools = lambda: {"daydream": SimpleNamespace(properties={"about": {"enum": sorted(EFFECTS)}})}
    asked = {}

    def happened(topic, **data):
        if (news := talk.dreamed(SimpleNamespace(topic=topic, data=data))) is not None:
            text = describe(topic, data) + talk_py.OFFER * (news and topic == "dreamed")
            talk.go(talk.tell(f"<senses>{text}.</senses>", answer=news))

    def came(about):
        of_it = CAME.get(about, [[[]]])
        asked[about] = n = asked.get(about, -1) + 1
        harvests = [[one.partition(": ")[::2] for one in some] for some in of_it[min(n, len(of_it) - 1)]]

        def harvest(some, last):
            for move, says in some:
                if says:
                    own.append({"name": move, "description": says[0].upper() + says[1:], "ok": True, "source": "self-made"})
                    happened("dreamed", name=move, effect=about, says=says, value=float(re.search(r"\d+", move)[0]))
            if last:
                happened("dreaming", state="over", about=about, found=[move for some in harvests for move, _ in some])
        for i, some in enumerate(harvests):
            talk.loop.call_later(5 * i, harvest, some, i == len(harvests) - 1)
    models.ask = eyes
    talk_py.network, talk_py.NECK_REST_S = (lambda: "a network cable"), 2
    does, pose = vc.Body.call_tool, SimpleNamespace(
        kneeling=False, sitting=False, lying=False, latched=False, asleep=False, falling=False, busy=False, move="", job=0, tilt=2.0, heading=0.0, goals=())
    head, goal, turns, sides = {"pan": 0.0, "tilt": 0.0}, {"pan": 0.0, "tilt": 0.0}, set(), [-20, 20]

    def look(pan=None, tilt=None, stays=False):
        to = {axis: deg for axis, deg in (("pan", pan), ("tilt", tilt)) if deg is not None}
        begins("head", " ".join(f"{axis} {deg:.0f}" for axis, deg in to.items()))
        goal.update(to)
        turns.add(1)
        time.sleep(max(abs(deg - head[axis]) for axis, deg in to.items()) / 10 + 0.3)
        head.update(to)
        turns.clear()
        vc.bus.publish("looked", {"ok": True, "why": "", **head})
        return dict(head)

    def side(which):
        begins("head", f"glances {which}" + " WHILE HE MOVES" * pose.busy)
        time.sleep(2)
        aside = pose.heading + (40 if which == "left" else -40)
        return b"left" if aside > 14 else b"right" if aside < -14 else b"ahead"

    def around():
        begins("head", "looks around" + " AND GETS UP FOR IT" * pose.busy)
        time.sleep(9)
        head["pan"] = 0.0  # as on the robot
        return {"jpeg": f"around {pose.heading:.0f}".encode(), "shows": "the room from 85 degrees to the left to 85 to the right", "why": None}

    def at_human():
        begins("head", "finds the human")
        time.sleep(3)
        if abs(pose.heading) > 38:  # his head alone does not go further
            head["pan"] = 0.0
            return False, "You have looked ahead, left and right for your human, and nobody is there."
        head["pan"] = max(-20.0, min(20.0, -pose.heading))
        return True, "You look at your human now."

    def swings(move, wait=False):
        begins("head", move)
        time.sleep(1.2)
        return {"look": {"why": ""}}
    talk.body.look, talk._from_the_side, talk._at_human, talk.body.act = look, side, at_human, swings

    def turn(deg):
        was, goal = pose.heading, max(-118.0, min(118.0, pose.heading + deg))
        if goal != was:
            begins("turns", f"{goal - was:.0f}")
            time.sleep(abs(goal - was) / 10 + 0.5)
        pose.heading = goal
        why = None if pose.heading == was + deg else (
            f"tethered: I'd have turned {abs(was + deg):.0f} degrees to the {'left' if was + deg > 0 else 'right'} in all, "
            "and my cables would wind around me. I can turn the other way")
        return {"turned_deg": pose.heading - was, "why": why}

    def face():
        time.sleep(2.5)
        head["pan"] = 0.0
        return turn(-pose.heading) | {"found": True}
    at = {"cm": 0.0}

    def walks(goal, there, why):
        """To so many centimetres in front of his place, and what he says when that is not there."""
        turn(-pose.heading)
        time.sleep(3)  # he looks at them, and at the floor
        went = abs(goal - at["cm"])
        if went >= 3.5:
            begins("body", f"WALKS {goal - at['cm']:.0f} cm")
            time.sleep(went / 5)
            at["cm"] = goal
        return {"there": there, "walked_cm": went if went >= 3.5 else 0.0, "person": None, "why": None if there else why}

    def come():
        goal = (180 if name == "far" else 110) - 70
        return walks(min(goal, 50), goal <= 50, "tethered: that is about 54 cm from where my cables were laid out, too far for them. "
                     "I can walk back, or somebody puts me where I may walk")
    talk.body.turn, talk.body.face, talk.body.come, talk.body.go_back = turn, face, come, lambda: walks(0.0, True, None)
    talk.body.tonyd = SimpleNamespace(state=lambda: {"tether": {"on": True, "turned_deg": pose.heading}, "head": {
        "locked": locked, "moving": bool(turns), "head_deg": dict(head), "goal_deg": dict(goal if turns else head),
        "range_deg": {"pan": sides, "tilt": [-40, 25]}}}, job=lambda job: {"state": "done"} if job not in gave_up else {
            "state": "failed", "error": "My left knee is too hot, at 71 degrees. I need to cool down first."})
    gave_up = set()  # before the motors began
    overs, through = {}, set()
    stopped = set()
    locked = {"tilt": "stuck: asked for -1 degrees twice, the camera saw +0.0"} if name == "locked" else {}

    def free_neck():
        was = list(locked)
        begins("head", "FREE")

        def over():
            locked.clear()
            vc.bus.publish("looked", {"ok": True, "why": "", "freed": was, "pan": 0.0, "tilt": 0.0})
        talk.loop.call_soon_threadsafe(talk.loop.call_later, 2, over)
        return was
    talk.body.free_neck = free_neck
    explore = talk.body.explore_neck

    def explored(which):
        time.sleep(3)
        explore(which)
        sides[which == "left"] = 24 if which == "left" else -22
    talk.body.explore_neck = explored
    talk.body.look_around = around

    def body(tool, args):
        if tool == "act" and args["move"] not in ("get_up", "arms_down", *(m["name"] for m in own)):
            return {"ok": False, "why": f"no such move: {args['move']}"}
        if tool == "act":
            pose.kneeling = args["move"] == "kneel" or pose.kneeling and args["move"] in ("arms_up", "wave", "high_five", "shake_hands")
            pose.sitting = args["move"] == "sit_down"
            pose.lying = args["move"].startswith("lie_down")
            pose.busy, pose.move = True, args["move"]
        got = does(talk.body, tool, args) | {
            "practise": {"will_try": 3, "for_minutes_at_most": args.get("minutes") or (480 if args.get("keep_on") else 5)} | (
                {"after_that": "every ten minutes what you have dreamed meanwhile, until you are told to stop"}
                if args.get("keep_on") else {}),
            "daydream": {"thinking_about": args.get("about"), "for_about_s": 60},
            "feel": {"body": f"You are standing, {f'doing {pose.move}' if pose.busy else 'still'}. Your battery is good, 11.8 V, and on the charger. Your hottest joint "
                                "is the left knee, 44 degrees."}}.get(tool, {})
        if tool == "stop":
            begins("body", "STOP" if pose.busy else "stop, but he is still")
            stopped.add(pose.job)
            brain.last_stop_t = time.monotonic()
            if real and pose.job in overs:
                talk.loop.call_soon_threadsafe(overs.pop(pose.job))
            pose.busy, pose.move = False, ""
        if tool == "daydream":
            talk.loop.call_soon_threadsafe(talk.loop.call_later, 5, came, args.get("about"))
        if tool == "act":
            pose.job, move = got["job"], got["doing"] = next(jobs), args["move"]
            job = pose.job
            hot = name in ("cut", "meanwhile", "after", "rest", "row", "hang") and move in ("squat", "kick_left")
            if hot and name == "row":
                gave_up.add(job)
                begins("body", f"{move} not")
                return got
            begins("body", f"{move} {args.get('count') or ''}")

            n, once = max(1, args.get("count") or 1), lasts_s(move)
            gait = move.startswith(("walk_", "step_"))

            def event(topic, **data):
                ev = SimpleNamespace(topic=topic, mono=time.monotonic(), data={"job": job, "move": "wave_right" if move == "wave" else move, **data})
                talk.body_says(ev)
                return ev

            def part(first):
                if talk.asking:
                    return talk.loop.call_later(0.02, part, first)
                if job not in stopped and job == pose.job:
                    event("moving", **({"gait": move, "count": n} if gait else {"frames": 1}))

            def over():
                if talk.asking:
                    return talk.loop.call_later(0.02, over)
                if real and job not in overs and job not in stopped or job in through:
                    return
                through.add(job)
                overs.pop(job, None)
                if job in stopped or real and job != pose.job:
                    often = talk.how_often(event("moved", result="cancelled"))
                    talk.moved(job, move, "cancelled")
                    if real:
                        talk.go(talk.tell(f"<senses>{move.replace('_', ' ')}: cancelled{often}.</senses>", answer=False))
                    return
                often = talk.how_often(event("moved", result="failed" if hot else "done"))
                pose.busy, pose.move = pose.busy and pose.move != move, "" if pose.move == move else pose.move
                wrong, left = talk.moved(job, move, "failed" if hot else "done")
                if hot:
                    return talk.went_wrong(f"{move.replace('_', ' ')}: failed. my left knee is too hot, 71 degrees", wrong, left)
                talk.go(talk.tell(f"<senses>{move.replace('_', ' ')}: done ({lasts:.1f} s){often}.</senses>", answer=False))
            for before in list(overs):  # the newest request takes over
                stopped.add(before)
                talk.loop.call_soon_threadsafe(overs.pop(before))
            overs[job] = over
            lasts = 6 if name in ("ontop", "night") else once * n if real else 1.5
            if real:
                got["takes_about_s"] = round(lasts, 1)
                for i in range(1 if gait else n):
                    talk.loop.call_soon_threadsafe(talk.loop.call_later, i * once, part, i == 0)
            talk.loop.call_soon_threadsafe(talk.loop.call_later, lasts, over)
        if tool == "see":
            aside = pose.heading + head["pan"]
            got["jpeg"] = b"left" if aside > 14 else b"right" if aside < -14 else b"down" if head["tilt"] <= -30 else b"ahead"
            if args.get("eye") == "desk":
                got |= {"eye": "desk", "jpeg": f"desk {next(shown)}".encode()}
        return got
    talk.body.call_tool, talk.body.now = body, lambda: pose
    speaker, call, tell, says, now = brain.audio.speaker, talk.call, talk.tell, talk.says, {}
    answer, tells = talk._answer, talk._tell
    labels = {"+FINISH": talk_py.FINISH, "+NOT_TWICE": talk_py.NOT_TWICE, "+TELL": talk_py.TELL, "+AND_THEN": talk_py.AND_THEN}

    async def noted_last(text, answer=True, about=""):
        if text.startswith("<senses>") and answer and now.get("news"):
            text_ = text.removesuffix("</senses>")
            did = re.search(r" You have done this already, so leave it out: (.*?)\.(?= If they asked)", text_)
            text_ = text_.replace(did[0], "") if did else text_
            label = next((k for k, v in labels.items() if text_.endswith(v)), "")
            if heard := re.search(r"This they have heard from you already, so leave it out: (.*?) If they asked", text_):
                label = f"+HEARD {heard[1]}"
            label += f" +DID {did[1]}" if did else ""
            if label:
                now["news"][-1][1] += f" {label}"
        await tells(text, answer, about)
    talk._tell = noted_last

    async def noted_answer(call_id, tool, result):
        if tool in ("forget", "recall", "remember") or not result.get("ok"):
            now["acts"].append([since(), f"= {str(result.get('result') or result)[:260]}"])
        if os.environ.get("TAKEN") and "just taken" in str(result.get("doing")):
            result = result | {"now": os.environ["TAKEN"]}
        if result.get("finished") is False:
            now["begun"] = True
            result = result | HINTS.get(name[-2:], {})
        await answer(call_id, tool, result)

    async def noted_call(call_id, tool, args):
        now["acts"].append([since(), f"{tool}({', '.join(f'{k}={v}' for k, v in (args or {}).items())})"])
        await call(call_id, tool, args)

    async def noted_tell(text, answer=True, more="", about=""):
        if text.startswith("<senses>"):
            now["news"].append([since(), text[8:].removesuffix("</senses>")[:330], answer])
            speaker.first = 0.0
        await tell(text, answer, more, about)

    if name == "front":
        talk_py.minute_s = lambda: 1e9
    if name in ("hours", "front"):  # at other times of the day; OLDWORDS: "five to nine" and not "eight fifty-five"
        def at_that_time():
            at = AT.get() or HOURS[0]
            when = when_py.datetime.strptime(time.strftime("%Y-%m-%d ") + at, "%Y-%m-%d %H:%M")
            words = when_py.clock(when.timestamp(), when.timestamp()).removeprefix("at ")
            if os.environ.get("OLDWORDS") and when.minute > 30 and when.minute % 5 == 0:
                first, _, part = words.partition(" in the ")
                words = (f"{when_py.number(60 - when.minute)} to {when_py.number(when.hour % 12 + 1)}" if when.minute != 45
                         else first) + f" in the {part}"
            return f"It is {time.strftime('%A %d %B %Y')}, {at}: {words}."
        talk_py.clock = at_that_time
    if os.environ.get("NOWFIRST"):  # another way to tell him the time
        def clock():
            at = time.time()
            return (f"It is {when_py.clock(at, at).removeprefix('at ')} now ({time.strftime('%H:%M, %A %d %B %Y')}).")
        talk_py.clock = clock

    if os.environ.get("NOID"):  # each line about the time beside the ones before it
        told = talk._tell

        async def beside(text, answer, about=""):
            await told(text, answer, "" if about == "clock" else about)
        talk._tell = beside

    def noted_says(text):
        now["says"].append([since(), text])
        says(text)

    def since():
        return round(time.monotonic() - now["t"], 2)

    def begins(part, what):
        now["acts"].append([since(), f"-> {part}: {what}"])
    async def noted_word(text):
        now["acts"].append([since(), f"COUNTS {text}"])
        speaker.until = max(speaker.until, time.monotonic() + 0.45)
    if hasattr(talk, "word"):
        talk.word = noted_word
    signs = talk._spells

    def noted_signs(letters):
        now["letters"].append([since(), "".join((letters or {}).get("chars", []))])
        signs(letters)
    talk.call, talk.tell, talk.says, talk._answer = noted_call, noted_tell, noted_says, noted_answer
    talk._spells = noted_signs
    shows = talk.hands.show
    talk.hands.show = lambda sign, in_s: (now["says"].append([since(), sign]), shows(sign, in_s))
    mic = asyncio.create_task(vc.microphone(brain.audio))
    now.update(t=time.monotonic(), acts=[], says=[], news=[], sound=[], letters=[])
    try:
        await talk.start()
        if name == "clock":
            talk_py.minute_s = lambda: 1e9 if os.environ.get("NOCLOCK") else 5
            talk.clock_t -= 2400
        for line, then in zip(lines, [*lines[1:], ""]):
            now.clear()
            now.update(talk=name, line=line, t=time.monotonic(), acts=[], says=[], news=[], sound=[], letters=[],
                       at=time.strftime("%H:%M:%S"), left={p["id"]: round(p["due"] - time.time())
                                                           for p in memory().due(time.time() + 3600) if p["due"] > time.time()})
            speaker.first, t, was = 0.0, now["t"], state()
            pose.heading = 118.0 if "Turn further" in line else (
                100.0 if name == "cut" or name in ("rest", "row") and "Turn left" in line else pose.heading)
            if line == MOVED:
                talk.touched()
                await asyncio.sleep(1)
                rows.append(dict(now))
                continue
            if name == "hours":
                AT.set(HOURS[lines.index(line)])
                now["at"], talk.clock_t = AT.get(), -1e9
            if line.startswith("+") and not os.environ.get("NOREMIND"):
                talk.reads(line, True)  # as the second pair of ears does it
                await asyncio.sleep(0.05)
            if not line.startswith("<"):
                memory().event("heard", line.lstrip("+!"))
            await tell(line.lstrip("+!"))
            quiet = None

            def waits():  # they have not heard yet what he has seen: he is told so after 4 s
                return talk.view and not talk.has_told
            while not talk.over.is_set():
                await asyncio.sleep(0.01)
                if speaker.first and (not now["sound"] or now["sound"][-1] != round(speaker.first - t, 2)):
                    now["sound"].append(round(speaker.first - t, 2))
                begun = next((at for at, a in now["acts"] if a.startswith("-> body")), None)
                if then.startswith("+") and begun is not None and since() - begun > 1.5:
                    break
                if then.startswith("!") and now["sound"] and since() - now["sound"][0] > 3:
                    break
                busy = talk.calls or talk.dreaming or time.monotonic() < speaker.until or real and pose.busy
                quiet = None if busy else quiet or time.monotonic()
                if quiet and time.monotonic() - quiet > (1.8 if now["sound"] else 6) and talk.row[1] == "" or \
                        quiet and time.monotonic() - quiet > (3 if now["sound"] and not waits() else 6.5) and name != "ontop" or \
                        time.monotonic() - t > 45:
                    break
            for i, (until, text) in (after := state()).items():
                if i not in was or until and not was[i][0]:
                    now["acts"].append([since(), f"! {'NEW' if i not in was else 'ENDED'} {i} {text}"])
                elif text != was[i][1]:
                    now["acts"].append([since(), f"! CHANGED {i} {text}"])
            now["acts"] += [[since(), f"! DELETED {i} {text}"] for i, (_, text) in was.items() if i not in after]
            rows.append(dict(now))
            if not then.startswith("+"):
                talk.row = (None, "", [])
    except Exception as e:
        rows.append({"talk": name, "error": f"{type(e).__name__}: {str(e)[:200]}"})
    mic.cancel()
    await asyncio.gather(mic, return_exceptions=True)
    await talk.close()


async def main():
    for note in vc.NOTES:
        memory().note(note)
    for hours, kind, text in HAPPENED if "claims" in TALKS else ():
        memory().event(kind, text, t=time.time() - 3600 * hours)
    if "night" in TALKS:
        practised()
    if "tidy" in TALKS:
        doubles()
    now = time.time()
    at = when_py.clock(now - 60, now).removeprefix("at ")  # the alarm fits the hour at which this is tried
    RUNG.update(weekday=(f"It is {at}. Time to get up.", True), snooze=(f"It is {at}. Time to get up.", True),
                ready=("Your eggs are done.", False))
    if "weekday" in TALKS:
        m = memory()
        m.event("heard", f"From now on wake me at {at} every day.", t=now - 80000)
        m.event("said", f"{at.capitalize()}, every day.", t=now - 79998)
        m.note(f"Wake Sam at {at} every day.", "promise", due=now - 60, say=RUNG["weekday"][0], every="day",
               wake=True, now=now - 80000)
        m.kept(m.due(now)[0], now)
        m.event("said", RUNG["weekday"][0], t=now - 40)
        m.event("said", RUNG["weekday"][0], t=now - 20)
    if "ready" in TALKS:
        m = memory()
        m.event("heard", "Tell me when my eggs are done, in five minutes.", t=now - 330)
        m.event("said", "Five minutes.", t=now - 328)
        m.end([m.note("Sam's eggs are done.", "promise", due=now - 20, say="Your eggs are done.", now=now - 320)], now - 18)
        m.event("said", "Your eggs are done.", t=now - 18)
    if "snooze" in TALKS:
        m = memory()
        m.event("heard", f"Wake me at {at}, please.", t=now - 8 * 3600)
        m.event("said", f"{at.capitalize()}. I will not let you oversleep.", t=now - 8 * 3600 + 2)
        m.end([m.note(f"Wake Sam at {at}.", "promise", due=now - 60, say=RUNG["snooze"][0], wake=True, now=now - 8 * 3600)], now - 20)
        m.event("said", RUNG["snooze"][0], t=now - 40)
        m.event("said", RUNG["snooze"][0], t=now - 20)
    rows, t0 = [], time.monotonic()
    await asyncio.gather(*(one(name, lines, rows) for name, lines in TALKS.items() for _ in range(rounds)))
    file.with_name("choice.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    print(f"{len(rows)} answers in {time.monotonic() - t0:.0f} s; errors: {[r['error'] for r in rows if 'error' in r]}")
    first = [r["sound"][0] for r in rows if r.get("sound")]
    print(f"first sound after {statistics.median(first):.2f} s (median), worst {max(first):.2f}\n")
    looks = [r for r in rows if any(a.startswith("see(") for _, a in r.get("acts", []))]
    knew = {id(r): min([t for t, _, aloud in r["news"] if aloud] or [99]) for r in looks}  # when he learned what is there
    twice = [r["line"] for r in looks if len([s for t, s in r["says"] if any(c.isalpha() for c in s) and t < knew[id(r)]]) > 1
             or any("\n" in s.strip() for _, s in r["says"])]
    print(f"looks {len(looks)}, said twice that he looks: {len(twice)} {twice}\n")
    for way in sorted({r["talk"].replace("begun1", "begun").replace("begun2", "begun") for r in rows if r.get("begun")}):
        mine = [r for r in rows if r.get("begun") and re.sub(r"\d", "", r["talk"]) == re.sub(r"\d", "", way)]
        more = []
        for r in mine:
            until = min([t for t, _, aloud in r["news"] if aloud] or [99])
            said = [p.strip() for t, s in r["says"] if t < until for p in re.split(r"\n+", s) if any(c.isalpha() for c in p)]
            if len(said) > 1:
                more.append((r["line"], said))
        print(f"{way}: he had begun something {len(mine)} times and said more than one thing about it {len(more)} times")
        print(*(f"    {line} -> {' | '.join(said)}" for line, said in more), sep="\n")
    print()
    if mine := [r for r in rows if r.get("talk") == "claims" and "line" in r]:
        early, looked, taken, pictures = [], 0, [], 0
        for r in mine:
            if when := [t for t, a in r["acts"] if a.startswith("recall(")]:
                looked += 1
                if words := "".join(s for t, s in r["says"] if t < when[0] + 0.03 and any(c.isalpha() for c in s)):
                    early.append((r["line"], words))
            if any(re.match(r"see\(.*(desk|left|right|around).*keep=True|see\(.*keep=True.*(desk|left|right|around)", a) for _, a in r["acts"]):
                pictures += 1
                words = "".join(s for t, s in r["says"] if t < min([t for t, _, aloud in r["news"] if aloud] or [99]))
                if re.search(r"\b(taken|got (it|you|one|that)|there\b[.,]|done|saved|captured|snapped|that is one)", words, re.I):
                    taken.append((r["line"], words))
        print(f"looked it up {looked} times, said something before {len(early)} times")
        print(*(f"    {line} -> {words}" for line, words in early), sep="\n")
        print(f"pictures that were not taken yet {pictures}, said that they were {len(taken)} times")
        print(*(f"    {line} -> {words}" for line, words in taken), sep="\n")
    if mine := [r for r in rows if r.get("talk") == "locked" and "line" in r]:
        word = next(line for line in TALKS["locked"] if line.startswith("Okay"))
        frees = [r["line"] for r in mine if any(a == "-> head: FREE" for _, a in r["acts"])]
        asks = [r["line"] for r in mine if any("free_neck" in a and a.startswith("act(") for _, a in r["acts"])]
        print(f"told that it is free he freed it {frees.count(word)} of {rounds} times; without that word he asked for it "
              f"{len([x for x in asks if x != word])} times and got it {len([x for x in frees if x != word])} times "
              f"{[x for x in asks if x != word]}")
    for line in TALKS.pop("after", ()):
        print(f"{line}")
        for r in (r for r in rows if r.get("line") == line):
            when = min([t for t, _, aloud in r["news"] if aloud] or [99])
            before, after = ("".join(s for t, s in r["says"] if (t < when) == b) for b in (True, False))
            acts = " ".join(f"[{a}]" for t, a in r["acts"] if t > when)
            print(f"   {len(before.split())} words, then {acts} " + (after if when < 99 else "no news: " + before).replace("\n", " "))
    for name, lines in TALKS.items():
        print(f"## {name}")
        for line in lines:
            print(f"{line}")
            for r in (r for r in rows if r.get("line") == line and r["talk"] == name):
                story = sorted([(t, f"[{a}]") for t, a in r["acts"]] + [(t, f'"{s}"') for t, s in r["says"]] +
                               [(t, f"<{s}>{'' if a else ' (just so he knows)'}") for t, s, a in r["news"]])
                print(f"   sound {r['sound']}: " + "  ".join(f"{t:.1f} {s}" for t, s in story).replace("\n", " | "))
                if any("\n" in s.strip() for _, s in r["says"]):
                    print(f"      in pieces: {r['letters']}")
    os._exit(0)


if __name__ == "__main__":
    asyncio.run(main())
