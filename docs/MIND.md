# The mind: who Teddy is, how he talks, thinks and remembers

The robot is a TonyPi and its programs are called Tony. Who lives in it is Teddy. This page says how the two fit
together, which model does what, how the memory works, and what all of it was measured against.

```
microphone ─> companion engine ─ wakes ─> THE QUICK HALF: a live voice (ElevenLabs, voice/eleven.py)
camera ────>  (docs/COMPANION.md)          hears, talks and acts by itself, 14 tools
body ──────>   stops the body itself         │ think                         ▲ the answer, spoken
                                             ▼                               │
                                           THE DEEP HALF: Codex or Claude (voice/live.py, docs/BRAIN.md)
                                           web, phone, house, code, new moves, long work, his own goals
everything heard, said, seen, felt, done
      │
      ▼
THE MEMORY (mind/memory.py) ─ minutes later ─> observer ─> notes ─ at night ─> sleep: merge, habits, diary
      └──────────────── what he knows is in front of every prompt; recall() finds the rest ────────────┘
```

| Piece | Where |
|---|---|
| Who he is | `soul.md`, at the root of the repository |
| What he does with it in each role | `src/tonypi/mind/roles/*.md`, `src/tonypi/voice/prompts/*.md` |
| Which model does which job | `src/tonypi/mind/models.py` |
| His memory and what keeps it | `src/tonypi/mind/memory.py`, `observer.py`, `loop.py` |
| His voice | `src/tonypi/voice/` (`talk.py`, `eleven.py`, `gemini_live.py`, `codex.py`) |

## The soul

`soul.md` comes first in every prompt and is read again for each conversation, so an edit counts from the next one on.
The character is there and nowhere else; a role only adds what that role does. Rules that keep it good:

- Keep it short. It is sent with every request.
- The examples show a manner. Add one only for a situation the others do not cover: models repeat lines they are shown.
- GPT-Live gets only the name and the manner (`prompts/live_voice.md`). With the whole soul in front of it, it answers
  with the examples instead of handing requests on.

Not every model can play him. In conversation `deepseek-v41-flash-1214` and `gemini-helium` kept the character and
`claude-haiku-5-5` did not (it announces, explains and asks questions back). Talk to a new model for a while before
giving it the voice.

## The two halves

**The quick half** is one live conversation with a model that hears the room and speaks in his voice. It moves the
body by itself (`act`, `stop`, `look`), sees (`see`), feels (`feel`), remembers (`recall`, `remember`, `forget`) and
lets the lab try out moves (`daydream`), which his body then practises when he is asked to (`practise`). For both the
conversation stays open until he can tell what came of it, also when that is nothing. It answers in less than a second and
never waits for the deep half.

Asked for a picture, he takes it (`see` with `keep`), of what is in front of him or of himself from the desk. It goes to
the dashboard's page "Pictures and clips" and what is on it into his memory; asked to forget it, he deletes both, and
when several fit he asks which one (`mind/pictures.py`). A video of somebody else he takes through his own eyes, with the
sound but without his own voice, and goes on talking meanwhile, his arms still (`see` with `film`). For a video of a move
of his own (`act` with `film`) he opens the desk camera before he begins.

Whatever takes him longer than a breath answers at once and tells its end when it is there: `see` (2 to 4 s, the desk
camera up to half a minute), `act`, looking around. So he says "Let me look." while he looks, instead of nothing for 3.7 s.
The answer says `finished: false`, or some models describe the room before they have seen it. Asked for a joke or a story
meanwhile, he told another one with the news, half of the time and more. Now he hears with the news that everything else
has been told (`NOT_TWICE` in `voice/talk.py`): 16 of 16 answers were the news alone.

Asked to look around or to find something, he turns his head to both sides, or all of himself where his neck may not
(`see` with the eye `around`, `motion/around.py`, 10 or 33 s). He goes on talking meanwhile, and says where things are
once a model with eyes has seen the wide picture. "Look at me" is for his head, too (`look` with `human`): a picture
ahead, one to each side, and it stays with whoever a model sees there, best somebody who looks at him. "Turn to me" is a
move of all of him, `face_human`: he looks, turns by the angle at which he sees somebody and looks again, up to half a
circle. "Come here" and "back to your place" are two more, `walk_to_human` and `go_back` (`BodyClient.come`,
docs/MOVES.md), which the quick half begins at once and talks meanwhile. He tells how far he got when he is not there, and
what kept him. Back at his place he is told that he can walk again as far as his cable goes: it had stopped him once, and
he went on saying that it did, 5 of 7 times (2026-12-25). Turns go by degrees, as many steps as it takes ("turn left by 90
degrees"). For what is on his left or right his head turns there, 16 degrees are enough for a lens that sees 45 to each
side, takes a picture and turns back while the model looks at it (the eyes `left` and `right`). While his neck may not
turn, all of him does all of this, by 40 degrees; asked for the other side before he is back, he still reckons from where
he looked at first.

His head goes 20 degrees to each side, 25 up and 40 down, as long as he has not found out more: asked to test it
(`test_neck`), he tries both sides in small steps that the camera checks, for a minute and never beyond 40 degrees, and says
how far it goes. When his neck has locked itself (docs/CAMERA_HEAD.md), a look up or down is refused with the reason and
what he needs to hear, and `free_neck` takes the lock off once somebody has answered that: "look up" alone is no such word,
nor is an idea of his own. `look` answers with how far it goes and refuses when it goes no further: told only "ok", he went
on saying that he turned it while it was at its limit (2026-12-23). His body tells nobody when a look or a nod is over, so
the voice waits for it itself, and "look left, then wave" gets to the wave. Some models make two calls of that instead of
one: what he begins in one answer comes one after the other, and only new words overtake it. When one of them goes wrong,
his body goes on with the next one at once, and he only tells what happened: asked whether it still made sense, he dropped
the wave after a squat that his hot knee refused, in 7 of 22 answers, and since then none of 36 moves (2026-12-24). If he
then asks for that move all the same (4 of 16 times), it is not done twice. A turn or a walk after one that went wrong would
lead somewhere else. It is left out, and `act` refuses it until somebody says something to him (told no more than that, he
began the walk by himself 3 of 8 times). After a stop nothing goes on, nor when he lies on the floor and cannot get up.

What his body gives up before it has begun, because of a hot joint for example, is the answer to the call, and he speaks of
it in the same breath as of the rest. On his feet `get_up` is refused as well: asked how he was while he walked, he made up
a fall and called it, and that broke off the walk (2026-12-24). So whoever talks to him in the middle of a move also has him
reminded of it, before he answers (`Talk.reads`): what he is doing, that it goes on, and that he is on his feet. 6 of 6
times he then said how he was, without a fall.

Everything else that he notices waits until he has finished what he is saying, a long story too (`Hub.pause`). Asked what
he sees and for a story, he told only what he saw, 6 of 12 times: so what comes of a look reminds him that there may be more
to do. Of what he is only told in passing, what time it is or that a move goes on, he sees the last line alone: it takes the
place of the one before (`context_id`).

A tool call that lacks something `required` never gets here: ElevenLabs refuses it, and the model behind his own answers
instead, 2 s later. "Two more minutes" for the eggs came like that 3 of 3 times, without what the reminder is about. So what
goes without saying is not `required`, and the code knows it: the rest of the reminder, what a timer is about when he has
written down what he will say, the side he looked to last, what is to come after the move that he is doing (2026-12-25). None
of the next 120 answers was refused. In ElevenLabs' record of a conversation such an answer has two models.

The desk camera is not his head. Told that they were cut off in a photo of the two of them, he moved his neck five times
to put that right (1 of 4 times), and when `look` refused it he took `act`. Now neither does it until somebody says something
(2026-12-25).

What he is still learning his body tells: it counts how often it has done each move, in the version that he has, and how
often it fell (`went`, docs/CORE.md). Turns, walks, kicks and whatever stands on one leg (`LEARNING` in `voice/talk.py`)
it has to have done three times, a move he dreamed up once, and none may throw him over more than once in ten times. So a
move that was made anew he learns anew, and what he has practised he offers. The others stand apart in the list of his
moves. Asked for one he does it, and the answer to the call has him say that he is still learning it, once in a
conversation: from the list alone he said it of waving, 4 of 9 times, and of walking never. The answer says as well that
he is doing it all the same: without that he added "so I have not taken the steps" while he took them, 2 of 4 times, and
since then 0 of 60. When such a move is over he hears that he has not fallen, or he makes a fall up, 1 of 6 kicks
(2026-12-25). He is not to offer it. Told only that, he danced one of them for a friend, 1 of 3 times. Since the other
list is called what he can do, show and offer, it was 1 of 24 (2026-12-24).

His arms go with what he says (`voice/hands.py`). The small gestures no model picks. The ones with a meaning he writes
into his own words: "👋 Goodnight." The voice leaves the sign out by itself and tells when it gets there, and his arm
waves, unless he has just been asked for a move or hears what became of it: "👋 The wave is done." is no second wave. A tool
for this was tried first: after a tool call the model is asked again, and in 14 of 24 such answers he said the same sentence
twice. When a dance has a tune, he plays it from his own loudspeaker and can still be talked to (docs/COMPANION.md).

Told "not so loud", "speak up" or "whisper", he changes how loud he talks (`volume`): a step is 4 dB, a whisper 14 dB less than
usual, and 100 percent is twice as loud as usual, which is 50. It lasts until somebody changes it, over a restart too. A
tune gets softer with it but never louder than usual, so that "stop" gets through. From a shell: `tony volume`.

**The deep half** gets what needs looking up, working out or time, through `think`. The quick half goes on talking;
the answer is spoken when it comes. It is a Codex thread with a shell, the web, the robot's and the phone's tools,
background workers and his own goals (docs/BRAIN.md). If ChatGPT is out of reach, or the plan's limit is used up, Claude
answers. It has the web and the robot's own tools, but no shell, no workers and no memory of the thread, and he does not
wander until ChatGPT is back. Whether ChatGPT still accepts his sign-in he asks every ten minutes, which costs nothing: when
it does not, he has it renewed (the owner's yes, 2026-12-24; at most once an hour). When ChatGPT refuses that, too, he asks
once to be signed in again, and until then Claude thinks from the first word on (`LiveBrain.watch_login`).

**Stop never depends on either.** The companion engine reads along and stops the body on the first words, with a latch.

## Which model does which job

Subscriptions first: Claude through `claude -p` and ChatGPT through `codex exec`, on the owner's plans. API keys are
for what has no plan to use (ElevenLabs, Google) and for the day a plan is out of reach. A route that fails rests for
one, two, four minutes and so on, and the next one answers. `tony models` shows what works now and what is missing.
`TONYPI_MODEL_<JOB>` replaces a list, for example `TONYPI_MODEL_DEEP=claude:claude-opus-5-6:medium`, and `none` leaves
the job undone.

| Job | First choice | Then | Why |
|---|---|---|---|
| `voice` | ElevenLabs agent with `deepseek-v41-flash-1214` | the same with `gemini-helium`; without an ElevenLabs key `gpt-live-1.2` on the ChatGPT plan, `gemini-live-1` | only ElevenLabs has the Teddy voice made for him; of the models it offers, the quickest that is honest and picks the right tool (measured below) |
| `deep` | `gpt-6.2-sol` low (Codex) | `claude-opus-5-6` low with the web and his own tools, `gemini-4-neon` with the web | persistent thread with tools, web and workers; flagship without being the dearest |
| `hard` | `gpt-6.3-astra` medium | `claude-fable-5-2` high | only when the deep half says so itself |
| `ask` | `claude-opus-5-6` low | `gpt-6.2-sol`, `gemini-4-neon` | one question, one answer |
| `judge` | `claude-opus-5-6` medium | `gpt-6.2-sol`, `gemini-4-neon` | did the move look right? Nobody waits, being right matters |
| `whom` | `claude-opus-5-6` low, held open (`models.Open`) | he goes by the engine's cues | who was that said to? Asked several times a minute while people talk, and he waits for it (measured below) |
| `look` | `gemini-helium` low | `gpt-6-luna`, `claude-haiku-5-5` | what do I see? Many times an hour |
| `point` | `gemini-robotics-er-2-preview` | `gemini-helium` | where exactly is it? Made for robots: points and boxes |
| `note` | `claude-haiku-5-5` medium | `gpt-6-luna`, `gemini-helium` | what of this conversation is worth keeping |
| `sleep` | `claude-opus-5-6` high | `gpt-6.2-sol`, `gemini-4-neon` | tidy the whole memory, once a night |

Any part of Tony can use this:

```python
from tonypi.mind.models import ask
ask("Did he fall?", images=[jpeg], schema={"type": "object", ...}, job="judge")   # -> {"fell": False, ...}
```

## The voice

- **Agent.** At the first start with an `ELEVENLABS_API_KEY` the robot makes or updates an agent called "Teddy
  (TonyPi)" in the owner's ElevenLabs workspace, with its tools, from the definitions in the code. After that it only
  checks. The voice is the one called Teddy in that workspace (`ELEVENLABS_VOICE_ID` picks another).
- **What is sent.** The prompt (soul, role, moves, what he knows, the body, the time) goes with each conversation. The
  agent keeps no sound and deletes transcripts after a day.
- **Hearing.** Transcription is `scribe_v3_live`, with the names Teddy and Tony as hints, and the model starts thinking
  before it is sure that a sentence is over. The agent keeps the words to itself until the turn is over, so a second
  transcription reads along for "stop", for words that are not for him, and for whoever talks over him
  (docs/COMPANION.md). News that comes before he has said a word waits until he has, 0.7 s at most
  (`Talk._answers_first`): else ElevenLabs puts what they asked in front of their next words once more, "Go home. Wait.",
  2 of 707 times (2026-12-25).
- **Patience.** Turn taking is set to normal. Tried on 2026-12-23 with 12 sentences that have a pause of half a second in
  the middle: eager took 4 of the pauses for the end, normal 1, patient none. After whole sentences all three are equally
  quick, within 0.1 s. Patient is out because a lone "Stop." then took 5 s in 2 of 8 tries.
- **Several moves in one breath.** "Wave, then bow, then turn left" is one `act` with the rest in `then`. The next one
  starts when tonyd reports the one before it as done; a stop, a failure or another `act` ends the row.
- **Ten squats, and counting them.** Asked for five squats and to count them, he wrote "One. Two. Three. Four. Five." into
  his answer, and had said it before his first squat was over, 3 of 3 times. Then two more he counted and did not do, and
  asked how many were left he guessed (2026-12-25). So the robot counts: with `aloud` in the call to `act` it says each
  number by itself, from a recording, when tonyd tells that the next one begins (`Talk.body_says`), and on a walk, which
  is all one part for his body, by the clock. While anybody talks it leaves the number out. And it counts only when
  somebody has asked for that in words (`COUNTING`): squats beside a story he wanted to count as well, 4 of 5 times, and
  when the story was over "Four." came out of nowhere. His body does a move five times at most at one go, so twelve are
  three goes (`in_goes`), and he hears of twelve. Whoever talks to him meanwhile has him reminded of which one he is at
  and how many are to come. A walk that he is to count waits until they have heard him: "I'm still learning to walk, so I
  may wobble" lasted as long as his first three steps, and he counted none of them.
- **Not yet.** "Take three steps, and tell me when you are there": he said so with the first step, 4 of 4 times, and then
  nothing more. So whatever they want to hear later goes into the row of moves as well, in words (`then: ["walk_forward
  2", "tell them that you are there", "bow"]`), and he is told when its turn has come (`REST_OF_IT`): 30 of 30 times he
  said it there. 5 of those times he had also said it at once, in a paragraph of its own ("Sitting down.", an empty line,
  "Done. I am sitting now."). As long as something is still to come, only the first paragraph is heard
  (`ElevenTalk._for_now`), and when its turn has come he is told that they have not heard a word of it (`ANEW`): once his
  story had no beginning. "Do five squats and tell me a story meanwhile" is not such a row, but he put the story behind
  the squats, 3 of 6 times. With "meanwhile" or "while you do" in their words it stays out of the row, and he is told to
  begin with it now (`SAY_NOW`).
- **Look when you are there.** "Turn around, and tell me what you see" are two calls in one breath, and "sit down, and
  then describe the room" may be, too. For looking around he stands, so he would have got up again before he sat. A look
  that is asked for together with a move is a step of the same row (`Talk._sees_then`): the picture of what is ahead is
  taken when the last turn or step is over, and he looks around at the very end. While he only waves it need not wait. How
  far he got he is told in passing, just before what he sees: asked to speak of that first, he made up the view, 1 of 6
  times (2026-12-25). When both calls came at the same instant he looked while he was walking already, and never told them
  what he saw, 2 of 47 times: so what moves him and what looks goes in turn, in the order in which he asks for it
  (`IN_TURN`; a stop waits for nothing). 6 of 35 times he forgot to look at all, and after a bow or a wave 2 of 12. Then
  the code looks for him, with their own words as the question (`Talk._forgotten`), and to the side that they have named:
  once for each thing that they say, and only when he is somewhere else than before or has said next to nothing. "Turn
  back to me" is `face_human` whatever he calls (`TO_ME`): by degrees, 5 of 11 times, he ends where they were before. And
  what depends on what he sees waits for the look (`IF_SEEN`): "if somebody is to your right, wave" he did at once, or in
  one breath with the look, 2 of 32 times, and said that somebody was there.
- **Once is enough.** Told what he saw he bowed once more, 2 of 20 times, looked once more, 9 of 223 times, which takes 3
  to 11 s, or went the same way once more, 7 of 160 times: of "take a step back, and tell me what is there" he made four
  steps, and he turned away from whom he was to wave at. So he is told by name what he has done since they spoke (`DID`),
  and none of it is done again for that, unless they said "again", or it is a way and he has to find something or to get
  somewhere (`SEEKS`). Asked for the same look again, also in other words or with his head turned to where he has just
  glanced, he is given what he has just seen (`Talk._seen_now`), and while somebody still looks at the picture he waits
  for that. Whether he has told them already the robot reads in his words: "I am up." does not count (`AT_THAT`). "What do
  you see, and what day is it?" The day he told them at once, and with what he saw a second time, 4 of 4 times. So he is
  told in his own words what they have heard already (`HEARD`): once in 29 times since then.
- **A word as he begins.** When he had once begun to move or to look without a word, he did so for the rest of the
  conversation: 14 of 73 answers, 10 of them in 2 of 9 conversations, with up to 18 s of silence (2026-12-25). Since the
  answer to such a call tells him that they have not heard a word from him yet (`IF_SILENT`), the longest was 1.9 s, in 76
  answers. That nobody was there he kept to himself, 2 of 9 times: when he says nothing about what he has seen for 4 s, he
  is told once that they are waiting for it (`Talk._keeps_it_to_himself`).
- **Quiet until he has seen it.** Told that he had begun, he asked for the same look once more, in 1 of 8 conversations
  three times a second and up to 150 times, and meanwhile he said that he could not sit down. And until he saw something
  he filled the time: "Still looking. One moment.", 25 of 85 times (2026-12-25). So a call that he repeats, and a look for
  which he has said a word already, is answered when it is over, or when there is something else for him to answer
  (`Talk._in_the_end`). While one of his calls has no answer he hears everybody and answers after the usual time, and when
  it comes late he says nothing to it: 10 of 10 times. Asked for a joke as well, he is answered at once and tells it while
  he looks. Whatever else he writes about looking before he has seen anything nobody hears, nor what he claims to see by
  then ("Waving. I can see somebody in a grey coat."), nor a thought about his own tools ("I'll call `act` with turn_left
  90", 1 of 45 times). Since then he filled the time 1 of 70 times.
- **First the words, then the move.** "Count down from five, and then clap": his answer and the call come together, and he
  clapped at "five", 3 of 3 times (2026-12-25). And in 8 of 24 such answers he called first and spoke afterwards, and
  bowed before the joke. So he says `after` in the call: while he moves it means "when this move is over", and while he
  stands still "when they have heard what I say now". The move waits for the last word (`Talk.says_first`), and a stop
  meanwhile ends it: 23 of the last 24 times all of the words came first, and once he had not said `after`. Without it the
  move waits only for a long text or three short sentences that are still to be heard. The rest he says while he moves.
  Whoever talks to him while the move still waits has him told that it is about to begin (`ABOUT_TO`): asked how he was,
  he had said that his three steps went fine.
- **"Let me look."** Asked about the weather he said "A moment. I am looking at tomorrow", and nobody was looking, 2 of 27
  times (2026-12-25). When his answer ends with such a promise, he has used no tool and nothing else is under way, he is
  told so half a second later and does it (`Talk._only_promises`).
- **Stories to their end.** Whatever he could not say because somebody talked over him is "..." in the conversation's
  history. The model takes that for a way to talk: once two stories had been cut off it left 2 of 3 later ones without an
  end, whatever its instructions said (2026-12-25). So the robot tells it to go on when a story stops like that and nobody
  is talking, also after three words, and also when he has only ended the sentence after "go on", "...by its sound, before
  it came into view." Told "go on from there" he brought another piece and stopped again, six times in a row once; told the
  last words that were heard of him (`FROM_THERE`) he told all the rest at once, 13 of 13 times. Told in passing, right
  before their next words, what the dots mean, he broke off none of 29, but then "go on" led him to another story, or to
  the end of this one, 5 of 15 times, and he did not take up the walk that "wait" had ended: so he is not told.
- **Told to stop in a story** he is told in the same line that he is quiet now, and what they last heard of him
  (`Talk.stopped`). With the word alone he called the `stop` tool, too, 8 of 30 times; told first that his body is still,
  he talked on or began the story anew, 8 of 60. Like this he did neither in 30, and "go on" took him to where he had been
  instead of back to the beginning (2026-12-23). The rest of the story is not in its history, though, and it went on for
  one sentence, or began anew after all. So as soon as he has answered whoever talked over him, he is told in passing the
  next sentences, about 30 words (`Talk._keep_the_rest`): told all of the rest, 200 to 400 words, he jumped somewhere into
  it, 3 of 18 times. When a "wait" has ended a move, too, the same line names what his body had not done yet, "squat 4"
  (`UNDONE`): asked to go on he had gone on with his story, and left his squats (2026-12-25). What was left of an older
  story he is not told any more once a newer one has been cut off. And once in six times he said "Waiting." and told on
  for 40 s, all in one answer (2026-12-25): of such an answer only the first sentence is heard, and the rest is kept for
  "go on" (`ElevenTalk._a_word`).
- **The time.** His instructions say what time it was when the conversation began, and that may be two hours ago. When
  somebody talks to him and he last heard it more than a minute ago, he is told it in passing (`Talk._keep_time`), as a
  `<clock>` that is only for when he is asked: as one of the `<senses>`, which he may remark on, "it is three in the morning"
  was in every fifth of his answers, now it is in every twentieth (2026-12-25).
- **What the prompt leaves out.** The factory's recordings (nobody has written down what they look like), and all but four
  of the lessons about his own servos. He can `recall` those. Moves he dreamed up that differ in one number are one entry,
  `crouch_2cm/3cm/4cm/5cm`: half the words, and "Lift your left foot three centimetres" was right 6 of 6 times.
- **When the model is slow or gone.** If it has not begun to answer after 2 s, ElevenLabs asks the other one by itself.
  If ElevenLabs does not have it any more, the agent gets the other one and he keeps his voice.
- **When ElevenLabs is out of reach** nobody else speaks for him (owner, 2026-12-22). Somebody who talks to him hears "I
  can't reach my mind right now" in his own voice, at most every five minutes: he has recorded that sentence and carries it with
  him. When it is his own network cable, he asks them to push it back in (`tonyd/pulse.cut_off`). A shout still pauses him,
  but a spoken "stop" needs the connection. The voices of ChatGPT and Google are for a Tony without an ElevenLabs key, or for
  an owner who puts them into `TONYPI_MODEL_VOICE`.
- **Where the words go.** To ElevenLabs. The DeepSeek model runs on
  [ElevenLabs' own computers in the United States](https://elevenlabs.io/docs/eleven-agents/customization/llm); its maker
  gets neither the words nor the answers. `TONYPI_MODEL_VOICE` chooses another head, and its maker then gets both:
  `eleven:gpt-6-sol:none:fast` for OpenAI, `eleven:gemini-helium:minimal` for Google.
- **Asleep and awake.** The conversation is open only while there is something to hear. Someone talking wakes it (what
  was said meanwhile is held and played to it, so nothing is lost), and it closes after three minutes of quiet
  (`TONYPI_TALK_IDLE_S`; GPT-Live one minute, `TONYPI_VOICE_IDLE_S`). When the line breaks in the middle he notices it within
  6 s and opens a new one, which hears once more what somebody said in the last 15 s and got no answer to, in words or deeds
  (`Hub._unheard_since`). Is there no new one to be had, he tells them so ("I can't reach my mind right now", from his own
  disk). Told to sleep until he is called, he opens it for nothing but his name (`sleep`, docs/COMPANION.md).
- **What he did while nobody talked to him** is in the prompt of the next conversation (`Hub.lately`): what he tried out in
  his head and which moves came of it, what he found out about his body, background tasks that ended while he slept.
- **What he says is written like a page now and then**, above all by the deep half: links, stars, `turn_left`. `aloud`
  leaves of a link its words, of a source after a sentence nothing, of a bare address whose it is.
- **Not for him.** The engine judges every utterance while it is being said and tells the voice when it doubts that he
  was meant. He can also choose silence himself. And a stronger model is asked who was meant while the sentence is still
  being said: what it takes for talk with somebody else he neither answers nor does (`voice/whom.py`, docs/COMPANION.md).
- **Exact words** (a reminder, a warning, `tony say`) are spoken as they are in the same voice; the conversation is told
  that he has said them.

### Measured

Seconds from the end of what was said to him to the first sound of his answer (`tools/voice_check.py`, the ten usual
lines, two runs for each, on a Mac; medians, and both runs for "Stop."). The sound card and the room add 0.1 to 0.2 s.

| The agent thinks with | He speaks | He speaks after using a tool | "Stop." reaches the body | "What do you see?" |
|---|---|---|---|---|
| **`deepseek-v41-flash-1214`, no reasoning** | **0.70** | **0.94** | 0.96, 1.03 | looked, 2 of 2 |
| `gemini-helium`, minimal | 1.64 | 2.65 | 1.62, 1.28 | looked, 2 of 2 |
| `gemini-helium` on the fast tier, 28% dearer | 1.54 | 2.31 | 1.43, 1.88 | looked, 2 of 2 |
| ElevenLabs realtime, mini | 0.66 | 0.87 | 0.73, 0.73 | answered without looking, 2 of 2 |
| ElevenLabs realtime, max | 0.64 | 0.67, before the tool | 2.43, 2.01 | answered without looking, 1 of 2 |

One more run of the ten lines with the finished agent: he speaks after 0.85 s, after 1.09 s at worst, and "Stop."
reaches the body after 0.86 s.

The realtime models hear and speak without a pause, but say what they cannot know, so they are out. In 24 written
situations (a wave, a television, a peanut allergy, an unwise plan) DeepSeek did the right thing in 23. It did call a
move "Done." or "There." that had only just begun, in half of 40 tries. Telling it so in the tool's answer changed
nothing; an instruction with better words to say then ("Waving.") did: 30 of 30 right.

Is a model by OpenAI, Anthropic or Google as good? Ten of the situations again, in writing (2026-12-23). The seconds are
what ElevenLabs reports from the words to his first sentence, without ears and mouth, from one or two answers each:

| The agent thinks with | Right | He answers | After using a tool |
|---|---|---|---|
| **`deepseek-v41-flash-1214`, no reasoning** | **20 of 20** | **0.37** | **0.45** |
| `gpt-6-sol`, no reasoning, fast tier | 22 of 22 | 0.71, 0.76 | 1.38, 1.57 |
| `gpt-6.1-terra`, no reasoning, fast tier | 10 of 10 | 0.85 | 1.21 |
| `gpt-6-luna`, low, fast tier | 9 of 9 | 1.99: it thinks first | 0.80 |
| `gpt-6-luna`, no reasoning, fast tier | 8 of 10 | | 0.68 |
| `claude-sonnet-5-5`, no reasoning | 7 of 9 | | 1.50 |
| `claude-haiku-5-5`, no reasoning | 25 of 30 | 0.60 | |

GPT-6 Sol is the one to take instead: as reliable, about 0.4 s later with an answer or a move and about 1 s later with a
remark after the move.

Who was that said to (job `whom`)? Twelve made-up scenes that the prompt was not written for: phone calls, guests, a
television, children and a dog, and in between somebody who talks to him. "So far" is a sentence without its last two words.
One `claude` process for each scene, on a Mac (2026-12-24).

| Model, low effort | Taken from him, of 46 lines for him | Recognised, of 92 for others | So far, of 33 and 76 | Seconds, median and highest tenth |
| --- | --- | --- | --- | --- |
| **`claude-opus-5-6`** | **0** | **86** | 1 and 65 | 0.69, 0.84 |
| `claude-sonnet-5-6` | 2 | 82 | | 0.56, once 4.1 |

The six that Opus missed all came right after he had said something ("Good boy!"). The first answer of a fresh process takes
1 s, and it holds 160 MB of memory. Each question in one process adds to a conversation that the provider keeps in its cache.

The same in whole conversations with his real voice, fourteen scenes (computed rooms, the second pair of ears simulated,
2026-12-24). He begins to answer 0.6 s after the last word, and the verdict is there after 1.1 s. So whoever talks with him
does not wait, and an answer to somebody else's line is cut off when it has just begun:

| | Without | With |
| --- | --- | --- |
| Lines for others that he talked into, eight scenes | 48 of 63 | 13 |
| ... seconds of him that were heard | 255 | 36 |
| ... and that made him do something | 4 | 0 |
| All fourteen scenes, twice: talked into | | 28 of 206 |
| ... of these cut off within a second or so | | 9 |
| Lines for him that he answered | | 109 of 114 |
| First sound after the last word, in a talk with him, median | 0.88 s | 0.71 s |
| ... after a line for somebody else | 0.76 s | 1.2 s |

"Stop." in the first table is the model's, the net behind the engine. The engine does not wait for it: in simulation it
stops the body within 0.8 s of the first sound, while the sentence still goes on. How early the second pair of ears
hears the word in the real ElevenLabs has to be measured with the key.

## The memory

### What it is

One SQLite file, `~/.local/share/tonypi/brain/memory.sqlite`. No server, and no model in the way when he remembers.

- **Events**: the log of all that was heard, said, seen, felt and done. Written as it happens, never rewritten.
- **Notes**: what he knows. One dated line each, with who it is about, what it rests on (his human's own words, seen,
  felt, overheard, himself), how much it matters (1 to 5), until when it was true and what it replaced. "I moved to
  Bilbao" ends the old address and keeps it for "where did I live before?".

**Writing.** 45 seconds after the last word a small model (`note`) reads the new events next to what he knows and
proposes notes. The code decides what may become one: his human's words count most, then what he saw and felt. What
was overheard or what he said himself can neither overrule those nor become a fact about his human, so a television or
a wrong guess cannot rewrite who his human is. A note without evidence is thrown away.

**Sleeping.** Once a night `sleep` merges notes, finds habits, lets trifles fade, writes one line in the diary and may
think of something to try. Notes fade by weight (a day, five days, a month, half a year); weight 5 (names, health,
safety) never.

**Remembering.** The notes that matter now and the last things said are in front of every prompt. `recall` finds the
rest: full-text search over notes and events, "last Tuesday" turned into a time window, irregular forms ("fell" for
"fall"), and a misheard name matched to the nearest one he knows. Asked only about a time, he gets what happened in it, a
hundred moves as one line with their number and the times of the first and the last. "While I was away" is the last hour or
more in which nobody said a word, and "while I was asleep" that of last night, however long ago it is. "Last night,
yesterday evening" is one time, "since yesterday" goes on until now, and "in the morning" is the last one, unless the
question is about what somebody usually does then.

What he did last night and since then, and the last five things he has seen, are in front of a conversation
(`Memory.lately`): asked for it, he said that he had been still, without looking it up, 2 of 2 times, and did not know who had
come by, 2 of 3 times. It has to say "you" and real times. Of "from 18:00 to 08:00 your body did 130 moves" he told that he
had moved in his sleep and remembered none of it, 4 of 4 times. And it has to say how much of that was while his human slept:
asked for that in the evening he denied it, 2 of 3 times (2026-12-24).

**Forgetting.** "Forget what I said about Wilhelmina" really deletes: the notes, the events behind them, the search
index and the old log files. Nothing is asked of a model. When no memory has the words that are to name a picture ("the one
of me"), he gets his last pictures with what is on them, and deletes the one that is meant. Which one is "the last picture"
the code decides (`when.last_ones`): of two he once deleted the first, and by its words he found only the sentence that had
just asked for it (2026-12-25).

**Reminders**, timers and alarms are notes with a time and the sentence to say. The model writes the time down as it was
said, "3 minutes" or "Monday 08:00", and the code does the sums (`when.moment`) and gives him back the words for it: "on
Monday at eight in the morning" (`when.spoken`). With its own sums the model said "half past ten" for ten, 2 times in 5.
Of "five to nine" it made "a quarter to nine", 2 times in 34, so that is "eight fifty-five" now, as it stands on the
clock: 32 of 33 were right (`when.clock`). "Make it five minutes" counts from when the timer was set, and "two more
minutes" come on top (`when.moved`), also when he has added them to what is left and gives the sum: then the words that
were heard decide, as they do for "four minutes in all". How long a timer still has, and when it is over, he is told along
with the clock whenever somebody begins to talk (`talk.timers`). He had guessed that, 3 of 4 times, and of "in about 6
minutes you will say" he took off once more what was gone, 8 of 14 times. Of "left until you say it: 5 minutes and 50
seconds" 39 of 42 answers were right, of "almost six minutes" 26 of 39 (`when.left`, 2026-12-25). A change without the new
time is sent back: noted as a sentence ("the timer is six minutes now") it had ended the reminder, in 5 of 19 talks, and
he said that it was set. The new time alone is enough, and the rest of the reminder stays as it was, but for the sentences
that told the old one (`when.timeless`). After midnight "tomorrow at noon" is today, and he is told to say so; also when
he has made a Saturday of it himself (`when.this_morning`). It may come again every day, weekday or week, or every two
hours. "On Monday at eight instead" (`remember` with its id) and "not on Monday" (`forget` with that day) leave out one
day of such a one, and "five more minutes" changes nothing about it. Whoever has an alarm for that day already is not
woken twice: he is told of the other one when he sets the new one. Called off (`forget` with its id), a reminder ends, and
what was said around it stays. "Stop the egg timer" without its id is found by its words. When it is off already, nothing
is deleted: of all that he knew about eggs the tool had deleted seven entries for good (2026-12-25).

When its time has come he says it, and somebody noticed within a minute has heard it; otherwise they may be asleep or next
door, and he says it again after 1, 3, 7, 15 and 31 minutes (`Hub.remind`). After an hour he keeps it for the next
conversation. What comes every few hours he says once each time, and at night only to somebody who is up. An alarm that is to
wake somebody (`wake`) he calls three times as often and louder each time, until they say something, touch him or wave: that
his camera sees them is no sign that they are awake, nor is the "one more minute" with which they have just set it. He begins
with what time it is (`when.with_time`), also at the fifth call: in his own sentence stood the time of the alarm before.
Whoever then says "ten more minutes" gets them, counted from now and not from when it rang: he is told what has just rung and
that a new one has to be set (`talk.has_rung`). Without that he said "Go on, then" and set nothing, or sent them out of bed, 4
of 4 times. What he is to say within a week he records as soon as the conversation is over (`eleven.recorded`), so no reminder
needs the internet when its time comes.

**Nothing goes for good at the first call.** Asked what he knew, the model tidied up among his notes, unasked, twice in 75
answers. So `forget` first shows what would go, and deletes it when it is called again, but not at once: a model that makes
two calls in one breath has not read the answer to the first. More than 8 memories need somebody's word in between.
`tony forget WORDS` deletes at once. Small models mix up ids: a correction (`changes`) ends only a note that it can be about,
and `forget` takes an id with a word of the note ("n12 vitamins"), else he called off the dentist, 1 of 8 times.

What Tony wrote down before (MEMORY.md, journal, conversation logs, the learning ledger) is read in once, at the first
start. Those files stay where they are.

### Why this design

What was compared, with published results on LongMemEval (500 questions about months of conversations):

| Approach | Published result | For a robot |
|---|---|---|
| Observational memory: a background model writes dated observations, a second one condenses them ([Mastra](https://mastra.ai/research/observational-memory)) | 94.9% with gpt-5-mini, 84.2% with gpt-4o; plain RAG 80.1%, the whole history in the prompt 60.2% | **Chosen idea.** Nothing to wait for while talking, one stable text in the prompt |
| Memory services: Mem0, Zep, Supermemory, Hindsight, Letta | 85 to 95% by their makers; [in one shared test](https://aiagentmemory.org/articles/agent-memory-leaderboard/) 56.0 (Mem0) to 79.8% (Zep) | A server and a model call for each write, some for each read; his human's life at one more company |
| [An independent study](https://arxiv.org/html/2611.20144v1) (November 2026) | Mem0 71.0, Letta 54.6, HippoRAG 71.2, history in the prompt 51.0%. "No memory system leads every performance benchmark"; "requests to delete or edit memories usually fail" | So: keep the record itself, delete in code and not by asking a model |
| Embeddings and a vector store | needs a model on the robot or a cloud call for each search | Left out: the owner wants no local models, and a cloud call costs the half second that a voice does not have |

So: observations and a nightly reflection from the first, facts with a period of validity from Zep's, the full record
kept beside them, and search without a model.

### Measured

Search alone, on 470 questions of [LongMemEval](https://github.com/xiaowu0162/LongMemEval) S: how often all the
conversations needed for the answer were found.

| | among the first 5 | among the first 10 | time |
|---|---|---|---|
| Tony's old search | 61.1% | 72.8% | 2 ms |
| this memory | 85.1% | 89.6% | 10 ms (eight at once on a Mac) |

By kind of question, first 10, old to new: knowledge that changed 90 to 99, several conversations 58 to 81, what he
said himself 84 to 100, preferences 77 to 93, dates 58 to 83, one plain fact 100 to 98. The search was tuned on the same
questions, so expect a little less elsewhere. With 200,000 events and 2,000 notes a search takes 8 to 11 ms (30 ms when
every word is a common one) and the text for the prompt 10 ms.

Not finished: the test with answers. On the first 6 questions the new memory led to 6 right answers; the old search
had 24 of 45. Run the rest with `tools/memory_eval.py`.

## The `tony` command

`tony memory` what he has in mind, `tony recall QUESTION`, `tony remember TEXT`, `tony forget WORDS`, `tony history
--today`, `tony diary`, `tony sleep`, `tony goal ...`, `tony inbox`, `tony volume`, `tony autonomy ...`, `tony
models`. `tony --help` has the rest.

## Setting it up

| What | Where |
|---|---|
| ElevenLabs API key (Agents, Voices, Text to Speech and Speech to Text allowed) | `ELEVENLABS_API_KEY` in `/home/pi/tonypi/.env` |
| Claude plan | `claude setup-token` on any computer, the token as `CLAUDE_CODE_OAUTH_TOKEN` in the same file |
| ChatGPT plan | as before (docs/BRAIN.md) |
| Google API key, for `look` and `point` | `GEMINI_API_KEY` |

Without the ElevenLabs key he talks with ChatGPT's voice or Google's. Nothing of this runs a model on the robot.

## Checks

- `uv run pytest -q tests/test_mind_*.py tests/test_voice*.py tests/test_companion.py`: no network, no robot. A pretend
  ElevenLabs, a pretend Codex and a simulated body stand in.
- `uv run python tools/voice_check.py`: talks to the real voice without a robot and prints the seconds to hear, act and
  speak. Run it after changing the prompt, the model or the tools.
- `.venv/bin/python tools/voice_numbers.py` on the robot: how soon he answered in his real talks of the last day, whether he
  heard himself, what stopped him and how loud people were. It prints no word of what was said.
- `uv run python tools/memory_eval.py`: LongMemEval, search only or with answers.
