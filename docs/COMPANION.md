# Companion engine: always-on senses, no wake word

This is how he notices. What he does with it, his voice, mind and memory: docs/MIND.md.

Owner's direction (2026-12-09): Tony should behave like a real companion animal. Camera, microphone and body sensors
work passively all the time. He knows when he is being talked to or directed, reacts to what he sees, and notices
when his body is being moved. Wake words and stop words are not separate overrides: the engine handles them. Local
models are **off** by default, and can be switched to **on** (local only) or **fallback**.

Code: `src/tonypi/companion/` (engine, attention, hearing, sight, local_ears) and `src/tonypi/local_models.py`. Touch
is felt by tonyd itself (`tonyd/touch.py`) and comes as `felt.*` events (docs/CORE.md). The voice service
(`src/tonypi/voice/service.py`) hosts the engine. Tests: `tests/test_companion.py`, and the engine paths in
`tests/test_voice.py`.

```
mic (every 20 ms) ──> hearing: noise floor, onsets, habituation, startle ──┐
words, while being said ─> attention: who is it for? stop / move intents ──┤
tonyd: felt.lifted, tilted, turned, limb_moved; held ──────────────────────┼─> CompanionEngine ─> Effects
camera 1 Hz ─> motion diff ─> (rate-limited) cloud look: people, facing, gesture ┘   (voice service)
                                                                    wake voice · stop / unlatch · orient head
                                                                    <attention> note · <senses> notice to the voice
```

## What replaced what

| Before | Now |
|---|---|
| sherpa-onnx wake word "Tony" started GPT-Live | Any speech onset that stands out from the background wakes the voice; while his motors run, the first words do. The 2 s before that are held and replayed, so the first words arrive whole. People arriving or waving, and being handled, wake it too. |
| GPT-Live slept after 30 s; only "Tony" woke it | The voice sleeps after 3 minutes with nothing going on (`TONYPI_TALK_IDLE_S`; GPT-Live after 60 s, `TONYPI_VOICE_IDLE_S`). The senses never sleep, so the next words wake it. |
| Keyword stop: spotter + transcript regex, latched | Stop is an intent in the engine (below). |
| Bridge only if "Tony" was said within 60 s | Bridge only what the engine judged addressed. L gets an `<attention>` note when the engine doubts. |
| Local ASR + Piper always loaded | Loaded only if local models are allowed (`fallback` / `on`). |

## Attention: is this for Tony?

`attention.judge()` sums cues as log-odds, starting from a prior of −1.5. The result is **yes** (p ≥ 0.7), **maybe**
or **no** (p < 0.35). It runs deterministically and instantly on every finished utterance, and already on the first
three words of one that is still being said, so the doubt reaches the voice before it answers.

- **Name:** called by name at the start or end of a sentence is +3.5. Mentioned in a question or with a "you" is +1.5.
  Known mishearings (Toni, Tiny, Pony, Ciao; Teddie, Eddie, Ready) count as the name. Teddy, Teddy Pie and Tony are his.
- **Conversation:**
  - Answering Tony's question: up to +3.5 for 25 s.
  - Right after Tony spoke: up to +2.5 for 12 s.
  - Ongoing addressed exchange: up to +2.3 for 30 s.
  - As loud as whoever has talked to him in the last three minutes, give or take 6 dB: +0.7.
  - The owner typed a request in the last minute: +0.8.
- **Sight:**
  - Someone facing the camera: up to +1.8 for 8 s.
  - Someone in view: up to +0.6.
  - Gestured at Tony: +1.
- **Touch:** being handled in the last 15 s: +1.
- **Language:**
  - A robot-verb imperative ("walk", "turn", "wave", "come", …): +2.5.
  - "Can you turn…", "I want you to turn…": +2.4.
  - A question to "you": +1.
  - "you" anywhere: +0.5.
- **Against:**
  - Another name used as a vocative ("Sarah, …"): −2.5.
  - Talk about him ("Teddy is new here"), without a "you", a question or something to do: −1.5. About somebody who is only
    "he": −0.8.
  - A sentence that nobody finished: −1.5, unless it calls him or tells him to do something. The ears at ElevenLabs write no
    full stop after it.
  - A long monologue: −1.5, but not when it says "you" and is as loud as whoever talks to him.
  - A single word: −1.
  - As loud as the habituated background: −1.
  - Background talk for over a minute: −1.
  - Faint speech: −0.5.

The voice hears everything and makes the final call, and the engine learns from it: when he answers words that it took
for background talk, or does something about them, they were for him, and what it had concluded from them is taken back
(`on_answered`; in his first long talk it had doubted 16 of 31 sentences). It passes on only its doubt, as a line in the
conversation:
`<attention>… addressed=no (p=0.12: talking to Sarah −2.5, …)</attention>`. A voice with a head of its own then stays
silent if the words weren't for him. In a test with his real voice's model he answered 106 of 108 sentences that were for
him, none of 17 that he had been told the doubt about, and still 40 of 100 that were for others. Told to use `skip_turn` he
often wrote that name down as his answer, and said it aloud; told to call the tool and write no word, never. With GPT-Live
the note goes to L, which answers `[COMMENTARY]` only, so nothing is spoken; GPT-Live itself is not asked to judge: an
earlier attempt made it delegate nothing (2026-10-29).

**A second opinion** (`voice/whom.py`, only for his own voice at ElevenLabs). 40 of 100 is too many, and whoever talks has to
be quick rather than clever. So a stronger model, Claude on his owner's plan, is asked nothing but how likely the last line
was for him, from 0 to 100. It gets what he hears and what he says and does (the prompt: `mind/roles/whom.md`; what was
measured: docs/MIND.md). Below 20 the line was for somebody else.

- It takes 0.6 s, and he answers sooner. So it is asked from the fifth word on, again with every four more, and when the
  sentence is over, unless no word has come on top. When it says no while people are still talking, he is told so and stays
  silent by himself.
- Whoever talks with him never waits for it. When the no comes a moment too late (within 2.5 s), he falls silent. Only after
  a line that was for somebody else, or when he has been told a doubt, what he says and does waits for the verdict, 1.2 s at
  most. When the beginning of the line is clearly for him, 50 or more, that is enough. After 1.2 s the verdict on the
  beginning has to do, whatever it is, and without one he may answer.
- What he would have said to somebody else's line nobody hears, his tools answer that nobody told him to, the memory keeps the
  line as `to_me: false`, and the engine knows that people talk to each other: it does not greet into that. A move that he had
  begun before the verdict goes on, and he just knows how it ended. What would last waits for it: to remember, to forget, to
  go to sleep, to talk louder.
- One line for him makes it his turn, whatever else was said. When he was told a doubt and the verdict is that he was meant, he
  is told that too. After a line for somebody else he may go on keeping quiet (3 of 57 times). So after a doubt, and after such
  a line when this one is clearly for him, he gets the words once more if nothing has come from him for a second.
- His name and the stop words need no opinion, the tool `stop` is never held back, and neither the latch nor what stops his
  body knows of any of this.
- When nobody can tell (Claude is not signed in, the plan is used up, no answer for 5 s) the cues above decide alone.
  `TONYPI_MODEL_WHOM=none` turns it off.

## Stop and the latch (safety code, never a model)

- **Where the words come from.** GPT-Live and Google's voice tell the words while they are being said. An ElevenLabs
  agent tells them only when the turn is over, 1.2 to 1.9 s after "Stop." (measured). So a second pair of ears reads
  along (`eleven.read_along`: live transcription, `scribe_v3_live`) while his body moves, with or without a conversation,
  and as long as an ElevenLabs conversation is open. It costs $0.28 an hour of listening. Without its key or a
  network, and in the moment before it is connected, the voice's own words and the `stop` tool remain.
- **Moving** (a tonyd job, or body work between moves): a stop at the start of the words so far ("stop", "whoa,
  stop", "Tony, freeze"; "wait" and "hold on" too) stops tonyd at once on the partial transcript, with the latch, about
  a third of a second after the word. Background voices count too.
  Safety wins over attention. For 3 s after a pause without a latch (below) he counts as moving: the word may come a
  moment after the shout.
- **While he talks** his own voice fills his microphone: on the robot it is 54 dB over the quiet room. So the
  conversation gets silence, and only the second pair of ears hears on, with his voice taken out (`voice/echo.py`). A
  stop counts as ever, and for a "wait", or two words and more that are meant for him, he stops talking too. When whoever
  it is has finished, the conversation is told in words what they said. From the sound, cut out of his own, it did not
  understand one of eight lone "Stop."s: it heard "Small." or nothing, and he told the next story (2026-12-23). Any other
  single word ("yes") waits until he has finished. If a television was heard in the last ten minutes, or people
  talked to each other in the last half minute, only his name, a stop or a command interrupts him.
- **His own words**, should his ears make them out, are recognised by comparing them with what he is saying
  (`LiveBrain.own_words`). One or two words are his when he is just saying them, or when exactly these are among the last six
  of the line before. (Compared with his whole story, somebody's "Wait." was his own "waits", and he talked on.) Three and
  more may be misheard, and those at the place where he is in his sentence more than others (`Talk.near`).
- **A quick answer.** The microphone stays closed until 0.45 s after his last word, because the room still rings with it.
  Whoever begins to talk in that time, or just before it, the second pair of ears hears all the same, and the conversation
  is told in words what they said. As sound it brought back the end of his own last sentence, twice in his first long
  talk, and he answered himself (2026-12-23). With the real voice in a simulated room 94 of 96 such answers arrive whole,
  single words 32 of 32, and in 32 sentences that nobody answered he never heard himself. What he says to that is heard at
  once, because every answer has a higher number than the one before (`ElevenTalk.fresh`): of an interruption the agent
  tells only while it still talks. While his servos run nobody can tell whether somebody else is talking, so there he
  hears nothing until such a word would have been read: 127 of 128 short answers got an answer back, half of them within
  0.9 s, all within 1.2 s. Without the second pair of ears whoever it is is played to him from the first word
  (`echo.others_since`), but not while his arms move, whose noise could be anybody, and not within 30 s of a stop: words
  from before it must not come after it and lift its latch.
- **How his voice is taken out:** a filter learns the way from his loudspeaker to his microphone and subtracts it, and a
  gate holds back what it cannot learn. Whenever his sound card is opened he hisses for three seconds, as softly as a
  breath: from that the filter learns the room. From his answers alone it needs about ten, and until then he hears
  himself and answers that. In simulated rooms with six test voices talking into his short answers, 15 to 25 dB quieter
  than he is, a recogniser made out 95 to 97 % of their words in the first three answers and 85 to 91 % in later ones;
  without the hiss it was 19 % in the first three. Over a long story it was 75 % while the room changed and 69 % beside
  noisy servos, and 4 % with WebRTC's canceller (2026-12-23). A microphone that clips spoils it, so its gain is low, and
  goes down by another 4 dB should he still be too loud for it.
- **While somebody holds him**, turns him or puts him down, the way back to his microphone is another one from word to
  word, and that filter never catches up. In long talks (2026-12-23) he heard himself, broke off his own
  sentences and answered himself, and a word of his own came back as "Stop". So a second, much smaller filter (`Follower`)
  learns within a tenth of a second what has changed. In simulated rooms, moved, held or with a hand over his speaker, he
  heard words of his own in 58 of 72 answers, with it in none of 108 (standing still 4 of 24, now 1 of 36). Of what others
  say meanwhile 20 to 29 % of the words arrive, before 15 to 18 %, and 80 % as before while he stands still. A stop is
  one of the words that can get lost then: a shout pauses him all the same. In his own ears it is not measured yet.
- **His music.** To a dance that has a tune (`motion/tunes.py`) he plays it himself, from the event `moving` until the
  move is over, he falls or is stopped (`Hub.play_along`). It runs beside his voice and gets softer while he talks. For
  his ears it is the same as his voice: the conversation gets silence, the second pair of ears hears on, and he is told in
  words what somebody says, while he dances on. Without that pair of ears he dances in silence. He plays it at a third of
  the loudness it was written with: beside noisy servos a recogniser made out 54 of 76 calls to stop through it, at full
  loudness 32, and without a tune all of them (six test voices in a simulated room, 2026-12-24). The dances that he makes
  up himself have tunes too, and those let no fewer through (23 to 26 of 37, the disco 21). Writing one takes half a
  second here, and he would have begun by then: so they are written when the service starts and whenever he has made up a
  dance. Asked for music alone he plays one of them without the dance, or a song of his music box, in turns (`play_tune`,
  `Hub.play_music`). The music box (`voice/songs.py`) has seven old songs that belong to nobody, from Brahms' lullaby to
  Jingle Bells, computed note by note like the tunes, and each can be asked for by name (`play_lullaby`). It is there
  because he does not sing: asked to, he said so in his own dry way and left it at that.
- **Idle:** a stop judged *yes* stops tonyd and latches. A doubtful one goes to the voice like any words, with the note.
- **Startle:** a shout (≥ 48 dB over the floor, held ≥ 140 ms; servo clicks don't qualify) pauses a moving body. It
  does not latch, and he is told that a sound startled him, not that somebody told him to stop. It counts while he talks
  or plays a tune, too: what his filters leave of himself is never that loud (at most 44 dB in 384 answers in simulated
  rooms, moved, held or covered, and 31 dB of a tune). A sudden sound that is
  only as loud as talk (≥ 26 dB, from quiet) is somebody who says "and then bow", a laugh or a knock: it stops nothing
  while the second pair of ears is connected, for that hears a "stop" (owner, 2026-12-23: "only stop, wait and shouts").
  Without it he pauses at once. Getting up after a fall he does not pause, because half way up he would only fall again;
  the word "stop" holds him there too. The 48 dB are a guess: every sentence, and every sound that startled him, is
  logged with how loud it was for so long (`companion: heard … 'db': 36`).
- **Held:** a move that starts while Tony is being handled is paused (no latch). Tony is told "I'm being held".
- **Unlatch:** happens when the owner talks to Tony again. The utterance must be addressed *yes*, come from Tony's own
  mic or local ears or be typed, contain no stop/halt/freeze, and not be the replay of audio held around the stop.
  Phone speech never unlatches.
- **tonyd's own reflexes are unchanged:** latch file, tilt guards, temperature and battery refusals. Stop, battery and
  thermal refusals still win.

## Hearing (no model)

Hearing is an energy voice detector over 20 ms chunks. The noise floor falls fast and rises slowly, and freezes while
someone talks. What comes in while Tony talks himself is ignored here.

- **Onset:** 9 dB over the floor for 160 ms. The offset comes after 0.6 s of quiet.
- **His own motors** sound like somebody talking, and nearly every move opened a conversation (2026-12-24). While they are on,
  and half a second longer, no sound does. The second pair of ears reads along then anyway, and the first words that seem to be
  for him open it, a single word only if it is his name, a stop or a command. When nobody reads along 1.2 s after such a
  sound (no key, no network), it counts after all. Whether somebody is in the middle of a sentence, words alone tell him then,
  too. The last words of a conversation that has just ended do not open the next one.
- **Habituation:** segments judged *no* teach the engine the background level, for example a TV. After that, an
  onset wakes the voice only if it is 6 dB louder than that background, or if someone is engaged with Tony. Words to
  somebody else by name and talk about him do not count for it: whoever says them is in the room, and next they may say
  something to him.
- **Dishabituation:** speech judged *yes* resets the background.
- **When it is his turn** the agent at ElevenLabs decides, 0.5 to 0.7 s after a sentence and after most single words.
  After "Stop." and some others it waits up to 7 s for the rest of the sentence. So when the second pair of ears has a
  finished word or two, and 0.6 s later nothing more, the agent gets 7 s of quiet at once and has the word 1.1 s after
  its end (`Talk.no_more`). A single word said into his own sentence it gets once that is over, and the quiet after it.
  Only "Wait." still takes it 5 s, whatever it gets. A stop never waits for the agent.
  A whole sentence that is a question he answers after 0.6 to 0.9 s. After a statement or a request the answer is there as
  early, and the agent holds it back, with some voices for up to 2.2 s. So when nobody has gone on 0.9 s after the last word,
  it gets a second and a half of quiet. With two voices that sound like people (2026-12-24, 28 lines each) 4 of 26 answers
  then came later than after 1.2 s instead of 9, the last one after 1.5 s instead of 2.5, and he cut into 6 of 20 pauses, as
  before. Quiet after 0.7 s gained little more, and he cut into 9 of 20. While people talk to each other he leaves it.
- **Half a sentence** has no full stop: the ears at ElevenLabs write one only when it is over. What was said over his own
  voice, and he is told in words, waits a second for its other half. He used to get both halves, one by one, and answered
  each of them.

## Touch (no model)

tonyd feels it (`tonyd/touch.py`): lifted, tilted, turned, a limb moved while the motors are off, set down again. Each
event wakes the voice, except set-down, and reaches it as a rate-limited `<senses>` line, for example "Someone is
moving my left arm." `held` in the body's state says that he is in somebody's hands. For two minutes after that his arms
do not talk along and he does not look up by himself (`engine.handled`): somebody may be setting a pose. Asked to stand like
that from now on he keeps it (the voice's tool `keep_stance`), and when hands move him after that he learns it, or he would
take the next "stand like this" for the pose he has kept already.

What is wrong with his body (`warn`: battery, charger, heat, camera, neck, a fall, his computer went off) he says when
somebody is there who can help: seen, heard talking to him or felt in the last 150 s, and nobody in the middle of a
sentence. Until then it waits, the newest of each kind with its time. He does not talk into an empty room at night. Each
is a line of its own that says what he has noticed and whom to tell: run together with something else, he took "I'd rather
not walk around" for what his human wanted.

## Sight

Every second (`TONYPI_SIGHT_S`), the engine takes a tonyd snapshot, downsizes it to 80×60 grayscale and compares it
with the last frame.

- Frames with a moving head are skipped.
- **Over 6 % changed:** the head turns toward the change (orienting reflex). Off by default: the neck gets stuck when it
  is turned one way too often (owner, 2026-12-22).
- **Over 3 % changed:** a cloud look, at most one every 8 s with Google's model, one a minute through a subscription.
  The model is the `look` job in `mind/models.py`, with a strict JSON schema. It returns the people present (facing,
  x, distance, a gesture at him), a one-line summary, and whether there is one of four things that he speaks up about: an
  animal, something that fell over or broke, somebody in danger, something held up to him. The same thing is no news for ten
  minutes. People who come and go, sit, work or talk are nothing: asked in its own words the model found everybody notable,
  and he remarked three times in two minutes that somebody walked by.
- **Somebody arrives:** the voice wakes and gets "Someone is here: …". That is somebody who comes after 5 minutes in
  which a look has shown nobody, or after half an hour without such a look. Whoever is there when the program starts,
  whoever is talking to him, and legs under a desk that move again after a while, are no arrival. Two minutes after he
  last saw somebody and nothing has moved since, he looks once more whether they are still there.
- **Somebody talks to him:** after the first words that may be for him he looks up at them (20 degrees, in the neck's
  small checked steps), and ahead again when the conversation is over. He does it once, not while his body is busy, held,
  lying or stopped, and a head that was turned for something else stays where it is (`Hub.look_up`).
- **Waving, pointing or beckoning:** the voice wakes and gets a notice.
- **A dark frame:** "Everything went dark", but not while he moves or lies on the floor.
- Notices are rate-limited: at least 12 s apart, and 45 s apart for the same kind. For half a minute after words that were
  not for him he only knows about it and says nothing: people are talking to each other. A wave he always answers.

With no model to look, sight is motion only, and he can still `see` when asked.

## Asleep until he is called

Told to go to sleep until somebody calls him, to hibernate or to leave everybody alone for a while (the voice's tool
`sleep`, `Hub.fall_asleep`), he says goodnight, and after 4 s without another word the conversation ends. From then on
only his name wakes him. Whenever somebody talks, a second pair of ears listens for it until nobody has talked for 1.5 s,
and nothing else is asked, looked at or said: no conversation, no model that looks at what moves, no remarks, no warnings,
no wandering. "Tony is asleep" and "goodnight, Teddy" do not wake him, "Teddy, are you there?" and something typed to him
do. What came to an end meanwhile he tells then. Only what he was asked to remind somebody of he still says. It lasts
over a restart (`asleep.json`), and needs the key for ElevenLabs: without it he would not hear his name, and refuses.

## Local models: off | on | fallback

Set with `tonypi-models set off|on|fallback [--apply]`. The setting is stored in
`~/.config/tonypi/local-models.json`, and `TONYPI_LOCAL_MODELS` overrides it.

| Mode | Voice service | Offline agent (LFM3) | tonypi-llm |
|---|---|---|---|
| **off** (default) | Nothing local loads. A voice that fails is retried with backoff, then the next one is tried. Speech for the owner uses a cloud voice, never Piper. | never started by the system | disabled (frees ~3 GB) |
| **on** | Hands over to the offline agent at start. | Tony's brain | enabled |
| **fallback** | After 2 failed starts of the voice, the local ears (continuous sherpa ASR, no wake word, judged by the same engine) take requests to L, and Piper answers. If the cloud brain itself fails twice, it switches to the offline agent. | Switches back to live mode once the internet has been up for 60 s | enabled, started on demand |

`--apply` starts or stops `tonypi-llm` and switches the brain unit to match. Provisioning enables `tonypi-llm` only
when the mode isn't off.

## Tuning knobs

| Variable | Default | What it does |
|---|---|---|
| `TONYPI_TALK_IDLE_S` | 180 | how long the voice stays connected without anything happening |
| `TONYPI_VOICE_IDLE_S` | 60 | the same for GPT-Live |
| `TONYPI_SIGHT_S` | 1.0 | camera motion check interval; 0 turns sight off |
| `TONYPI_ORIENT` | 0 | head orienting reflex |
| `TONYPI_STARTLE` | 1 | a shout pauses a moving body |
| `TONYPI_MODEL_LOOK` | see `mind/models.py` | which models look, best first |

## Not verified yet

He has lived with this since 2026-12-23. Hearing, the judgement, stops, touch and what he sees have shown in long talks what
was wrong with them, and that is cured above. Still open:

- How loud a shout is in his own ears (`companion: heard … 'db'` in his log).
- Hearing from farther away than two metres.
- The offline agent (`tonypi-agent`, mode `on`) still uses its own "hey Tony" listener.
