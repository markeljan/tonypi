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
| sherpa-onnx wake word "Tony" started GPT-Live | Any speech onset that stands out from the background wakes the voice. The 2 s before the onset is held and replayed, so the first words arrive whole. People arriving or waving, and being handled, wake it too. |
| GPT-Live slept after 30 s; only "Tony" woke it | The voice sleeps after 3 minutes with nothing going on (`TONYPI_TALK_IDLE_S`; GPT-Live after 60 s, `TONYPI_VOICE_IDLE_S`). The senses never sleep, so the next words wake it. |
| Keyword stop: spotter + transcript regex, latched | Stop is an intent in the engine (below). |
| Bridge only if "Tony" was said within 60 s | Bridge only what the engine judged addressed. L gets an `<attention>` note when the engine doubts. |
| Local ASR + Piper always loaded | Loaded only if local models are allowed (`fallback` / `on`). |

## Attention: is this for Tony?

`attention.judge()` sums cues as log-odds, starting from a prior of −1.5. The result is **yes** (p ≥ 0.7), **maybe**
or **no** (p < 0.35). It runs deterministically and instantly on every finished utterance, and already on the first
three words of one that is still being said, so the doubt reaches the voice before it answers.

- **Name:** called by name at the start or end of the utterance is +3.5. Mentioned anywhere is +1.5. Known
  mishearings (Toni, Tiny, Pony, Ciao; Teddie, Eddie, Ready) count as the name. Teddy and Tony are both his.
- **Conversation:**
  - Answering Tony's question: up to +3.5 for 25 s.
  - Right after Tony spoke: up to +2.5 for 12 s.
  - Ongoing addressed exchange: up to +2.3 for 30 s.
  - The owner typed a request in the last minute: +0.8.
- **Sight:**
  - Someone facing the camera: up to +1.8 for 8 s.
  - Someone in view: up to +0.6.
  - Gestured at Tony: +1.
- **Touch:** being handled in the last 15 s: +1.
- **Language:**
  - A robot-verb imperative ("walk", "turn", "wave", "come", …): +2.5.
  - "Can you turn…": +2.4.
  - A question to "you": +1.
  - "you" anywhere: +0.5.
- **Against:**
  - Another name used as a vocative ("Sarah, …"): −2.5.
  - A long monologue: −1.5.
  - A single word: −1.
  - As loud as the habituated background: −1.
  - Background talk for over a minute: −1.
  - Faint speech: −0.5.

The voice hears everything and makes the final call. The engine passes on only its doubt, as a line in the conversation:
`<attention>… addressed=no (p=0.12: talking to Sarah −2.5, …)</attention>`. A voice with a head of its own then stays
silent if the words weren't for him. With GPT-Live the note goes to L, which answers `[COMMENTARY]` only, so nothing is
spoken; GPT-Live itself is not asked to judge: an earlier attempt made it delegate nothing (2026-10-29).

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
  single word ("yes") waits until he has finished and is then played to it. His own words, should his ears make them out,
  are recognised by comparing them with what he is saying. If a television was heard in the last ten minutes, only his
  name, a stop or a command interrupts him.
- **A quick answer.** The microphone stays closed until 0.45 s after his last word, because the room still rings with it.
  Whoever begins to talk in that time, or just before it, is played to the conversation from the first word
  (`echo.others_since`: there is clearly more to be heard than he leaves behind). In simulated rooms, of an answer that
  begins within 0.4 s of his last word 98 % of the words arrive (39 % before), and in 120 sentences that nobody answered
  he never heard himself. While his arms move their noise could be anybody, so then it is as before. Nor within 30 s of a
  stop: words from before it must not come after it and lift its latch.
- **How his voice is taken out:** a filter learns the way from his loudspeaker to his microphone and subtracts it, and a
  gate holds back what it cannot learn. Whenever his sound card is opened he hisses for three seconds, as softly as a
  breath: from that the filter learns the room. From his answers alone it needs about ten, and until then he hears
  himself and answers that. In simulated rooms with six test voices talking into his short answers, 15 to 25 dB quieter
  than he is, a recogniser made out 95 to 97 % of their words in the first three answers and 85 to 91 % in later ones;
  without the hiss it was 19 % in the first three. Over a long story it was 75 % while the room changed and 69 % beside
  noisy servos, and 4 % with WebRTC's canceller (2026-12-23). A microphone that clips spoils it, so its gain is low, and
  goes down by another 4 dB should he still be too loud for it. In his own ears it is not measured yet.
- **Idle:** a stop judged *yes* stops tonyd and latches. A doubtful one goes to the voice like any words, with the note.
- **Startle:** a shout (≥ 48 dB over the floor, held ≥ 140 ms; servo clicks don't qualify) pauses a moving body. It
  does not latch, and he is told that a sound startled him, not that somebody told him to stop. A sudden sound that is
  only as loud as talk (≥ 26 dB, from quiet) is mostly somebody who says "and then bow": while the second pair of ears is
  connected the words decide, and he pauses only when none came within 1.2 s. Without it he pauses at once. Getting up
  after a fall he does not pause, because half way up he would only fall again; the word "stop" holds him there too.
  The 48 dB are a guess: every sentence is logged with how loud it was for so long (`companion: heard … 'db': 36`).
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
- **Habituation:** segments judged *no* teach the engine the background level, for example a TV. After that, an
  onset wakes the voice only if it is 6 dB louder than that background, or if someone is engaged with Tony.
- **Dishabituation:** speech judged *yes* resets the background.
- **When it is his turn** the agent at ElevenLabs decides, 0.5 to 0.7 s after a sentence and after most single words.
  After "Stop." and some others it waits up to 7 s for the rest of the sentence. So when the second pair of ears has a
  finished word or two, and 0.6 s later nothing more, the agent gets 7 s of quiet at once and has the word 1.1 s after
  its end (`Talk.no_more`). A single word said into his own sentence it gets once that is over, and the quiet after it.
  Only "Wait." still takes it 5 s, whatever it gets. A stop never waits for the agent.

## Touch (no model)

tonyd feels it (`tonyd/touch.py`): lifted, tilted, turned, a limb moved while the motors are off, set down again. Each
event wakes the voice, except set-down, and reaches it as a rate-limited `<senses>` line, for example "Someone is
moving my left arm." `held` in the body's state says that he is in somebody's hands.

What is wrong with his body (`warn`: battery, charger, heat, camera, neck, a fall, his computer went off) he says when
somebody is there who can help: seen, heard talking to him or felt in the last 150 s, and nobody in the middle of a
sentence. Until then it waits, the newest of each kind with its time. He does not talk into an empty room at night.

## Sight

Every second (`TONYPI_SIGHT_S`), the engine takes a tonyd snapshot, downsizes it to 80×60 grayscale and compares it
with the last frame.

- Frames with a moving head are skipped.
- **Over 6 % changed:** the head turns toward the change (orienting reflex). Off by default: the neck gets stuck when it
  is turned one way too often (owner, 2026-12-22).
- **Over 3 % changed:** a cloud look, at most one every 8 s with Google's model, one a minute through a subscription.
  The model is the `look` job in `mind/models.py`, with a strict JSON schema. It returns the people present (facing,
  x, distance, gesture), a one-line summary and anything notable.
- **Somebody arrives:** the voice wakes and gets "Someone is here: …". That is somebody who comes after 5 minutes in
  which a look has shown nobody, or after half an hour without such a look. Whoever is there when the program starts,
  whoever is talking to him, and legs under a desk that move again after a while, are no arrival. Two minutes after he
  last saw somebody and nothing has moved since, he looks once more whether they are still there.
- **Somebody talks to him:** after the first words that may be for him he looks up at them (20 degrees, in the neck's
  small checked steps), and ahead again when the conversation is over. He does it once, not while his body is busy, held,
  lying or stopped, and a head that was turned for something else stays where it is (`Hub.look_up`).
- **Waving, pointing or beckoning:** the voice wakes and gets a notice.
- **A dark frame:** "Everything went dark".
- Notices are rate-limited: at least 12 s apart, and 45 s apart for the same kind.

With no model to look, sight is motion only, and he can still `see` when asked.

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
| `TONYPI_STARTLE` | 1 | a shout or a bang pauses a moving body |
| `TONYPI_MODEL_LOOK` | see `mind/models.py` | which models look, best first |

## Not verified yet

- Nothing here has run on the robot yet. The thresholds are first guesses from the October bench numbers: the mic
  floor at max gain, IMU tilt noise, 33 ms joint reads.
- Check the onset and startle levels with `{"op":"record"}` and `status.companion`.
- Check touch events by picking Tony up while idle.
- Check that servo noise during walks doesn't trigger startle.
- The offline agent (`tonypi-agent`, mode `on`) still uses its own "hey Tony" listener. Moving it onto the engine is
  the next step.
