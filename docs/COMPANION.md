# Companion engine: always-on senses, no wake word

Owner's direction (2026-12-09): Tony should behave like a real companion animal. Camera, microphone and body sensors
work passively all the time. He knows when he is being talked to or directed, reacts to what he sees, and notices
when his body is being moved. Wake words and stop words are not separate overrides: the engine handles them. Local
models are **off** by default, and can be switched to **on** (local only) or **fallback**.

Code: `src/tonypi/companion/` (engine, attention, hearing, touch, sight, local_ears) and `src/tonypi/local_models.py`.
The voice service (`src/tonypi/voice/service.py`) hosts the engine. Tests: `tests/test_companion.py`, and the engine
paths in `tests/test_voice.py`.

```
mic (every 20 ms) ──> hearing: noise floor, onsets, habituation, startle ──┐
GPT-Live transcripts ─> attention: who is it for? stop / move intents ─────┤
tonyd state 5 Hz + joints 1 Hz ─> touch: lifted, turned, tilted, limb moved ┼─> CompanionEngine ─> Effects
camera 1 Hz ─> motion diff ─> (rate-limited) cloud look: people, facing, gesture ┘    (voice service)
                                                                    wake voice · stop / unlatch · orient head
                                                                    <attention> note · <senses> notice to L
```

## What replaced what

| Before | Now |
|---|---|
| sherpa-onnx wake word "Tony" started GPT-Live | Any speech onset that stands out from the background reconnects GPT-Live. The 2 s before the onset is held and replayed, so the first words arrive whole. People arriving or waving, and being handled, connect it too. |
| GPT-Live slept after 30 s; only "Tony" woke it | The link disconnects after 60 s idle (`TONYPI_VOICE_IDLE_S`) to save tokens. The senses never sleep, so the next voice reconnects it. |
| Keyword stop: spotter + transcript regex, latched | Stop is an intent in the engine (below). |
| Bridge only if "Tony" was said within 60 s | Bridge only what the engine judged addressed. L gets an `<attention>` note when the engine doubts. |
| Local ASR + Piper always loaded | Loaded only if local models are allowed (`fallback` / `on`). |

## Attention: is this for Tony?

`attention.judge()` sums cues as log-odds, starting from a prior of −1.5. The result is **yes** (p ≥ 0.7), **maybe**
or **no** (p < 0.35). It runs deterministically and instantly on every finished utterance.

- **Name:** called by name at the start or end of the utterance is +3.5. Mentioned anywhere is +1.5. Known
  mishearings (Toni, Tiny, Pony, Ciao) count as the name.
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

L, the flagship brain, receives everything GPT-Live hears and makes the final call. The engine passes on only its
doubt: for maybe/no it steers L's turn, or injects a note, `<attention>… addressed=no (p=0.12: talking to Sarah
−2.5, …)</attention>`. If the words weren't for Tony, L replies `[COMMENTARY]` only, so nothing is spoken. GPT-Live
itself is not asked to judge addressees: an earlier attempt made it delegate nothing (2026-10-29).

## Stop and the latch (safety code, never a model)

- **Moving** (a tonyd job, or body work between moves): a stop at the start of the words so far ("stop", "whoa,
  stop", "Tony, freeze") stops tonyd at once on the partial transcript, with the latch. Background voices count too.
  Safety wins over attention.
- **Idle:** a stop judged *yes* stops tonyd and latches. A doubtful one goes to L like any words, with the note.
- **Startle:** a sudden shout (≥ 26 dB over the floor from quiet, held ≥ 140 ms; servo clicks don't qualify) pauses
  a moving body. It does not latch.
- **Held:** a move that starts while Tony is being handled is paused (no latch). Tony is told "I'm being held".
- **Unlatch:** happens when the owner talks to Tony again. The utterance must be addressed *yes*, come from Tony's own
  mic or local ears or be typed, contain no stop/halt/freeze, and not be the replay of audio held around the stop.
  Phone speech never unlatches.
- **tonyd's own reflexes are unchanged:** latch file, tilt guards, temperature and battery refusals. Stop, battery and
  thermal refusals still win.

## Hearing (no model)

Hearing is an energy voice detector over 20 ms chunks. The noise floor falls fast and rises slowly, and freezes while
someone talks. Muted chunks (half duplex) and Tony's own voice are ignored.

- **Onset:** 9 dB over the floor for 160 ms. The offset comes after 0.6 s of quiet.
- **Habituation:** segments judged *no* teach the engine the background level, for example a TV. After that, an
  onset wakes the voice only if it is 6 dB louder than that background, or if someone is engaged with Tony.
- **Dishabituation:** speech judged *yes* resets the background.

## Touch (no model)

Touch is sensed only while no job runs, and not within 2 s after one ends. Thresholds:

| Event | Detected when |
|---|---|
| lifted / shaken | the accelerometer-only tilt leaves the fused tilt by ≥ 10° for 2 samples |
| tilted | tilt moves ≥ 15° from rest |
| turned | heading moves ≥ 25° |
| limb moved | a servo moves ≥ 30 counts while torque is off; reported as left/right arm/leg |
| set down | still for 2 s after being handled |

Each event wakes the voice, except set-down. It also sends L a rate-limited `<senses>` notice, for example "Someone
is moving my left arm."

## Sight

Every second (`TONYPI_SIGHT_S`), the engine takes a tonyd snapshot, downsizes it to 80×60 grayscale and compares it
with the last frame.

- Frames with a moving head are skipped.
- **Over 6 % changed:** the head turns toward the change (orienting reflex). It doesn't turn while latched or busy,
  and at most once every 3 s.
- **Over 3 % changed:** at most one cloud look every 8 s. The look uses Claude Opus 5.5 (owner's model policy) with
  effort low and a strict JSON schema. It returns the people present (facing, x, distance, gesture), a one-line
  summary and anything notable.
- **A person appears after 90 s with nobody:** the voice wakes and L gets "Someone is here: …".
- **Waving, pointing or beckoning:** the voice wakes and L gets a notice.
- **A dark frame:** L gets "Everything went dark".
- Notices are rate-limited: at least 12 s apart, and 45 s apart for the same kind.

Cloud looks need `ANTHROPIC_API_KEY` in the voice service's environment. Without it, sight is motion-only (orienting
and wake), and L can still `look`/`perceive` itself. `TONYPI_SIGHT_MODEL=none` turns looks off.

## Local models: off | on | fallback

Set with `tonypi-models set off|on|fallback [--apply]`. The setting is stored in
`~/.config/tonypi/local-models.json`, and `TONYPI_LOCAL_MODELS` overrides it.

| Mode | Voice service | Offline agent (LFM3) | tonypi-llm |
|---|---|---|---|
| **off** (default) | Nothing local loads. If GPT-Live fails, it is retried with backoff. Speech for the owner connects the cloud voice, never Piper. | never started by the system | disabled (frees ~3 GB) |
| **on** | Hands over to the offline agent at start. | Tony's brain | enabled |
| **fallback** | After 2 failed GPT-Live starts, the local ears (continuous sherpa ASR, no wake word, judged by the same engine) take requests to L, and Piper answers. If the cloud brain itself fails twice, it switches to the offline agent. | Switches back to live mode once the internet has been up for 60 s | enabled, started on demand |

`--apply` starts or stops `tonypi-llm` and switches the brain unit to match. Provisioning enables `tonypi-llm` only
when the mode isn't off.

## Tuning knobs

| Variable | Default | What it does |
|---|---|---|
| `TONYPI_VOICE_IDLE_S` | 60 | how long the cloud voice stays connected without anything happening |
| `TONYPI_SIGHT_S` | 1.0 | camera motion check interval; 0 turns sight off |
| `TONYPI_TOUCH_JOINTS_S` | 1.0 | joint reads while idle with torque off; 0 turns them off |
| `TONYPI_ORIENT` | 1 | head orienting reflex |
| `TONYPI_STARTLE` | 1 | a shout pauses a moving body |
| `TONYPI_SIGHT_MODEL` | claude-opus-5-5 | cloud look model; `none` turns looks off |

## Not verified yet

- Nothing here has run on the robot yet. The thresholds are first guesses from the October bench numbers: the mic
  floor at max gain, IMU tilt noise, 33 ms joint reads.
- Check the onset and startle levels with `{"op":"record"}` and `status.companion`.
- Check touch events by picking Tony up while idle.
- Check that servo noise during walks doesn't trigger startle.
- The offline agent (`tonypi-agent`, mode `on`) still uses its own "hey Tony" listener. Moving it onto the engine is
  the next step.
