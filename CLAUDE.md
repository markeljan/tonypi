# TonyPi — project brain

Hiwonder TonyPi humanoid (16 bus servos + 2 PWM head servos) on a Raspberry Pi 5 8 GB, rebuilt from scratch
on Raspberry Pi OS Lite 64-bit (trixie) with one user (`pi`). This repo replaces all Hiwonder software.
Goal: a self-thinking, self-improving humanoid that hears, sees, controls and learns its own body, upgrades its own
code, uses the owner's iPhone and AI tools, and works on its own goals when told to wander. The robot and its programs are
called Tony; who lives in it is **Teddy** (`soul.md`), and he answers to both names.
**Agents:** Codex (the deep half of his mind) reads `AGENTS.md`, not this file: the root `AGENTS.md` is his self-model and
indexes the nested `AGENTS.md` files, `docs/MIND.md` (soul, voice, models, memory) and `docs/BRAIN.md` (runbook). This file
is the full hardware/service reference for Claude Code and for Teddy when he needs a detail.

## Hard rules
- **One process owns `/dev/ttyAMA0`: `tonyd`** (`tonypi.hal.board.Board` opens it exclusively; a second open fails with EBUSY). tonyd also owns the camera. Everything else acts through its socket (`core.client.BodyClient`) or the MCP server, and reads the body, the camera and events from shared memory (docs/CORE.md).
- **Library motions first** (owner's direction, 2026-10-31): everyday agents choose validated named motions and
  composites through `move`, `turn`, `go`, `posture`, `get_up`, `gesture`, `look`, `look_around`, `perceive`, `say`, `stop`,
  `status`, `run_skill`.
  No joint-angle invention outside the Motion Lab and no silent fallback to shell/socket authoring. The owner
  explicitly requests learning/practice/calibration before opening the separate `TONYPI_MCP_PROFILE=learning` server.
- **Self-made moves only through the Motion Lab** (owner's direction, 2026-12-10; docs/MOTION_LAB.md): an LLM may
  design, run and save its own joint-space moves, but every body run is simulated in MuJoCo from the measured pose
  first and must pass the lab gate (tilt, ground/self contact, torque, speed, final pose, travel) plus the preflight
  (latch, battery, temperature, posture, pose drift, calibration digest). Never send lab-designed frames any other way.
- Fine control stays behind tonyd's reflexes. New candidates require calibrated servo-limit checks, simulation and
  exact-content library verification before everyday promotion. Model evidence and supervised hardware evidence
  remain separate. Source provenance does not establish real-world reliability.
- `stop` never depends on an LLM. Fall detection → recovery → resume belongs in tonyd; an LLM must not implement
  an alternate low-level recovery loop. If that runtime capability is unavailable, report it rather than claim it.
  Stop, battery and thermal refusals always win; a stopped robot never gets up until the owner asks for movement.
- **Safety posture** (owner's direction, 2026-10-30): Tony lives on the floor. Falling is allowed and expected while
  learning ("it is built to fall on its own and won't be damaged"); recovery is `get_up`, then continue. Trials use
  `guard_tilt_deg` (gaits 40, balance/new poses 30). Never ask the owner about setup, clearance, observers or fixtures:
  verify with sensors (IMU tilt/yaw, joints, head camera at tilt −40, phone). Real limits: stop reflex + latch, servo
  temperature (pause body work at ≥70 °C), battery < 10.9 V = no body work, the irreversible list (reboot, EEPROM
  `servo_calibrate`, deleting user data, auth, network/boot) and safety code (`src/tonypi/tonyd/`, the voice stop
  reflex) need the owner's yes.
- Servo **temperature**: limit is 85 °C (servo self-protects). Measured up to 80 °C after ~1 h of holding a pose on 2026-10-28 (elbows 6/14 hottest at 78–80, right leg 66–76). **Torque is off whenever idle** (any pose, standing included: it carries no load and holds the pose limp); a thermal stop unloads instead of standing.
- **Memory** (8 GB, 2 GB zram, no PSI): the Pi froze once (2026-10-29) with llama-server + several Claude Code sessions
  + harness Node/Hermes jobs. `earlyoom` (`provision/files/earlyoom.default`) kills dev/harness jobs first, then the
  largest process (llama-server, `Restart=always`); tonyd (OOMScoreAdjust −900), voice, agent and MCP (−500) are never chosen.
  Check `free -m` before anything big (second llama-server, builds) and run it under `flock /run/lock/tonypi-robot.lock`.
- **Hang recovery**: the `watchdog` daemon (`provision/files/watchdog.conf`, real-time, owns `/dev/watchdog`; systemd's
  RuntimeWatchdog is off) reboots the Pi if sshd stops answering for 3 min, and the hardware resets it 15 s after the
  daemon itself stalls. When the last boot didn't end cleanly, `tonypi-bootcheck.service` tells him so
  (a `warn` event) and saves the end of that boot's log to `/var/log/tonypi/crash-*.log`. Journal is persistent;
  earlyoom logs memory every minute; `psi=1` enables `/proc/pressure`. tonyd's `pulse.csv` (user dir) has a row a minute
  about battery, heat, memory and network. `tonypi-net.service` (only where the owner turned it on) mends the Pi 5's
  network port when it stops sending without a trace; without it, pull the cable and plug it in again (docs/CORE.md).
- No `sudo chmod 777` hacks. Access is via groups (dialout, gpio, i2c, video, audio) + `provision/files/99-tonypi.rules`.

## Hardware facts (verified live 2026-10-28 with `tools/bench.py`)
- Controller: STM32 board on `/dev/ttyAMA0` @ 1,000,000 8N1 (needs `dtparam=uart0=on`; no serial console).
- Frame: `AA 55 FUNC LEN DATA CRC8` — CRC-8/MAXIM over FUNC,LEN,DATA. FUNC: 0 SYS, 1 LED, 2 BUZZER, 4 PWM servo, 5 bus servo, 6 KEY, 7 IMU, 11 RGB. See `src/tonypi/hal/proto.py`.
- IMU: streamed automatically at **~102 Hz** (dt p50 9.8 ms), `<6f` = accel in **g** (|a|≈0.975), gyro in **deg/s**. Its zero
  points (≈ -1.05, 2.8, -0.37) drift by several deg/s as he warms up, and its y axis (pitch) comes only in **steps of 15.6 deg/s**
  (`proto.GYRO_STEP`; x and z are fine). The accelerometer's z axis reads about 0.05 g too high, as if he leaned 3° further
  forward; when he has lain still on his back and on his face he knows it exactly (`accelerometer.json` in the user dir).
  `tonyd/senses.py` copes with all three; the emulated board does the same.
  **Upright standing ⇒ gravity ≈ -X** (ax ≈ -0.96 g). Old fall logic: `atan2(ax, az)`; ≈0° face-down, ≈180° on back.
- Battery: board pushes SYS frames (~10 Hz), 11.56 V measured (3S LiPo, ~12.6 V full; set low-voltage stop ≈ 10.5 V, verify).
- Bus servos 1–16 respond; 17/18 absent (no grippers). Per-servo read ≈ 2.8 ms; **all 16 positions in 33 ms (~30 Hz)**.
  EEPROM offsets match `config/robot.yaml` deviations. Angle limits 0–1000 on all. torque_state=1 when holding.
- Torque: **0x0B = unload (off), 0x0C = load (on)**, READ 0x0D reports 0/1 (verified on servo 7, 2026-10-28). Any MOVE re-enables torque. `Board.torque(ids, on)`.
- Lying orientation: on its back ⇒ az ≈ -0.97 g (`stand_up_back`), verified 2026-10-28; face-down assumed az > 0.
- Lights: RGB pixels via FUNC 11 can be set off; a red and a blue LED stay lit (power/status, not switchable).
- Buzzer: `AA 55 02` `<HHHH` freq, on_ms, off_ms, repeat. **off_ms=0 = stays on forever**; `Board.beep` clamps it, `Board.buzzer_off()` sends all zeros.
- Head PWM: ch1 tilt (1500 centre, 1081 look-down), ch2 pan (1466 centre). Readback works.
- Camera: UVC icSpring (`/dev/v4l/by-id/usb-icSpring_icspring_camera-video-index0`, usually `/dev/video0`), YUYV 640×480 only, ≤30 fps;
  intrinsics in `data/camera_calibration.npz`. It dropped off USB once (2026-10-29) until the cable was reseated; tonyd retries every 3 s.
- Audio: USB "PnP Audio Device" (JMTek 0c76:161f) speaker + mic. WonderEcho voice module on CH340 `/dev/ttyUSB0` (optional).
- I2C-1 bus is empty (no sonar/ToF fitted). Pi GPIO25/23 are board keys, GPIO16/26 LEDs.
- Power: EEPROM `PSU_MAX_CURRENT=5000`, `usb_max_current_enable=1` (robot board power).

## Joint map (learning reference; `src/tonypi/config/robot.yaml`)
L/R: 1/9 ankle roll · 2/10 ankle pitch · 3/11 knee · 4/12 hip pitch · 5/13 hip roll · 6/14 elbow · 7/15 shoulder roll · 8/16 shoulder pitch.
Positions 0–1000, 500 = centre, ≈0.24°/count. Stand pose in robot.yaml. Right shoulder roll (servo 15) is 200 in every stand pose (owner-tuned; `stand`/`stand_slow`
were 160 from the factory files until 2026-10-29, which pulled the right arm out after every turn/walk).

## Motion library
docs/MOVES.md has every move, how it was made and how sure we are of it. Everyday moves are the files in `data/moves/`
(Motion Lab format, simulator degrees): `stand`, `rest`, `kneel` (both hands free, legs off), `sit_down`, `lie_down`,
`lie_down_front`, a get-up from each of them, seven walks and turns, 52 gestures (wave, bow, squat, kicks, punches,
`dance`, `dance_disco` with a tune from `motion/tunes.py`, `high_five`, `shake_hands` ...), `push_ups`, 10 small ones
for while he talks (`talk_*`), 13 poses for photos, `model`, which goes through six of them, and `one_leg_left` /
`one_leg_right` (he balances on that leg for 5 s). tonyd plays one only while it carries `verified` for exactly its
content, so after any change: `tonypi-lab check --write data/moves/<name>.json` (64 random worlds, on carpets like
his), and all of them after a correction of the simulator. Walks are steered from the IMU while they run (`motion/gait.py`), and a move with `"balance"` balances with the
ankles of the legs that carry him (`motion/balance.py`: kicks, whatever stands on one leg, the end of every get-up,
dances, squats and bows).
`data/original/` holds Hiwonder's 116 official moves (MIT, with their notice; results in `data/original_moves.json`);
they are material to learn from, not everyday moves. The 23 other recordings from the old Hiwonder image are not
covered by that licence: they live on the robot (`~/.local/share/tonypi/factory-motions/`, docs/FACTORY_MOTIONS.md)
and stay out of Git, like everything in `data/motions/`.

## Architecture (rebuilt 2026-12-22; docs/CORE.md has the picture, the numbers and every event)
```
tonyd      the body: reflexes, moves, 100 Hz senses, camera     ← only process on ttyAMA0 and the camera
core       shared memory (BodyFeed, Eye), events (bus), BodyClient: what every brain plugs into
lab        the one simulator (MuJoCo): gate for self-made moves, twin beside every real move, dashboard :8770
dreamer    tries out moves in the simulator on idle time and keeps what works (tonypi-dream.service)
mcp        the robot's MCP server (:8765), thin: tonyd, the lab, home
voice      ears, mouth and the quick half of the mind; behind it the deep half (docs/MIND.md, docs/BRAIN.md)
mind       who he is (soul.md), which model does which job, and the memory: for every part of Tony
```
Try anything on a simulated Tony first: `TONYPI_RUN_DIR=/tmp/tonypi-sim uv run python -m tonypi.tonyd.server --sim` is the
real daemon on an emulated controller board (`hal/emulator.py`) with a body in MuJoCo. `tools/latency.py` measures it.

## tonyd (body daemon, `tonypi-tonyd.service`, since M1 2026-10-29)
`src/tonypi/tonyd/` — the only process on `/dev/ttyAMA0` and the camera. **Stop it (`sudo systemctl stop tonypi-tonyd`)
before `tools/bench.py`** or anything else that opens the board.
- Socket `/run/tonypi/tonyd.sock`, JSON lines (`tonypi.tonyd.client.TonydClient`). Everyday: `act {move, count, wait}`,
  `moves`, `stop {latch}`, `unlatch`, `state`, `head`, `relax`, `job`, `snapshot`, `scan`, `burst`, `tether`, `aside`
  (a gesture while he talks, `voice/hands.py`: no job, no event, everything else comes first). One job at a
  time, the newest preempts; `wait: true` returns the finished job (`done/failed/cancelled` + `said`). `run` is for learning:
  `sleep`, `settle`, the head's gestures and sequences saved with `skill_save`, without fall recovery.
- Reflexes, whatever a brain does (docs/CORE.md, `tonyd/AGENTS.md`): `stop` freezes the servos at once and its latch survives
  a restart; a fall is seen coming, the servos let go, he gets up and finishes the interrupted part; after a fall outside a job
  he gets up by himself, but not after any `stop` or in somebody's hands (`TONYPI_SELF_RIGHT=0` turns this off); temperature,
  battery and IMU guards; **torque off 1.5 s after the last job** in whatever pose it ended (end in the stand or `rest`); 20 s
  watchdog with `warn` events.
- Every everyday move begins and ends in `motion/gait.stand()`, called `ready`: knees bent, he keeps standing with the motors
  off. `stand` is how he stands around: the same, or the **stance** somebody gave him with their hands and "stand like this"
  (`tonyd/stance.py`, `stance.json` in the user dir, op `stance`). He goes into it after every move, before the motors go off.
- Head: tilt −40..25 (+ = up), pan ±20 (+ = left) until he has tried how far it goes (`tools/neck_range.py`), and
  **off without `TONYPI_PAN=1`** (its servo ran into its stop once). Looks go in small steps that the camera checks.
  The camera (30 fps, `TONYPI_CAMERA_FPS`) goes to shared memory; `snapshot` writes `/run/tonypi/snap-NNNNNN.jpg`.
  Startup does not move the head. See `docs/CAMERA_HEAD.md`. Camera unplugged / back → `warn`.
- **Tether** (charging cable): the board reports only voltage, so it's a setting (`tether.json` in the user dir, default
  on, `max_steps` 10). He goes no further than 10 steps (half a metre) from where the cable was laid out and turns at most
  120° to one side, reckoned from his legs (`tonyd/legs.py`) and the gyro (`tonyd/leash.py`), also in the middle of a move,
  which then ends with his feet together (guard `cables`); the way back is free. Set down on
  his feet by hand he starts anew. After steps, a turn or a fall he recognizes the carpet in his own camera's picture and
  puts right where he thinks he is (`tonyd/place.py`, event `placed`). Where he can't, every step makes him less sure, until
  he may not go out any more; a look from outside settles that (`seen`). `tether {on,
  max_steps, reset, seen}` op / learning MCP tool. Turn it off when Tony runs on battery.
- Learning-profile internals, not an everyday tool path: writing moves (`studio.py`): user layer in `~/.local/share/tonypi/` (`motions/*.json` =
  recordings in servo counts, before Hiwonder's of the same name; `skills.json` = name → sequence of them with `"*step"`
  repeated by count, for `run` alone; `calibration.json` = per-servo `trim` + soft `limits`). `tonypi-lab convert NAME` makes
  such a recording a move file for `tonypi-lab check --write`, the only way into the everyday library. Ops `joints, play {frames, hold_s}, pose {positions, ms, hold_s}, torque {ids, on}, motions,
  motion_get/save/delete, skill_save/delete, calibration, servo_calibration, servo_calibrate {id, offset, limits,
  save, reason}` (EEPROM; every call logged to `servo-calibration-log.jsonl`). Jobs take an opt-in `guard_tilt_deg`. Every job reports `max_tilt_deg` and `yaw_deg` (gyro X integral, + = left; matched camera shift within ~1° on
  2026-10-29: default turn_left ≈ 6–13°/step and turn_right ≈ 0–3°/step on the living-room rug), plus `rot_deg` [x, y, z];
  state has `heading_deg` (drifts slowly: use differences).
- Looking around: tonyd `scan {pans, tilt_deg}` (one photo per head angle, each sampled after the head settled, head
  returns unless cancelled) and `burst {frames, seconds}` (a short "video"); MCP `scan` / `video` return labelled images.
- Every finished job is appended to `~/.local/share/tonypi/jobs.jsonl` (wall-clock times, tilt, yaw, temps, battery);
  op `job {id}` reads one (last 200 in memory); `trace: true` writes an IMU trace to `~/.local/share/tonypi/traces/`.
- MCP: `tonypi-mcp.service` → `http://127.0.0.1:8765/mcp` (Streamable HTTP, localhost by default).
  Everyday surface: `move, turn, go, posture, get_up, gesture, look, look_around, perceive, say, stop, status, run_skill`, the
  lab's `lab_*`, the home's tools and `update_myself`. It is thin: the simulator runs in the lab's process only.
  The explicit learning profile (`TONYPI_MCP_PROFILE=learning`) retains joint/frame/torque tools, calibration,
  measured trials and simulation. It is a server of its own (stdio, or `sudo systemctl start tonypi-mcp-learning` →
  :8768 for RoboHarness; it never starts by itself). Never connect that profile to the everyday brain by default.
  See `docs/MOTION_LAYER.md` and `docs/BODY_LEARNING.md`.

## The mind (2026-12-22): soul, models, memory
**docs/MIND.md** has the picture, the reasons and the measurements.
- **Soul**: `soul.md` comes first in every prompt except GPT-Live's and is read again for each conversation. The character
  is there and nowhere else; `mind/roles/*.md` and `voice/prompts/*.md` only add what each role does.
- **Models** (`src/tonypi/mind/models.py`): one list per job (`voice deep hard ask judge whom look point note sleep`), best
  first. Subscriptions first (`claude -p`, `codex exec`), API keys for what has no plan. A route that fails rests and the
  next one answers. Any part of Tony: `from tonypi.mind.models import ask`. `TONYPI_MODEL_<JOB>` replaces a list,
  `tony models` shows what works. With an API key in its environment `claude -p` or `codex` bills the key, not the plan:
  `models.py` takes it out.
- **Memory** (`src/tonypi/mind/memory.py`): one SQLite file, `~/.local/share/tonypi/brain/memory.sqlite`. Events are all
  that was heard, said, seen, felt and done; notes are what he knows, each with its source and how long it was true. A
  small model writes notes minutes after a talk, a big one tidies up at night, and none is asked when he remembers.
  `recall`, `remember`, `forget` in MCP and in every voice; the `tony` CLI (`memory recall remember forget history diary
  goal inbox say autonomy models sleep`). Beside it goals.json, inbox, curriculum and the learning ledger (`brain/`).
  The repository is public: nothing about the owner goes into it, only into the memory.

## Voice (`tonypi-voice.service`, enabled at boot): his ears + mouth
`src/tonypi/voice/` owns the USB mic + speaker (conflicts with tonypi-agent: starting one stops the other). The quick half of
his mind is one live conversation that hears, talks and acts by itself with 14 tools (`talk.py`). `eleven.py` is the Teddy
voice: an agent in the owner's ElevenLabs workspace that the code makes and keeps up to date. With its key nobody else speaks
for him (owner, 2026-12-22): out of reach, he says so with one stored sentence. GPT-Live on the ChatGPT login (`codex.py`,
docs/GPT_LIVE.md) and Google's voice (`gemini_live.py`) are for a Tony without the key, or for `TONYPI_MODEL_VOICE`. Socket
`/run/tonypi/voice.sock` (`VoiceClient`): say, text (typed request), status, models, tasks, ping, record, inject (a WAV as if
the user spoke; tests). While he talks the conversation gets silence; only `read_along` hears on, without his own voice
(`voice/echo.py`), and he stops for whoever talks over him loudly enough (docs/COMPANION.md). `tools/voice_check.py`
talks to the real voice without a robot and prints how quickly it answers.
**No wake word** (owner, 2026-12-09; docs/COMPANION.md): the companion engine (`src/tonypi/companion/`) runs the mic, head
camera and what tonyd feels all the time, opens the voice when someone starts talking (held mic replayed; it closes after
3 min of quiet, GPT-Live after 60 s), judges who speech is for (name, conversation, someone facing him, imperative, loudness
vs habituated background) and tells the voice its doubt, and Claude is asked for a second opinion while the sentence is still
being said (`voice/whom.py`): what was for somebody else he neither answers nor does. It notices people arriving/waving and
being handled. Stop is an
engine intent, never a model: a moving body stops (latched) on the words so far; idle, only a stop meant for him latches;
a shout or being held pauses a move; the latch lifts when the owner talks to him again. An ElevenLabs agent tells its words
only when the turn is over, so `eleven.read_along` (live transcription) reads along for the engine while he moves or talks.
**Local models** (`tonypi-models`, default off): off = never load LFM3/sherpa/Piper; on = the offline agent only; fallback =
local ears + Piper while no voice works, the offline agent while the cloud brain is unreachable. The speaker (aplay, also
when stalled) and mic (arecord) reopen themselves after a USB drop.

## The deep half (2026-10-30): a Codex brain with full access
Architecture, data files and runbook: **docs/BRAIN.md** (docs/LIVE_MODE_SPEC.md is the older spec; BRAIN.md wins).
`src/tonypi/voice/live.py`: what the voice hands on with `think` goes to thread L of a Codex app-server (gpt-6.2-sol, effort
low, fast tier, `danger-full-access`, approval never, CODEX_HOME `~/.config/tonypi/codex-live`, config =
provision/files/codex-live.config.toml, keep both identical): shell, file edits incl. its own code, live web search,
images, subagents (`.codex/agents/`), skills (`.agents/skills/`), the robot MCP and the phone MCP. L reads root `AGENTS.md`
+ `soul.md` + `prompts/codex_developer.md` + what he knows; it is persistent (`~/.local/share/tonypi/live/state.json`),
compacts at 80k tokens and rotates after 20 h. Its `[FINAL]` messages are spoken. Tools `tony_*`: speak now, background tasks
(persistent worker threads, tier sol/astra, optional Codex goal; result spoken once), steer/cancel tasks, restart its own
voice. Out of reach, Claude answers instead, with the web and the robot MCP only. When GPT-Live is the voice it hands on
every request (`clientManagedHandoffs:false`, bemTags), and the service bridges what it or Codex missed.
- **Autonomy** (`src/tonypi/voice/autonomy.py`): off unless told to wander (owner, 2026-10-30: no tokens while he
  only waits). `tony autonomy wander [MIN]` (default 30; "go wander") / `now` (one session) / `stop`.
  While allowed, after ~75 s of quiet a session thread works on the next goal (owner goals first, then self goals /
  the curriculum); owner speech ends it within 2 s.
- **Learning**: docs/BODY_LEARNING.md. Acceptance checks: docs/ACCEPTANCE.md.
What happened: `tony history` (talk, tasks, sessions), `journalctl -u tonypi-voice`. Typed: `{"op":"text"}` on
voice.sock. Auth: Hermes stays installed only as the ChatGPT token refresher (`tools/share_chatgpt_login.py`); never
`codex login/logout` in a tonypi CODEX_HOME.

## Motion Lab (2026-12-10): sim-first self-made moves + dashboard
`src/tonypi/lab/`, `tonypi-lab`, `tonypi-lab.service` (:8770 on the LAN; `tonypi-lab link` prints the address with its
key; `/live` is the page to look in on him from a phone, `/` the workshop), docs/MOTION_LAB.md. Per-joint calibration (servo counts <-> MuJoCo degrees: zero capture, hand-recorded ranges,
direction checks, speed, IMU-tilt fit in MuJoCo), a move format in simulator degrees, a MuJoCo gate, a guarded
executor over tonyd `play`, a library of saved moves, a Claude chat agent (Opus 5.6 default, on the owner's Claude plan
when Claude Code is signed in on the robot, else the API key) and a dashboard (3D sim stream with the measured robot as a
ghost, chat by text/image/voice, moves, dreams, pose sliders, learning, calibration, console).
- **For every brain:** the lab answers on `/run/tonypi/lab.sock` (`core.client.LabClient`; `BodyClient.act` finds self-made
  moves there by name). Everyday MCP: `lab_moves`, `lab_try`, `lab_save`, `lab_run`, `lab_dream`, `lab_practise` (body ones
  hidden in no-body sessions). These need no "arm" switch: the gate and the preflight decide.
- **Twin** (`twin.py`): simulates every real move while it runs, says how it will end (`foreseen`), compares joints and balance
  moment by moment (`compared`) and learns how stiffly the servos hold, the floor and his lean from it (`worlds.json`).
- **Dreamer** (`dream.py`, `tonypi-dream.service`, idle CPU only): varies moves in many worlds, saves what holds up in 90 %
  of 64 of them, and makes up dances from them (`dance.py`, the tune to each: `motion/tunes.py`). It never moves the body.
- **Practice** (`practice.py`): when asked, his body does what he has only dreamed, the gentle things first; a move worked
  when he still stands a second later, and what tips him over twice is given up.
- **In any browser, without him** (`tools/browser_sim/build.py OUT --check`): a page with the same body, servo rule, gait,
  reflexes and all moves in MuJoCo's WebAssembly build. Build it again when moves, gait or physics change.
The lab never clears a stop latch and holds the robot lock while a move runs.

## Home (2026-12-22): Homebridge, the desk camera, the home's devices
`src/tonypi/home/`, `tonypi-home.service` (127.0.0.1:8771) next to `homebridge.service` (its page: :8581), docs/HOME.md.
A Blink camera on the desk shows Tony from outside: opened only when somebody asks for a look, a test or a film (owner,
2026-12-24; `auto_watch` is off), because it is Blink's cloud (it stops for seconds, 5 minutes a view, one viewer, a daily
limit) and shows a room people live in. Shared as the `desk` eye, on `/stream`, as clips and sheets. Every
move seen is scored (`eval.desk`; evidence in `~/.local/share/tonypi/home/moves`, only his part of the picture and without
sound, because people live in that room, and models see little more; as a page on the dashboard's `/desk/`, the best as one MP4 with `tonypi-home film`). Before and after he walks ask `desk.where()` (`tonypi-home where`):
whether he is on his place, with his feet in the picture, and may walk, and how much room he has each way. Agent tools:
`see_myself`, `home_devices`, `home_set`, `home_camera`, `home_scan`, `home_setup`. Settings `~/.config/tonypi/home.json`
(chmod 600). The owner alone types passwords and codes (`tonypi-home blink`); never sign in to Blink from code or repeat
a sign-in, or the account is locked. It only watches: no path from here to the body, and no control loop on its picture.

## Cortex (experimental, 2026-12-09)
`src/tonypi/cortex/`, `tonypi-cortex`: a brain-region harness (docs/CORTEX.md) that runs in its own simulator or on
tonyd through the everyday `execute` op only; observe-only unless `--allow-motion` (takes the robot lock). Not wired
into voice or autonomy.

## Fallback: switch to local / live
The bake-off harnesses (own, Hermes, pi) were retired 2026-10-30 to branches `deprecated/harness-{own,hermes,pi}`
(docs/archive/HARNESS_BAKEOFF.md). "Switch to local" (or `tools/switch.sh local`) starts the offline LFM3 agent
(`tonypi-agent`, which stops the voice); "switch to live" (or `tools/switch.sh live`) starts tonypi-voice again.

## Phone (`tonypi-phone.service`, 2026-10-30): Tony's iPhone as a peripheral
Bridge from the iPeripheral repo (deployed from the Mac with its `deploy/install.sh` to `/home/pi/iPeripheral`; protocol in
that repo's `docs/protocol.md`). WebSocket :8766 on the LAN for the phone (token auth, Bonjour), MCP
`http://127.0.0.1:8767/mcp` (in live mode's Codex config as server `phone`, `required = false`), `/live` MJPEG of the phone
camera. Tools: camera, LiDAR depth/obstacles, detection, on-phone LFM3 (`phone_locate`, `phone_look_and_ask`), speaker,
and `phone_mode` mounted (on Tony) / companion (on a stand watching Tony: `phone_track`, `phone_record_jobs`,
`phone_episode_review`, the observer for docs/BODY_LEARNING.md). `phone_say` is disabled for the brain (companion
echo). It never moves Tony: on tonyd.sock it only
subscribes, reads state/skills/joints (≈2 Hz while recording) and sends plain `stop` (no latch); on voice.sock `say`
and, in companion mode only, commands the phone heard as `text` with source `phone_mic` (`phone_app` = typed is
reserved; the bridge doesn't send it yet). live.py drops a `phone_mic` request when Tony's own mic heard the user within
8 s before to 2.5 s after it (same words, the voice already has them), and labels the rest for the brain, also on steers.
Phone speech does not clear the stop latch (only Tony's own mic does). Codex connects to the phone MCP when the voice
starts and doesn't retry: if the bridge was down then, `sudo systemctl restart tonypi-voice` once it is up.

## Agent (offline fallback: `tonypi-agent.service`, since 2026-10-28)
`src/tonypi/agent/` — voice + terminal front end. Owns the mic and speaker; every move goes through tonyd (`body_link.py`).
- Input: terminal (`tonypi-chat` → `/run/tonypi/agent.sock`, JSON lines) and voice ("hey Tony …": sherpa-onnx KWS
  gigaspeech 3.3M → streaming zipformer en-2023-06-26 with hotwords; mic gain at max). Newest command preempts;
  `stop` never reaches the LLM.
- Models: **LFM3 only** (no LFM2.5). One `tonypi-llm.service` = LFM3-Omni-2B Q4_0 + Q4_0 mmproj on :8080 does the brain,
  vision and speech-to-text (~3.1 GB RSS). Evidence and rejected options: `docs/MODELS.md`; rerun `tools/brain_eval.py`.
- `brain.py`: LFM3-Omni via llama-server, `response_format` json_schema with an action **enum** (it can't invent
  moves) + rules (stop, vision, status questions, a named move is never dropped). ~2–4 s per command.
  `chat_template_kwargs.enable_thinking=false` (LFM3 thinks by default: ~50 s). llama-server needs `--swa-full`
  (LFM3 sliding-window layers: else no prompt reuse, ~17 s/command) and `-ub 64 -cms 64` (checkpoint at len-ubatch).
- `sleep` ("go to sleep", "power down"): lie down, check tilt >60°, unload all servos, RGB off; still listens.
  "wake up" or any body move while lying → tonyd gets him up first, as for every brain. `/status` shows torque on N/16.
- `tonyd/body.py`: actions → motion sequences; servo temp checked before (≥81 °C skip) and during (≥83 °C stop + torque off)
  every motion; `relax()` (all torque off) at startup and whenever tonyd goes idle, and the 20 s idle watchdog re-unloads
  anything left on; optional per-job tilt stop (`guard_tilt_deg`); idle low-battery warning at 10.5 V.
- `speech.py`: Piper (lessac medium) out; the wake phrase is removed from the transcript by token timestamps
  (ASR writes it as "hey tony", "haytony", "athony", "ain'toni", "eight only"…). After end of speech (0.7 s) the clip
  is re-transcribed by LFM3-Omni (`lfm_transcribe`, ~2 s; 0% vs 18% word errors), streaming text is the fallback
  (`TONYPI_VOICE`: transcribe | direct | stream; `reconcile()` drops LFM3 hallucinations like "Thank you" and keeps a
  move only the draft heard). Timing: after "hey Tony" 3 s to *start* the command, after each spoken answer 6 s to
  start a follow-up without the wake phrase; a command always ends 0.7 s after you stop. The recogniser's own
  silence "endpoints" are ignored until real words arrive. No tones (removed at the user's request).
  `tests/test_listener_flow.py` checks all of this with the real models in simulated time.
- Latency: no conversation history unless the request is a follow-up ("again", "that"…; history costs ~1.7 s, never
  cached); `Brain.plan_stream` hands moves to `_execute` as they stream, run one at a time. Typed: first move ~1.5 s.
  `vision.py`: `describe()` posts a tonyd snapshot to LFM3-Omni on :8080 (~15 s).
- Debug mode ("enable/disable debug mode", spoken or typed; checked before `stop`, off again after a restart): each voice
  command's recording is played back, then the reply, then "Starting X" / "X finished" around each move (no
  streamed early moves). `tests/test_debug_mode.py`.
- Far-field voice is weak with the stock USB mic (works at ~1 m); a mic array would be the real fix.

## Status / next steps
See `docs/ROADMAP.md`. Provisioning: `sudo provision/provision.sh` (idempotent; runs once automatically on first boot via
`tonypi-provision.service`, log in `/var/log/tonypi-provision.log`).
A new version on the robot: "Teddy, update yourself" (MCP `update_myself`; it needs neither a key to him nor his ChatGPT
sign-in, and he says afterwards how it went) or `tools/update.sh [branch or commit]` (refuses while he moves, keeps masked units masked, says
how to go back; from another computer `ssh pi@tonypi.local bash -s < tools/update.sh`). `tools/health.py` checks every
part of him and only looks.

## Dev
- `uv sync` then `uv run pytest`. Python package lives in `src/tonypi`.
- `uv run python tools/bench.py` — read-only hardware check (`sudo systemctl stop tonypi-tonyd` first).
- He is switched off without warning: whatever has to last is written with `keep` and read with `kept` (`core/files.py`).
- Use absolute paths in shell commands.
