# Motion Lab: Tony designs his own moves, simulation first

Owner's direction (2026-12-10): the LLM may create its own movements in joint space and save them, and may run
temporary moves, **but every move runs in MuJoCo first and reaches the body only after the simulation passes**.
The lab also calibrates every servo against the simulator and gives the owner a dashboard (3D sim stream, chat by
text/image/voice, move runner, learning, calibration, console).

Code: `src/tonypi/lab/`. CLI: `tonypi-lab`. Services: `tonypi-lab.service` (the simulator for everybody, port 8770 and
`/run/tonypi/lab.sock`) and `tonypi-dream.service` (docs/CORE.md, "Imagination"). Data: `~/.local/share/tonypi/lab/`
(`calibration.json`, `moves/`, `reports/`, `trials.jsonl`, `poses.json`, `worlds.json`, `dreams.json`, `token`).

## Quick start

```sh
uv sync --extra lab --extra simulation          # mujoco, starlette/uvicorn, Claude
uv run tonypi-sim install                       # pinned PAB47/TonyPi MuJoCo model (once)
uv run tonypi-lab serve                         # http://127.0.0.1:8770 (simulator only if tonyd is absent)
sudo systemctl enable --now tonypi-lab          # on the Pi, for the home network
uv run tonypi-lab link                          # there: the address of the live page with its key, and a code to scan
```

**Tony live** (`/live`, made for a phone as much as for a computer) is for looking in on him: what he imagines and what he
does, side by side on two mats; what he sees; the desk camera, on a button, because its maker allows only so much a day;
and every move by name. A tap shows the move in the simulator, "Do it for real" asks the body for it. The mat "for real" is
where his cables were laid out, and he stands, walks and turns there as he reckons it himself; "Back to his place" makes him
walk back to it. "Watch again" has his
last twelve moves and falls: a tap, and both of them do it once more, the real one as he felt it, the simulated one as he
had imagined it, with what he said when he fell. It needs no camera. "Look around" makes him turn left, right and back,
and shows the room as one wide picture. "Pictures and clips" (`/desk/`, docs/HOME.md) has that one too, and what the desk
camera saw of his moves. **The dashboard**
(`/`) is the workshop: chat, editor, learning, calibration, console. Both need the key: the link carries it once, then the
browser remembers it. "On your phone" shows the code to scan. The key is in `~/.local/share/tonypi/lab/token`.

On a Mac without the robot: `uv run tonypi-lab --no-robot serve`.

**The chat** (`agent.py`; Opus 5.6, or Fable 5.2 from the menu) runs on the owner's Claude plan, through the Claude Code
that comes with the Agent SDK, once that is signed in: `claude setup-token` on any computer with Claude Code gives a
token for the Pi's `.env` (`CLAUDE_CODE_OAUTH_TOKEN=...`; restart `tonypi-lab`). Claude Code gets none of its own tools,
only the lab's, which run in the lab's process. Without the sign-in, or when the plan's limit is reached before a message
got anywhere, `ANTHROPIC_API_KEY` is used.

## How it fits together

```
 dashboard (browser) ─┐                    ┌─ Calibration: servo counts <-> simulator degrees (per joint)
 Claude chat agent ───┼─> Lab (service.py) ┼─ World (MuJoCo): many moves in many worlds at once; the gate judges them
 lab.sock: MCP lab_*, │                    ├─ Belief, Twin: what he has learned from real moves about weight, floor, servos
 BodyClient (brains) ─┤                    ├─ LiveSim: the picture of the dashboard, with the real robot beside it
 tonypi-lab CLI ──────┘                    ├─ Library: his moves, the basic ones of data/moves (read-only), reports, trials
                                           └─ RobotLink -> tonyd socket (play, joints, torque, state, stop)
```

Every path to the body is the same: **compile → simulate from the measured pose → gate → preflight → tonyd**.

1. **Compile** (`moves.py`): the move is JSON in simulator degrees per named joint. Out-of-range angles and steps
   faster than the servo are errors, never clamped. Every frame drives all 16 joints (tonyd turns torque off when
   idle; a half-commanded body would not match the simulation).
2. **Simulate** (`sim.py`): from the pose the body holds right now (or a named pose; the default without a body is the
   stand, where every move begins), servo-like linear moves per frame, then a 1 s settle. Records tilt, support margin,
   ground and self contacts, torque saturation, joint speed, final tracking, travel and a 30 Hz trajectory. With `balance`
   the ankle answers his simulated balance sensor 20 times a second, as on the robot. A move that
   passes is played again in 12 likely worlds (`worlds.py`) and has to pass in 9 of them. When he lies, sits or kneels and
   the move is to run on his feet, he gets up first, as for his everyday moves; one with `allow_ground_contact` begins
   where he is. He waits for the simulator as he is, motors on and ready to begin (tonyd's `stay`).
3. **Gate** (`gate.py`): blocking checks: compiles, finite physics, peak tilt ≤ `limits.max_tilt_deg` (default
   20), ends upright (≤ 12°), only feet touch the floor (unless `allow_ground_contact`), no self-collision, torque
   saturation ≤ 0.25 s, final pose within 8°, no jumping, stays in place unless `limits.locomotion`. Warnings:
   support margin < 5 mm, simulated lag > 25°.
4. **Preflight** (right before the body): stop latch off (the lab never clears it), tonyd idle, battery ≥ 10.9 V,
   hottest servo < 70 °C, upright, tether off for locomotion, every joint within 25 counts of the simulated start
   pose, same calibration digest and frame digest as the simulation. The robot lock
   (`/run/lock/tonypi-robot.lock`) is held for the run.
5. **tonyd**: frames go out as one `play` job (motion space = raw − trim) with `guard_tilt_deg` = move limit + 10
   (≤ 45), trace on. tonyd's stop, thermal stops, soft limits and fall reflex still apply; frames tonyd would
   clamp are refused before sending. Afterwards the lab records sim-to-real gaps (tilt, end-pose error per joint).

## Move format

```json
{"name": "left_arm_wave", "description": "raise the left arm and wave twice",
 "keyframes": [
   {"ms": 1200, "pose": {"left_shoulder_pitch": -150, "left_shoulder_roll": 20}, "ease": "smooth"},
   {"ms": 400, "pose": {"left_elbow": 40}}, {"ms": 400, "pose": {"left_elbow": -10}},
   {"ms": 400, "pose": {"left_elbow": 40}}, {"ms": 400, "pose": {"left_elbow": -10}, "hold_ms": 300}],
 "return_to_start": true, "limits": {"max_tilt_deg": 20}, "tags": ["gesture"]}
```

Joints: `{left,right}_{ankle_roll, ankle_pitch, knee, hip_pitch, hip_roll, elbow, shoulder_roll, shoulder_pitch}`
(or servo ids / simulator names). 0° = the model's home pose (legs straight, arms hanging). Directions, verified by
forward kinematics on the model (`joints.MEANING`): shoulder_pitch negative = arm forward/up (−90 forward, about
−160 up); shoulder_roll out = left +, right −; hip_pitch negative = thigh forward; knee positive = bend; feet stay flat
while hip_pitch + knee + ankle_pitch = 0; ankle_roll = −hip_roll keeps the sole flat. Mirror rule: pitch joints and
knees keep the angle, roll joints and elbows negate it (`symmetric: true`, `mirror_move`).

Options: `relative` (angles add to the start pose), `ease` linear|smooth (cosine, 60 ms steps), `hold_ms`,
`return_to_start` + `return_ms`, `balance`: "left", "right" or "both" (the legs that carry him; their ankles balance
while the move runs: `motion/balance.py`, docs/MOVES.md; on a carpet he needs it whenever a foot leaves the floor),
`balance_from` (for a get-up: the keyframe, counted from 0, with which his feet begin to carry him),
`limits.max_tilt_deg` (5–45), `limits.allow_ground_contact`, `limits.locomotion`, `limits.objective`: "recover" for a
get-up (starts on the floor, has to end standing; with `after`: "kneel" it starts where that move ends), "lie_down" for
the way down (has to end lying, 70–110°, and may not drop faster than 0.4 m/s), "posture" for the way to his knees or
his seat (has to end upright and still, resting on more than his feet, and may not drop either).

## Calibration (`calibration.py`, dashboard Calibrate tab)

`pulse = zero + sign · rad(deg) · 1000/240°`. The default zeros were measured on pictures of Tony (docs/MOVES.md), the
signs are PAB47's (another TonyPi) and fit him. Steps:

1. **Zero**: usually nothing to do. The servos' own EEPROM offsets line the joints up, so the nominal zeros fit within two
   degrees. (A set captured by hand on 2026-12-09 was off by up to 13° at the knees and 12° at the hips, and every move in
   degrees would have been bent by that.) `tools/health.py` says how flat both soles are whenever he stands; above 5 mm a
   zero is wrong. To measure anyway: hold Tony in the home pose the simulator shows (torque goes off) and capture all 16
   counts; zeros more than 8° from the nominal ones are refused unless you insist. "nominal zeros" is the way back.
   New zeros count at once, whoever writes them into the file (`tools/find_middle.py` does too): for tonyd with the next
   move, for the lab and the twin at their next look, for the dreamer with his next round.
2. **Ranges**: torque off on one limb, move each joint through its comfortable range by hand; min/max (−3° margin)
   become the joint's allowed range.
3. **Directions**: with the body armed, each check turns one joint +15° in the simulator and on Tony; answer same /
   opposite (flips the sign).
4. **Speed**: a timed step and readback bound how fast moves may ask a joint to go.
5. **MuJoCo fit**: stand Tony in a few leg poses, sample raw counts + IMU tilt for each, and search leg pitch zero
   offsets (± 30 counts) so the simulator's settled torso tilt matches the IMU.
6. **Fence**: copy the lab's ranges into tonyd's soft limits.

Every save changes the calibration digest, which invalidates older simulation reports.

## Who can do what

| Caller | Simulate | Save | Run on the body |
| --- | --- | --- | --- |
| Dashboard (owner) | yes | yes (must pass standing) | when "Body armed" is on; always through the gate |
| Dashboard chat (Claude) | yes | yes | only when the owner armed the body |
| Tony's brains (MCP `lab_*`, or `BodyClient.act` with the name of a move he made up) | yes | yes | yes, through the gate; hidden in no-body sessions |
| The dreamer | yes | yes (90 % of 64 likely worlds) | never by itself |
| Practising (`lab_practise`, Tony live, `tonypi-lab practise`) | yes | no, it gives moves up | yes, through the gate, when somebody asks for it |
| CLI `tonypi-lab run` | yes | yes | yes, through the gate |
| A learning brain or RoboHarness (learning profile, `simulate_motion`) | any keyframes in servo counts, unjudged | no | not from here |

STOP (header button or Esc) latches tonyd's stop; only the owner clears it (Unlatch).

## Learning

- **LLM loop**: Claude drafts a move, simulates, reads the failed checks, fixes, repeats; saves what passes;
  `mirror_move` makes the other side.
- **Daydreaming** (`dream.py`): he varies what he knows by himself; ask with `lab_dream`, the Dreams tab or `dream`.
  A faster computer can do it for him: let `tonypi-lab dream --seconds 7200` run there, then `tonypi-lab dream --pass-on`.
  That writes into `data/dreams.json` what holds up in 64 more worlds, and every Tony who stands the same way puts it into
  his library once, for his body to practise. Two hours of a computer with four cores on 2026-12-23: 63,546 variations,
  57 moves. With his weight 15 mm further in front and on the new stand 41 of them still held (without the new stand 17);
  half an hour more on the new legs, 38,282 variations, made it 47, and half an hour with eleven more kinds of moves on
  2026-12-24, 32,156 variations, 87: he balances on one leg for up to 14 s, kicks, bobs, sways and flaps his arms. Five
  dances came on top.
  So when `gait.stand()` changes, or he has found out something about himself (`learned`), every dream gets its full check
  again, a few after each round. What does not hold any more leaves the library (`deleted/`), unless his body has done it.
  `LabClient().dreams(since)` says what he has tried since a time and what is new.
- **Dances of his own** (`dance.py`) are dreams put together from others. Every beat is a pose: his legs take theirs from
  bobbing, crouching and leaning, his arms from raising, reaching and flapping, both in rhythms like there and back, left
  and right, twice the same. Eight beats, from the stand back to the stand, are a figure. He tries 48 of them, the liveliest
  ten also in 16 likely worlds, and from those that hold up together in the most of these he makes a dance: one figure,
  another, the first to the other side, and a big pose to end with. Then it is checked like every dream.
  They have numbers, `dance_3`. He keeps eight ready, and a livelier one takes the place of the dullest that his body has not
  danced yet. Whoever asks for a dance (`daydream`, `dream.ask` about "dance") gets another one as soon as he has it: that
  takes half a minute of one core of a fast computer (18 of 18 times on 2026-12-24, 18 to 65 s; before he looked at the
  worlds of all parts together, one in which nothing works cost him the whole round, and it took 53 s). The first five
  went through 64 fresh worlds twice more before every Tony got them.
  The dance is also the score of its tune (`motion/tunes.py`): his left hand plays a music box, his right hand a flute, and
  the higher the hand, the higher the note.
- **Practising** (`practice.py`): when somebody asks, his body does what he has only dreamed, the gentle things first and
  last what tipped him over before. A move has worked when he still stands a second after it; what tips him over twice, or
  does not hold up any more in the worlds he has come to know, he gives up. Every try teaches the twin, so the next dreams
  fit his body and his floor better. Ask with `lab_practise`, "Practise" on Tony live or `tonypi-lab practise`. The round
  ends after 5 minutes, at a stop, when somebody picks him up or asks for something else, on a low battery and after three
  falls; from 62 °C on he rests in between.
  "Keep trying new things until I stop you" is `keep_on` ("Keep practising" on Tony live, `--keep-on`): every ten minutes
  he goes on with what he has dreamed since, when nobody has needed him for a minute and his ears work, so that a stop
  reaches him. That ends at a stop, when he is sent to sleep, after six falls or when getting up again has taken him 30 cm
  from where he began, after 8 hours and at ten in the evening. A restart of the lab ends it too.
- **Numeric refinement** (`learn.py`, Learn tab or `refine_move` tool): cross-entropy search over a draft's keyframe
  angles (optionally timing), ~100–200 simulations, objectives `stability`, `reach` (body part to a point),
  `height`, `travel` (direction), `turn` (yaw). The winner is simulated again; it is never run automatically.

## Dashboard

Header: robot pills (battery, hottest servo, tilt, latch, tether, torque), Body armed, Unlatch, STOP. Left: the
MuJoCo world in 3D (three.js, vendored for offline LANs), the real robot as a blue ghost from measured joints,
head camera (MJPEG). Tabs: **Chat** (text, pasted/attached images, voice via the browser's speech recognition, read
replies aloud or have Tony say them), **Moves** (library, editor, simulate / simulate→run / save, verdict and
checks, replay, recent simulations), **Dreams** (what he thinks about right now, the moves he made up, what he expected of
real moves beside what happened, what he believes about his servos and the floor; his dreams play in the picture while
nobody else uses it), **Pose** (16 sliders driving the simulator, copy body pose, add keyframe, send
to body through the gate, head pan/tilt), **Learn**, **Calibrate**, **Console** (library skills via tonyd's
everyday `execute`, say, read-only tonyd ops), **Log**.

## Without the robot: his simulator in any browser

`tools/browser_sim` writes a folder with a page that runs his MuJoCo body, his servo rule, his gait, his coarse sense of
balance, his get-up reflex and all his moves in the browser (MuJoCo's own WebAssembly build). It needs neither him nor his
network; any web server can hand it out:

```bash
uv run python tools/browser_sim/build.py OUT --check
python3 -m http.server -d OUT 8000            # http://localhost:8000
```

A tap pushes him, a drag pulls him by whatever it caught, a tap on the rug sends him there, the arrow keys steer him. A
button throws balls, another shows a move in eight random worlds at once, and the floor (grip, softness, slope), his
strength and gravity can be changed. On his knees he gestures, for anything else he gets up first, as tonyd does it. A
dance that has a tune is danced to it. Nothing on the page reaches the real Tony.
`--check` (needs node) plays every move in Python and in the page's code and names those that end differently. Build the
folder again after a change to `data/moves`, `data/dreams.json`, `motion/gait.py`, `motion/balance.py`, `lab/physics.py`,
`lab/worlds.py`, `lab/feel.py` or `tonyd/senses.py`; when their logic changes and not only their numbers, `tony.js` has to
follow.

## Limits of the model

The MuJoCo model is PAB47's TonyPi Pro with the corrections of `motion/body_model.py`, which come from pictures and
recordings of Tony. How his carpet gives way, swings, grips and lets his feet twist, and how much his servos yield, came out
of his recordings of 24 December 2026: one set of numbers explains his turns, his tries on one leg, his first steps and five
get-ups at once (docs/MOVES.md, "On a carpet"). They are the typical world of `lab/worlds.py`, in which the lab's own
simulator stands; `FIELDS` also says how far another carpet, a tired battery or worn gears may be from it. A pass is a model
prediction, not proof; the lab records the sim-to-real gap of every body run, and `worlds.json` moves toward the worlds that
predicted his real moves best (`twin.py`). His servos hold with 2.3 times the model's 12 N·m/rad, give or take 0.45, his
ankles with a little more than half of that. `tools/measure_body.py` measures it in a minute, and a few everyday moves narrow
it down too (Dreams tab, or `LabClient().call("world")`); the three should agree. How far his weight sits in front of the
model's, a few steps show. Simulated servos may lag more than real LX servos on fast moves (the "simulated lag" warning).
Head and gripper channels are not part of moves yet.
