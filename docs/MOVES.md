# Tony's moves

What Tony can do with his body, where each move lives, and how sure we are of it. Joint names and degrees are the
Motion Lab's (docs/MOTION_LAB.md). **"In simulation" means exactly that**: the last section lists what the real body
still has to confirm.

| Move | Where | How it was made |
|---|---|---|
| `stand` | `data/moves/`, the same pose as `motion/gait.py` `stand()` | Computed: centre of mass over the middle of the soles |
| `rest` | `data/moves/` | Down into a low squat that stays up with the motors off; `stand` brings him back up |
| `lie_down`, `lie_down_front` | `data/moves/` | Onto his hands first, then gently on his back or his front |
| `get_up_front`, `get_up_back` | `data/moves/`, chosen by `motion/recovery.py` | Hiwonder's moves, tuned in thousands of simulated falls |
| `walk_forward`, `walk_backward`, `step_left`, `step_right`, `step_in_place`, `turn_left`, `turn_right` | `data/moves/`, steered by `motion/gait.py` `Walk` | A formula that watches the IMU 20 times a second |
| 44 gestures | `data/moves/` | Designed for this body: arms, waving (`wave` is `wave_right`), pointing, bowing, squatting, punches, kicks, a dance |
| Look around | `motion/neck.py` `Neck` | Small steps, each checked with the camera |
| Hiwonder's 116 originals | `data/original/`, results in `data/original_moves.json` | Recorded by the manufacturer |

tonyd plays a file from `data/moves` only while it carries `verified` with the digest of exactly this move. After any
change: `tonypi-lab check --write data/moves/<name>.json` (64 random worlds). `tools/try_moves.py` then plays moves on
the body, gentlest first, and writes down what happened.

## The body in the simulator

Every simulator loads Tony through `motion/body_model.py`. Hiwonder's own moves did not work on the pinned PAB47 model
until three things were corrected:

1. **Joint ranges.** The model stopped the hip at -62 degrees; 45 of the 116 original moves drive it further, down to
   -107. The original front get-up fails without that.
2. **Shapes that touch the floor.** The model's collision shapes are shrunk, so lying Tony was 30 mm too thin. The CAD
   outline of every part now touches the floor (and only the floor).
3. **Hands.** The model carries a 57 g gripper servo in each hand. Tony has fixed hands.

Two traps for anyone who writes a test with it:

- The soles and the floor have the same contact priority, and MuJoCo then uses the larger friction. Change **both**, or
  a slippery floor is not slippery.
- A timed servo move starts where the joint **is**, and under load a joint hangs a little below its target. See below.

### How a frame reaches the servos

A stream of frames that each last until the next one keeps every joint setting out from below, and so does a pause that
is sent as a frame: on average the joint is held only half as stiffly. In the simulated daemon he rocked back by 11
degrees at every pause, and walked 38 mm/s when asked for 60. `motion/library.py` now has one rule for tonyd and for
the simulator:

- In a stream (frames up to 100 ms) the servos get the share `ARRIVE` = 40 % of the time to get there.
- A target that did not change is not sent again, unless the joint is more than 10 degrees away from it (a lost frame).

If a real servo should continue from its last target instead of from where it is, the walks come out almost the same,
so this no longer matters. What only the robot can tell: arriving early means 20 small starts and stops a second. Compare
`ARRIVE = 1.0` for heat and for shaking in the IMU.

"Random worlds" below are copies of Tony with other servo gains (10 to 40 N·m/rad), torque (1.25 to 1.9 N·m; "weak":
down to 1.0), damping, weights (±8 %), balance point (±8 mm), joint zeros (±2 degrees each), command delay (up to
40 ms), friction (0.35 to 1.0) and slope (±1 degree; "sloped": ±3).

## Walking

`Walk(forward, side, turn, heading, seconds)` in mm/s and degrees. It gives one pose per frame, 20 frames a second.
`steer()` changes the walk while it runs, `finish()` ends it in the stand. Every walk starts and ends in `stand()`.

- He sways over one foot, then the other, and leans against what the IMU feels. Without an IMU he still walks.
- Before the first step he stands still for a moment (0.15 s, 0.8 s at most) and feels how far he leans: a sloping
  floor, joint zeros that are off, servos that give way. The ankles take that off. Without this he fell in up to 4 of
  10 worlds, nearly always backwards.
- He has no joint that turns the leg, so he turns by sliding both soles while both are on the floor. A turn to a
  heading measures itself with the gyro and corrects up to three times.

`tonypi-lab check` lets every random world steer its own walk, three counts each. Of 64 worlds he stays up and clean in
61 to 63 (`turn_left` 58, `turn_right` 59). Its worlds have servos from 10 to 40 N·m/rad, mostly around 20.

A second set of 48 worlds has servos from 10 to 40 N·m/rad, a third of them are weak and stand on slopes up to 3 degrees,
and he is pushed twice with 0.15 m/s:

| Asked | Still up | Median result |
|---|---|---|
| forward 60 mm/s | 46 of 48 | 55 mm/s |
| forward 80 mm/s | 45 of 48 | 77 mm/s |
| backward 45 mm/s | 46 of 48 | 45 mm/s |
| left 25 mm/s, right 25 mm/s | 47 and 47 of 48 | 26 and 23 mm/s |
| forward 50 mm/s, curving left or right 8 degrees/s | 46 and 45 of 48 | 9 and 8 degrees/s |
| turn 45 degrees on the spot (no push) | 48 left, 46 right of 48 | 44 degrees in 4 s |
| turn 90 degrees (no push) | 48 left, 46 right of 48 | 91 and 84 degrees in 7 s |

How stiff the servos hold hardly matters any more: asked for 60 he makes 57 mm/s with soft servos (below 20 N·m/rad) and
55 with stiff ones.

## Gestures

Each one straightens the legs into the stand while it begins, and ends in the stand. They used to return to the pose
measured at the start. Joints give way a little under load, so after a dozen gestures in a row he leaned by 20 degrees.
Any new move should end in `stand()` too.

The kicks are the only ones on one foot: he shifts 43 mm over the standing foot, swings the other one back and forward
at 0.34 m/s, and puts it down again. They hold in 62 (left) and 61 (right) of 64 random worlds, the other gestures in 61
to 64.

## Lying down

`lie_down` is `get_up_back` played backwards: he squats, puts both hands down behind him, sits and lies back.
`lie_down_front` begins like Hiwonder's crawl: squat, lean onto both hands, slide them forward. In 64 of 64 random worlds he
ends lying, and his centre of mass never comes down faster than 0.13 and 0.22 m/s. Hiwonder's `lie_down` lets him drop at
0.7 m/s. The gate knows this kind of move (`"limits": {"objective": "lie_down"}`): it has to end lying and may not drop
faster than 0.4 m/s. tonyd plays it without the tilt guard and does not take it for a fall. The next move first gets him up,
so `lie_down lie_down_front stand` tries both get-ups without a fall.

## Getting up

`recovery.py` looks at which side is down and picks the move. In 256 simulated falls (other floors, weaker servos,
joints a degree off) he was on his feet after the first try in 95 % and after the second in all but one. With much
stiffer servos (30 N·m/rad) it was the same. The first step waits until every joint can be there, so he also gets up when
he fell with his arms in the air. Both moves end in `stand`.

## Motors off

`stand` with the motors off needs friction in the gears to stay up: with 0.4 N·m 62 of 64 random worlds stay standing,
with 0.3 half of them. `rest` is safe with half of that (0.2 N·m: 64 of 64). So for a longer pause he should go to `rest`
first; `stand` brings him back up from there.

## The neck

The two head servos take a position and report nothing, and the pan servo is known to stick and run to one side.
`Neck` therefore moves a few degrees, looks for the same landmarks in the camera picture, works out how far the view
really turned, and only then takes the next step. When the picture does not move as commanded it stops, and it never
pushes on in the same direction. Rules and limits: docs/CAMERA_HEAD.md and the top of `motion/neck.py`.

## Hiwonder's original moves

116 action groups (`.d6a`, SQLite) in [Hiwonder/TonyPi](https://github.com/Hiwonder/TonyPi) under `ActionGroups/`. The
repository has carried an MIT license since 14 December 2026 (commit fc74c69); before that it had none, which is why
older notes here say so. They ship in `data/original`, frames unchanged (docs/FACTORY_MOTIONS.md has the rest).

Each one was played 12 times in random worlds:

- 86 always end on his feet, 30 sometimes, 4 never: `climb_stairs_1` and `down_floor_1` (made for stairs), `stand_up_back`, and
  `lie_down`, which is supposed to end lying.
- `stand_up_back` never gets him up (0 of 200 falls). The last 8 frames of `sit_ups` do, and `get_up_back` started there.
- Through the daemon with a simulated Tony, each from a proper stand, 81 to 83 of the 84 that are safe worked in a round:
  `put_down_object` falls every time, `chest` and `stand_up_front` now and then.
- `stand_up_front` bends the knees backwards (-59 degrees). That is right for this robot.
- Both original get-ups together: 36 % of falls end standing after three tries.
- `go_forward` walks 45 mm/s, the fast one about 70. `back` hardly moves back.
- `turn_left` turns 5 to 16 degrees per 1.2 s play.
- His `stand` leans on his heels: the centre of mass is 25 mm behind the middle of the soles.

## What the real body still has to confirm

Nothing on this page has run on Tony yet (22 December 2026). First, with the gentlest move first:

1. `tools/measure_body.py`, one minute: does he stay up with the motors off, standing and resting? How stiff do the
   servos hold? (`knee_bends`: joint error against load at three depths. On simulated Tonys with 12 and 30 N·m/rad it
   measured 12.1 and 30.1.)
2. How frames reach the servos: `ARRIVE` 0.4 against 1.0, see above.
3. Joint zeros and directions against the calibration (the model's own values are in use).
4. `stand` and the gestures; `tools/try_moves.py lie_down lie_down_front stand` for the get-ups; then walking and turning,
   and the kicks last.
5. The original moves that end on his feet in simulation.

Both tools keep the whole course of every move (`tools/tape.py`: joints told and measured, balance, what the simulator
beside him expected) in `~/.local/share/tonypi/trials/<time>/`, so the simulator can be compared with him afterwards.
