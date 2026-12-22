# Tony's moves

What Tony can do with his body, where each move lives, and how sure we are of it. Joint names and degrees are the
Motion Lab's (docs/MOTION_LAB.md). **"In simulation" means exactly that**: the last section lists what the real body
still has to confirm.

| Move | Where | How it was made |
|---|---|---|
| `stand` | `data/moves/`, the same pose as `motion/gait.py` `stand()` | Computed: centre of mass over the middle of the soles |
| `rest` | `data/moves/` | Down into a low squat that stays up with the motors off; `stand` brings him back up |
| `get_up_front`, `get_up_back` | `data/moves/`, chosen by `motion/recovery.py` | Hiwonder's moves, tuned in thousands of simulated falls |
| `walk_forward`, `walk_backward`, `step_left`, `step_right`, `step_in_place`, `turn_left`, `turn_right` | `data/moves/`, steered by `motion/gait.py` `Walk` | A formula that watches the IMU 20 times a second |
| 34 gestures | `data/moves/` | Designed for this body: arms, waving, pointing, bowing, crouching |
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
- A timed servo move starts where the joint **is**, not where it was told to be. Frames shorter than their move time
  (a new target before the last one is reached) therefore lose part of every step: send a walk's frames with the frame
  time as the move time.

"Random worlds" below are copies of Tony with other servo gains (10 to 40 N·m/rad), torque (1.25 to 1.9 N·m; "weak":
down to 1.0), damping, weights (±8 %), balance point (±8 mm), joint zeros (±2 degrees each), command delay (up to
40 ms), friction (0.35 to 1.0) and slope (±1 degree; "sloped": ±3).

## Walking

`Walk(forward, side, turn, heading, seconds)` in mm/s and degrees. It gives one pose per frame, 20 frames a second, and
the move time of a frame has to be the frame time. `steer()` changes the walk while it runs, `finish()` ends it in the
stand. Every walk starts and ends in `stand()`.

- He sways over one foot, then the other, and leans against what the IMU feels. Without an IMU he still walks.
- Before the first step he stands still for a moment (0.15 s, 0.8 s at most) and feels how far he leans: a sloping
  floor, joint zeros that are off, servos that give way. The ankles take that off. Without this he fell in up to 4 of
  10 worlds, nearly always backwards.
- He has no joint that turns the leg, so he turns by sliding both soles while both are on the floor. A turn to a
  heading measures itself with the gyro and corrects up to three times.

`tonypi-lab check` lets every random world steer its own walk, three counts each. Of 128 worlds he stays up and clean in
127 (`walk_forward`, `step_in_place`, `step_right`), 126 (`walk_backward`, `step_left`) and 125 (both turns).

A second set of 48 worlds has stiffer servos, a third of them are weak and stand on slopes up to 3 degrees, and he is
pushed twice with 0.15 m/s:

| Asked | Still up | Median result |
|---|---|---|
| forward 60 mm/s | 47 of 48 | 49 mm/s |
| forward 80 mm/s | 47 of 48 | 70 mm/s |
| backward 45 mm/s | 46 of 48 | 40 mm/s |
| left 25 mm/s, right 25 mm/s | 48 and 47 of 48 | 25 and 30 mm/s |
| forward 50 mm/s, curving left or right 8 degrees/s | 48 and 47 of 48 | 7 and 8 degrees/s |
| turn 45 degrees on the spot (no push) | 48 left, 47 right of 48 | 44 and 42 degrees in 5 s |
| turn 90 degrees (no push) | 48 of 48 | 88 degrees in 7 s |

How stiff the servos hold decides the speed more than anything else: with 12 N·m/rad (the model's value) forward 60
gives 38 mm/s and backward 45 hardly moves him, with 40 N·m/rad they give 55 and 52. We do not know Tony's value yet.

## Gestures

Each one straightens the legs into the stand while it begins, and ends in the stand. They used to return to the pose
measured at the start. Joints give way a little under load, so after a dozen gestures in a row he leaned by 20 degrees.
Any new move should end in `stand()` too.

## Getting up

`recovery.py` looks at which side is down and picks the move. In 256 simulated falls (other floors, weaker servos,
joints a degree off) he always ended on his feet within four tries, 98 % after the first. With much stiffer servos
(30 N·m/rad): 99 %. Both moves end in `stand`.

## Motors off

`stand` with the motors off needs a lot of friction in the gears to stay up: with 0.45 N·m 60 of 64 random worlds stay
standing, with 0.3 only 16. `rest` is safe with less than half of that (0.2 N·m: 64 of 64). So for a longer pause he
should go to `rest` first; `stand` brings him back up from there.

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
- `stand_up_front` bends the knees backwards (-59 degrees). That is right for this robot.
- Both original get-ups together: 36 % of falls end standing after three tries.
- `go_forward` walks 45 mm/s, the fast one about 70. `back` hardly moves back.
- `turn_left` turns 5 to 16 degrees per 1.2 s play.
- His `stand` leans on his heels: the centre of mass is 25 mm behind the middle of the soles.

## What the real body still has to confirm

Nothing on this page has run on Tony yet (22 December 2026). First, with the gentlest move first:

1. Motors off while he stands and while he rests: does he stay up?
2. Servo stiffness: joint error against load in a crouch.
3. Joint zeros and directions against the calibration (the model's own values are in use).
4. `stand`, the gestures, the get-ups, then walking and turning.
5. The original moves that end on his feet in simulation.
