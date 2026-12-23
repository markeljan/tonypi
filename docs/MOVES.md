# Tony's moves

What Tony can do with his body, where each move lives, and how sure we are of it. Joint names and degrees are the
Motion Lab's (docs/MOTION_LAB.md). **"In simulation" means exactly that**: the last section lists what the real body
still has to confirm.

| Move | Where | How it was made |
|---|---|---|
| `stand` | `data/moves/`, the same pose as `motion/gait.py` `stand()` | Computed: centre of mass over the middle of the soles |
| `rest` | `data/moves/` | Down into a low squat that stays up with the motors off; `stand` brings him back up |
| `lie_down`, `lie_down_front` | `data/moves/` | Onto his hands first, then gently on his back or his front |
| `get_up_front`, `get_up_back` | `data/moves/`, chosen by `motion/recovery.py` | Hiwonder's moves; the second one tuned in thousands of simulated falls |
| `walk_forward`, `walk_backward`, `step_left`, `step_right`, `step_in_place`, `turn_left`, `turn_right` | `data/moves/`, steered by `motion/gait.py` `Walk` | A formula that watches the IMU 20 times a second |
| 44 gestures | `data/moves/` | Designed for this body: arms, waving (`wave` is `wave_right`), pointing, bowing, squatting, punches, kicks, a dance |
| 10 gestures for talking | `data/moves/talk_*.json`, picked by `voice/hands.py` | Small, 1.5 to 2.2 s: a hand opens, offers, beats time, weighs. No brain knows them; tonyd plays them by the way (`aside`), as it does the gestures of the arms alone that he puts into his words as a sign (`SIGNS` in `voice/hands.py`). The tag `talk` is all a new one needs |
| 10 poses and `model` | `data/moves/pose_*.json`, `model.json` | Held for a photo: hand on the hip, disco, hero, archer, teapot, victory, fly, ta-da, robot, crane. `model` goes through six of them |
| Look around | `motion/neck.py` `Neck` | Small steps, each checked with the camera |
| Hiwonder's 116 originals | `data/original/`, results in `data/original_moves.json` | Recorded by the manufacturer |

tonyd plays a file from `data/moves` only while it carries `verified` with the digest of exactly this move. After any
change: `tonypi-lab check --write data/moves/<name>.json` (64 random worlds). `tools/try_moves.py` then plays moves on
the body, gentlest first, and writes down what happened.

## The body in the simulator

Every simulator loads Tony through `motion/body_model.py`: the pinned PAB47 model, which is the CAD of a TonyPi Pro, plus
what did not fit Tony. On 23 December 2026 all of it was compared with recordings of the real one from October (four
get-ups from the back, one that failed with an arm that hung, one from the front, and leaning sideways until he fell) and
with eleven pictures the iPhone took of him then.

1. **Joint zeros** (`lab/calibration.py`), by far the largest error: the table measured on a TonyPi Pro was 22 degrees off
   at Tony's hips, 15 at the knees and 11 at the shoulders. Every pose in degrees came out bent by that. The new zeros
   come from the pictures and agree within 2 degrees with a fit of the recorded get-ups. They are close to Hiwonder's own
   zero pose (action group `0`).
2. **Joint ranges.** The model stopped the hip at -62 degrees; Hiwonder's moves drive it to -85. The ankles stop at 28.5
   degrees outward: that is where the real ones stopped.
3. **Shapes that touch the floor.** The model's collision shapes are shrunk, so lying Tony was 30 mm too thin. The CAD
   outline of every part above the ankles now touches the floor (and only the floor).
4. **Feet.** The soles are 60 mm out, 27 in, 50 back and 59 ahead of the ankle's axis. The servo that rolls the ankle sits
   on the foot plate and turns with it; in the model it hung from the shank and lifted a tilted foot off the floor.
5. **Hands and weight.** Fixed hands instead of two 57 g gripper servos, 11 mm shorter; the battery in the middle.
6. **Servos** hold with 32 N·m/rad (from the get-ups: 33 ± 2), not with the model's 12.

With this the recordings come out as they were: Hiwonder's get-ups work in 18 of 24 (back) and 24 of 24 worlds (front), the
failed one fails in 24 of 24, and leaning sideways he tips over where he did.

His accelerometer showed him 3 degrees further forward than the pictures. Its z axis reads 0.05 g too high; tonyd takes that
off and measures it again whenever he has lain still on his back and on his face.

Two traps for anyone who writes a test with it:

- The soles and the floor have the same contact priority, and MuJoCo then uses the larger friction. Change **both**, or
  a slippery floor is not slippery.
- A timed servo move starts where the joint **is**, and under load a joint hangs a little below its target. So tonyd and the
  simulator do not send a target again that did not change, unless the joint is more than 10 degrees away from it.

"Random worlds" below are copies of Tony (`lab/worlds.py`) with other servo stiffness (32 ± 6 N·m/rad), torque (1.5 ± 0.12
N·m), weight (± 4 %), friction (0.95 ± 0.2 times the model's), floor slope (± 1.5 degrees both ways), every joint off by
± 1.2 degrees and both ankles by another ± 1.5. The number after ± is one standard deviation.

## Walking

`Walk(forward, side, turn, heading, seconds)` in mm/s and degrees. It gives one pose per frame, 20 frames a second.
`steer()` changes the walk while it runs, `finish()` ends it in the stand. Every walk starts and ends in `stand()`.

- He sways over one foot, then the other, and leans against what the IMU feels. Without an IMU he still walks.
- Before the first step he stands still for a moment (0.15 s, 0.8 s at most) and feels how far he leans: a sloping
  floor, joint zeros that are off, servos that give way. The ankles take that off. Without this he fell in up to 4 of
  10 worlds, nearly always backwards.
- He has no joint that turns the leg, so he turns by sliding both soles while both are on the floor. A turn to a
  heading measures itself with the gyro and corrects up to three times.

`tonypi-lab check` lets every random world steer its own walk, three counts each. Of 64 worlds he stays up and clean in 60
or 61, for each of the seven.

Another 64 worlds, 5 seconds each; walking, he is pushed twice with 0.15 m/s:

| Asked | Still up | Median result |
|---|---|---|
| forward 60 mm/s | 64 | 63 mm/s |
| forward 80 mm/s | 61 | 86 mm/s |
| backward 45 mm/s | 64 | 43 mm/s |
| left 25 mm/s, right 25 mm/s | 64 and 64 | 31 and 27 mm/s |
| forward 50 mm/s, curving left or right 8 degrees/s | 60 and 63 | 7.7 and 6.0 degrees/s |
| turn 45 degrees on the spot (no push) | 64 left, 64 right | 41 degrees in 6 s |
| turn 90 degrees (no push) | 64 left, 64 right | 85 degrees in 11 to 12 s |

Until 23 December the servos got only 40 % of each short frame, because the soft servos of the old model sagged otherwise.
With the real stiffness that made 20 small starts and stops a second, which kept the ankles and hips at their torque limit.
Now a servo has the whole frame, and the walks are both steadier and exactly as fast as asked.

## Gestures

Each one straightens the legs into the stand while it begins, and ends in the stand. They used to return to the pose
measured at the start. Joints give way a little under load, so after a dozen gestures in a row he leaned by 20 degrees.
Any new move should end in `stand()` too.

The kicks are the only ones on one foot: he shifts his weight over the standing foot, swings the other one back and
forward, and puts it down again. Meanwhile he leans up to 28 degrees, which the file declares. They hold in 61 (left) and
58 (right) of 64 random worlds, the other gestures in 58 to 64. What fails in the rest is nearly always one servo pushing
at its limit for longer than a quarter of a second, not his balance: both soles stand on the floor, the joints are a
degree or two off, and stiff servos then push against each other.

## Poses

Each pose is held for about two seconds, long enough for a photo. The arms are free, and the torso moves sideways and
forward until the weight is where it should be: over the middle of both soles, or over the left one when the right heel
comes up. Then the weight shifts first and the heel follows; done at the same time he fell over backwards in 4 of 192
simulated worlds. `pose_crane` stands on the left foot for almost two seconds, right knee up, and is the hardest one: try it
last on the real body. All of them hold in 60 to 64 of 64 random worlds and he falls in none.

## Lying down

`lie_down` is `get_up_back` played backwards: he squats, puts both hands down behind him, sits and lies back.
`lie_down_front` begins like Hiwonder's crawl: squat, lean onto both hands, slide them forward. In 64 of 64 random worlds he
ends lying, and his centre of mass comes down at 0.14 and 0.24 m/s (0.36 at most). Hiwonder's `lie_down` lets him drop at
0.7 m/s. The gate knows this kind of move (`"limits": {"objective": "lie_down"}`): it has to end lying and may not drop
faster than 0.4 m/s. tonyd plays it without the tilt guard and does not take it for a fall. The next move first gets him up,
so `lie_down lie_down_front stand` tries both get-ups without a fall.

## Getting up

`recovery.py` looks at which side is down and picks the move. `get_up_front` is Hiwonder's own, which never failed on
Tony; `get_up_back` is theirs, tuned. In 1152 simulated falls (96 random worlds with each of 12 seeds) he always came back
to his feet: 1101 times with the first try, 41 times with the second, and 10 times he had caught himself. The 40 falls onto
his side need nothing special, either move also turns him over. What had kept him on his back in 1 % of the falls was the
push with both arms (the fifth keyframe): servos at three quarters of their strength need 0.8 s for it, not 0.5. The first
step waits until every joint can be there, so he also gets up when he fell with his arms in the air. Both moves end in
`stand`.

A joint that hangs somewhere (the right arm did, in the one get-up that failed on the real Tony) is let go for a moment and
told again (`tonyd/motor.py`).

## Motors off

`stand` with the motors off needs friction in the gears to stay up: with 0.25 N·m 63 of 64 random worlds stay standing,
with 0.15 a third of them. `rest` needs 0.15 N·m for all 64. The real Tony stood for hours in Hiwonder's stand, whose knees
and arms this one has. For a longer pause he should still go to `rest`; `stand` brings him back up from there.

## The neck

The two head servos take a position and report nothing, and the pan servo is known to stick and run to one side.
`Neck` therefore moves a few degrees, looks for the same landmarks in the camera picture, works out how far the view
really turned, and only then takes the next step. When the picture does not move as commanded it stops, and it never
pushes on in the same direction. Rules and limits: docs/CAMERA_HEAD.md and the top of `motion/neck.py`.

## Hiwonder's original moves

116 action groups (`.d6a`, SQLite) in [Hiwonder/TonyPi](https://github.com/Hiwonder/TonyPi) under `ActionGroups/`. The
repository has carried an MIT license since 14 December 2026 (commit fc74c69); before that it had none, which is why
older notes here say so. They ship in `data/original`, frames unchanged (docs/FACTORY_MOTIONS.md has the rest).

`tools/check_originals.py` plays each one in 24 random worlds, from Hiwonder's stand (the get-ups from the floor):

- 92 of the 116 end on his feet in 22 to 24 worlds. In one world he falls whatever he plays: even that stand is too far
  back there. `tools/try_moves.py --original` takes these 92.
- The others are for stairs and hurdles (`climb_stairs`, `down_floor`, `hurdles`), long sequences (`17`, `20` to `24`,
  `creep_forward`, `sit_ups`), steps with a ball in his hands (`catch_ball_go`), fast kicks and starts, and `lie_down`,
  which is supposed to end lying.
- From random falls `stand_up_front` gets him up in 64 of 64, `stand_up_back` in 48. (With the old zeros and body the
  second one never did, while the real Tony got up with it 16 times of 17.)
- `stand_up_front` bends the knees backwards (-73 degrees). That is right for this robot.
- `go_forward` walks 50 mm/s, the fast one about 80. `back` hardly moves back. `turn_left` turns 6 degrees per 1.2 s
  play, `turn_right` 10.
- His `stand` leans on his heels: the centre of mass is 9 mm behind the middle of the soles.

## What the real body still has to confirm

Nothing on this page has run on Tony yet (23 December 2026). In this order, the gentlest first:

1. `lie_down`, `stand`, `lie_down_front`, `stand`, and a few seconds of rest each time he lies: both get-ups without a
   fall, and his accelerometer measures its zero point.
2. `tools/measure_body.py`, one minute: does he stay up with the motors off, standing and resting? How stiff do the
   servos hold? (`knee_bends`: joint error against load at three depths.)
3. The gestures, then walking and turning, and the kicks last.
4. The original moves that end on his feet in simulation.

Both tools keep the whole course of every move (`tools/tape.py`: joints told and measured, balance, what the simulator
beside him expected) in `~/.local/share/tonypi/trials/<time>/`, so the simulator can be compared with him afterwards.
