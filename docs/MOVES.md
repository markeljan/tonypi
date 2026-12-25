# Tony's moves

What Tony can do with his body, where each move lives, and how sure we are of it. Joint names and degrees are the
Motion Lab's (docs/MOTION_LAB.md). **"In simulation" means exactly that**: the last section says what the real body has
shown and what it still has to confirm.

| Move | Where | How it was made |
|---|---|---|
| `stand`, also called `ready` | `data/moves/`, the same pose as `motion/gait.py` `stand()`. Once somebody has shown him how to stand, only `ready` means this one (docs/CORE.md) | Computed: centre of mass over the middle of the soles |
| `rest` | `data/moves/` | Down into a low squat that stays up with the motors off; `stand` brings him back up |
| `lie_down`, `lie_down_front` | `data/moves/` | Onto his hands first, then gently on his back or his front |
| `kneel`, `sit_down` | `data/moves/` | Down onto his knees, where both hands are free, or onto his seat, where he needs them |
| `get_up_kneeling`, `get_up_sitting` | `data/moves/`, chosen by `motion/recovery.py` | From there over his hands or over his back; the ends are those of the two get-ups below |
| `get_up_front`, `get_up_back` | `data/moves/`, chosen by `motion/recovery.py` | Hiwonder's moves; the second one tuned in thousands of simulated falls |
| `walk_forward`, `walk_backward`, `step_left`, `step_right`, `step_in_place`, `turn_left`, `turn_right` | `data/moves/`, steered by `motion/gait.py` `Walk` | A formula that watches the IMU 20 times a second and balances with the ankles |
| 52 gestures | `data/moves/` | Designed for this body: arms, waving (`wave` is `wave_right`), pointing, bowing, squatting, punches, kicks, two dances, and seven with people (`high_five`, `shake_hands`, `fist_bump`, `peekaboo` ...). The kicks balance (`motion/balance.py`) |
| `dance_disco` and its tune | `data/moves/`, `motion/tunes.py` | Twenty seconds at 120 beats a minute: hips from side to side, pointing, the robot, wings. In every pose he arrives on a beat. The tune is written in notes and made when it is needed, and the voice, which has the loudspeaker, plays it (docs/MIND.md) |
| `dance_1`, `dance_2` ... and their tunes | `data/dreams.json`, `lab/dance.py`, `motion/tunes.py` | His own: he makes them up in the simulator from what he has dreamed, and the tune is made from the dance (docs/MOTION_LAB.md) |
| `push_ups` | `data/moves/` | Over his hands into a plank, three times down and up, and then he stays on his front |
| 10 gestures for talking | `data/moves/talk_*.json`, picked by `voice/hands.py` | Small, 1.5 to 2.2 s: a hand opens, offers, beats time, weighs. No brain knows them; tonyd plays them by the way (`aside`), as it does the gestures of the arms alone that he puts into his words as a sign (`SIGNS` in `voice/hands.py`). The tag `talk` is all a new one needs |
| `one_leg_left`, `one_leg_right` | `data/moves/` | "Can you balance on one leg?": five seconds on that leg, the other knee up, arms out like on a tightrope. The ankle balances |
| 10 poses and `model` | `data/moves/pose_*.json`, `model.json` | Held for a photo: hand on the hip, disco, hero, archer, teapot, victory, fly, ta-da, robot, crane. `model` goes through six of them. The ones on one leg balance |
| Look around | `motion/around.py` `look_around` | Turns his head, or his whole body, to the left, to the right and back, and joins what he saw into one wide picture |
| Turn to somebody | `motion/around.py` `face`, `turn_by` | Looks who is there, ahead, to the left and to the right, and turns to them; or turns by so many degrees |
| Come, and go back | `motion/going.py` `come`, `go_back` | Turns to somebody, walks up and stops in front of them; or walks back to his place |
| Turn the head | `motion/neck.py` `Neck`; to the side only with `TONYPI_PAN=1` | Small steps, each checked with the camera |
| Hiwonder's 116 originals | `data/original/`, results in `data/original_moves.json` | Recorded by the manufacturer |

tonyd plays a file from `data/moves` only while it carries `verified` with the digest of exactly this move. After any
change: `tonypi-lab check --write data/moves/<name>.json` (64 random worlds). `tools/try_moves.py` then plays moves on
the body, gentlest first, and writes down what happened.

After a correction of the simulator all of them have to be checked again: `tonypi-lab check --write data/moves/*.json`.
`verified.simulator` names the simulator a move was checked in, and `tests/test_check.py` fails while any is from another one.

## The body in the simulator

Every simulator loads Tony through `motion/body_model.py`: the pinned PAB47 model, which is the CAD of a TonyPi Pro,
plus what did not fit Tony. On 23 December 2026 all of it was compared with recordings of the real one from October
(four get-ups from the back, one that failed with an arm that hung, one from the front, and leaning sideways until he
fell), with eleven pictures the iPhone took of him then, and with his first moves on his carpet.

1. **Joint zeros** (`lab/calibration.py`), by far the largest error: the table measured on a TonyPi Pro was 22 degrees
   off at Tony's hips, 15 at the knees and 11 at the shoulders. Every pose in degrees came out bent by that. The new
   zeros come from the pictures and agree within 2 degrees with a fit of the recorded get-ups. They are close to
   Hiwonder's own zero pose (action group `0`).
2. **Joint ranges.** The model stopped the hip at -62 degrees; Hiwonder's moves drive it to -85. The ankles stop at 28.5
   degrees outward: that is where the real ones stopped.
3. **Shapes that touch the floor.** The model's collision shapes are shrunk, so lying Tony was 30 mm too thin. The CAD
   outline of every part above the ankles now touches the floor (and only the floor).
4. **Feet.** The soles are 60 mm out, 27 in, 50 back and 59 ahead of the ankle's axis. The servo that rolls the ankle
   sits on the foot plate and turns with it; in the model it hung from the shank and lifted a tilted foot off the floor.
5. **Hands and weight.** Fixed hands instead of two 57 g gripper servos, 11 mm shorter; the battery in the middle, and
   his whole weight 15 mm further in front (next section but one).
6. **Servos** hold with 32 N·m/rad (from the get-ups: 33 ± 2), not with the model's 12.
7. **The floor.** Tony stands on a carpet, not on a board. Each sole has five springy pads (heel, toes, middle), and he
   sinks in: 0.7 mm in a typical world, 0.9 in the first moves on his own carpet. More about that below.

With this the recordings come out as they were: Hiwonder's get-ups work in 18 of 24 (back) and 24 of 24 worlds (front)
on a board, the failed one fails in 24 of 24, and leaning sideways he tips over where he did.

His accelerometer showed him 3 degrees further forward than the pictures. Its z axis reads 0.05 g too high; tonyd takes
that off and measures it again whenever he has lain still on his back and on his face.

Two traps for anyone who writes a test with it:

- The pads of the soles are the only thing of his feet that touches the floor, with a higher contact priority than the
  floor: their friction and their softness count, not the floor's. Set them with a `Variant` (`lab/physics.py`).
- A timed servo move starts where the joint **is**, and under load a joint hangs a little below its target. So tonyd and
  the simulator do not send a target again that did not change (tonyd does when the joint should be there and is more
  than 10 degrees away: then a frame was lost).

"Random worlds" below are copies of Tony (`lab/worlds.py`) with other servo stiffness (32 ± 6 N·m/rad), torque (1.5 ±
0.12 N·m), weight (± 4 %), friction (0.95 ± 0.2 times the model's), carpet (he sinks in 0.7 ± 0.35 mm, from a board to
1.4), floor slope (± 1.5 degrees both ways), every joint off by ± 1.2 degrees and both ankles by another ± 1.5. The
number after ± is one standard deviation. A move that steers by the balance sensor gets one with the faults of the real
one (`lab/feel.py`, which is tonyd's own `senses.py`): the pitch gyro in steps of 15.6 degrees/s, zero points that are a
little off, a board that sits a degree crooked, and readings that are 16 ms old when the servos have their answer.

## On a carpet

In the first moves on the real carpet he tipped 0.09 degrees for every millimetre that his weight moved forward or back,
several times more than on a board, and leaned 3 degrees at the end instead of 1. The simulated carpet does the same:
with his weight in the middle of the soles he is fine, 25 mm further the pads on that side sink in, he tips with them,
and that moves his weight further. The limit is about a third of a sole, not its edge. On one leg there is no such place
at all.

So the moves of 23 December do three things:

- **Weight in the middle.** 28 gestures were bent anew: whatever the arms do, the hips take the weight back over the
  middle of both soles.
- **The ankles balance**, in every walk, in whatever stands on one leg and at the end of a get-up (next sections).
- **Slower steps back and shorter ones forward**, 32 and 50 mm/s instead of 45 and 60.

## Where his weight is

The moves are made for the weight of the model, and the first ones were made for a wrong one. The CAD puts it 15 mm too
far back. Four things say so, and none of them knows of the others:

- **He fell.** On 23 December five of six turns of the real Tony ended on his face, within a second or two. The
  simulated one did that with 15 mm in 8 of 32 worlds, with 20 in 28 of 48, with 25 in 38 of 48, and with none or 5 mm in
  hardly any.
- **He leaned** 2 to 4 degrees forward on his carpet, standing with his joints at 1. That is 15 mm, too.
- **Somebody set him up by hand** so that he stood by himself with his motors off. In the simulator he stands there with
  any weight from 5 mm behind to 40 mm in front of the CAD's.
- **Hiwonder's own moves** were made on a real robot. 1744 tries (109 moves, 16 random worlds each, without the ones for
  stairs, hurdles and lying down):

| his weight is further in front than in the CAD by | 0 mm | 10 | 15 | 20 | 27 |
|---|---|---|---|---|---|
| Hiwonder's moves end on his feet | 79 % | 91 % | 96 % | 94 % | 80 % |

In their stand his weight is then 2 mm from the middle of the soles. The stand that was computed here for the CAD's
weight had it 17 mm in front of the middle, without anybody knowing, and all moves began and ended there.

So since the afternoon of that day the model has these 15 mm (`FRONT_MM` in `motion/body_model.py`), and the hips are 25
mm further back in the stand, in every step and in every move that stands on his soles. That is 7 mm more than
Hiwonder's: his joints give way forward under load, and like this 1680 tries of 70 moves hold in 99 % with his weight
where the model has it and in 90 % when it is 14 mm in front of that or behind it. A move should forgive a centimetre to
either side: a cable may pull, a joint may be a little off.

`tools/find_middle.py` measures what is left on the body: he rocks on his ankles, further each time as far as that is
safe, and stops at each angle. His soles tip little while his weight is near the middle and three times as much near an
edge; the simulator says which weight explains the course. Whatever adds the same to every angle, a sloping floor or a
sensor that is off, does not matter. Tried on simulated Tonys whose weight it was not told: 20 mm, found 21 give or take
3; 16, found 16 ± 2; 10, found 9 ± 2; 0, found 1 ± 3. With `--write` it puts his hips back (or forward) in every move, up
to 8 degrees: ankles and hips turn against each other, so his torso stays upright and all balancing goes on as before.

## Balancing on one leg

A move file with `"balance": "left"` or `"right"` names the leg that carries him, and tonyd plays it through
`motion/balance.py`: 20 times a second the ankle of that leg takes off what the balance sensor says he leans away from
the pose, at most 8 degrees and 60 degrees/s. It works against how far, how fast and how long he leans. In kicks, crane,
the heel-up poses and `model` he fell in every second world on the carpet without it. With it, in 192 other worlds each,
in which his weight is also up to 2 cm from where the model has it:

| | clean | fell |
|---|---|---|
| `kick_left`, `kick_right` | 177, 184 | 13, 7 |
| `one_leg_left`, `one_leg_right`, `pose_crane` | 187, 183, 186 | 5, 6, 5 |
| `pose_disco`, `pose_hip`, `model` | 179, 180, 175 | 11, 11, 12 |

With his weight where the model has it 384 worlds each had given 0 to 7 falls: on one leg it is his weight that counts.
How long he stands there does not: ten seconds went as well as two. On one leg he leans 1 degree further forward than
the middle of the sole asks for. Like this 14 mm more weight in front or behind cost him the same, 5 falls of 64.

The numbers in `balance.py` were picked so that they also hold when his servos answer 24 ms later than we think (59 to
62 of 64). A stop freezes him in the middle of it like in any other move, and the twin beside him balances the same way,
so that it still knows how the move will end.

## Walking

`Walk(forward, side, turn, heading, seconds)` in mm/s and degrees. It gives one pose per frame, 20 frames a second.
`steer()` changes the walk while it runs, `finish()` ends it in the stand. Every walk starts and ends in `stand()`.

- He sways over one foot, then the other. What the IMU feels goes to the hips and four times as much to the ankles, most
  of it against how fast he tips. Without an IMU he still walks, on a firm floor.
- Before the first step he stands still for a moment (0.15 s, 0.8 s at most) and feels how far he leans: a sloping
  floor, joint zeros that are off, servos that give way. The ankles take that off. Without this he fell in up to 4 of
  10 worlds, nearly always backwards.
- He goes on measuring that while he walks, against the lean that is normal for the gait (`level_at`: 3.5 degrees in a
  walk, 5 in a turn). Once he has turned round, a sloping floor tips him the other way: with the correction from
  before the first step he fell in one of twenty turns of 140 degrees, now in one of sixty.
- When he leans to one side, his body moves over, 2 mm for a degree. A foot that carries too much never comes free of
  a carpet. It is no more than that on purpose: a version that added the lean up fell nearly twice as often on a
  hard floor.
- He has no joint that turns the leg, so he turns by sliding both soles while both are on the floor, and only while they
  carry about the same weight. The foot that then swings back has to be in the air. On a carpet it dragged and turned
  him back: 8 of 100 turns ended where they had begun, or on the wrong side. So in a turn the sway and the ankles bring
  him further over the standing foot than in a walk, and it is 2 of 100. A turn to a heading measures itself with the
  gyro and corrects up to three times.
- How fast he turns is how far his soles slide with every step, and the more the floor grips them, the more that shakes
  him. Nobody has measured how much his carpet grips. On simulated carpets with a friction of 1.5 to 2 instead of about
  1 he fell in 13 of 100 turns at 15 degrees a second, and in 5 at 12, which is what he does since 2026-12-24 (384 turns
  each). Walking does not mind the grip. 39 degrees take 8 s now instead of 6; on a floor that grips he needs more
  steps for the same turn, and gives up after 4 s and a third of a second for every degree.
- He begins with the right foot, but a turn to the left on the spot with the left one, so that both turns are mirror
  images. Begun with the outer foot, three counts carried him 2 cm back on average, up to 5 on some carpets. Now it is
  nothing on average. In a single turn it is still 5 cm one way or the other, by chance and by the carpet.

`tonypi-lab check` lets every random world steer its own walk, three counts each, and it counts only if he went the way
he should: 59 to 62 of 64 for each of the seven. In 1792 such walks and turns, in other worlds than the numbers were
tuned in and with his weight up to 2 cm off, he fell 46 times, still with the faster turns. With the numbers from before
the carpet he fell in one of ten, without any error in his weight.

Another 64 worlds, 5 seconds each; walking, he is pushed twice with 0.15 m/s:

| Asked | Still up | Median result |
|---|---|---|
| forward 50 mm/s | 60 | 51 mm/s |
| forward 60, 80 mm/s | 60, 49 | 63, 82 mm/s |
| backward 32 mm/s | 62 | 40 mm/s |
| backward 45 mm/s | 59 | 57 mm/s |
| left 25 mm/s, right 25 mm/s | 62 and 62 | 26 and 25 mm/s |
| forward 50 mm/s, curving left or right 8 degrees/s | 61 and 58 | 2.3 and 1.6 degrees/s |
| turn 45 degrees on the spot (no push) | 62 left, 60 right | 38 and 38 degrees in 8 s |
| turn 90 degrees (no push) | 62 left, 60 right | 81 and 82 degrees in 15 s |

A carpet holds the soles, so turning takes longer than on a board, and a curve hardly bends.
In the simulator the pads also creep a little under a sideways load. How far the real one turns has to be seen.

## Gestures

Each one straightens the legs into the stand while it begins, and ends in the stand. They used to return to the pose
measured at the start. Joints give way a little under load, so after a dozen gestures in a row he leaned by 20 degrees.
Any new move should end in `stand()` too, and keep his weight within a centimetre of the middle of the soles.

An arm that goes up in one keyframe gets the time for it: a joint that turns more than 60 degrees does at most 125 degrees
a second on average. The servos can do 215 to 240, but a move eases in and out: at 160 degrees a second the shoulders
ended 20 degrees late, now it is 10.

The kicks are the only ones on one foot: he shifts his weight over the standing foot, swings the other one back and
forward, and puts it down again. Meanwhile he leans up to 28 degrees, which the file declares. They hold in 60 (left)
and 62 (right) of 64 random worlds, the other gestures in 58 to 63. What fails in the rest: in one or two worlds his
weight is so far off that he cannot stand, and in the others a servo at the hip pushes at its limit for longer than a
quarter of a second, because both soles stick to the floor and the joints are a degree or two off.

**With people:** `high_five`, `shake_hands` and `fist_bump` hold the right hand out for about two seconds. `peekaboo`
hides his face behind both hands and opens them; `facepalm`, `stretch` and `air_guitar` are what they are called. In 128
other random worlds each holds in 121 to 124, only `stretch` in 113: with both arms up he is tall, and he falls when his
weight is more than a centimetre off. It is the shakiest gesture. Somebody will touch that hand, so it was hit in the
simulator (a push of 80 ms, 24 worlds). His fist and the hand he offers take 0.3 newton seconds from the front and 0.4
from any other side. The hand held up for `high_five` takes 0.2 from the front, a gentle tap: that high up a push tips
him sooner. A real slap throws him on his back.

## Poses

Each pose is held for about two seconds, long enough for a photo. The arms are free, and the torso moves sideways and
forward until the weight is where it should be: over the middle of both soles, or over the left one when the right heel
comes up. Then the weight shifts first and the heel follows. `pose_crane` stands on the left foot for almost two
seconds, right knee up, and is the hardest one: try it last on the real body. All of them hold in 59 to 63 of 64 random
worlds.

## Lying down

`lie_down` is `get_up_back` played backwards: he squats, puts both hands down behind him, sits and lies back.
`lie_down_front` begins like Hiwonder's crawl: squat, lean onto both hands, slide them forward. In 62 of 64 random
worlds he comes down gently; in the other two he can hardly stand. His centre of mass came down at 0.11 and 0.23 m/s
when that was measured, with the stand from before (0.4 at most). Hiwonder's `lie_down` lets him drop at 0.7 m/s. The
gate knows this kind of move (`"limits": {"objective": "lie_down"}`): it has to end lying and may not drop faster than
0.4 m/s. tonyd plays it without the tilt guard and does not take it for a fall. The next move first gets him up, so
`lie_down lie_down_front stand` tries both get-ups without a fall.

`push_ups` is of the same kind: down over his hands as for `kneel`, legs back into a plank, three push-ups, and gently
onto his front. His hands stay where they are while the elbows go out to the sides (shoulder roll 20 to 62 degrees, elbow
-8 to -60), and his shoulders come down by 3 cm. Deeper works too, but then the elbows are at their limit; like this
elbow and shoulder reach 0.9 of it for moments. It takes 13 seconds and holds in 63 of 64 worlds and in 124 of 128
others. Asked for more of them he gets up and starts over.

The floor that all this needs, down and up again, in cm from where his weight stands at first (enough in 9 of 10 random
worlds). `tools/try_moves.py --watch` asks the desk camera for that much before it lets him:

| | ahead | behind | to each side | then he stands |
|---|---|---|---|---|
| `lie_down` | 16 | 35 | 30 | 3 cm further back (0 to 8) |
| `lie_down_front` | 61 | 11 | 36 | 25 cm further ahead (23 to 28) |
| `push_ups` | 45 | 17 | 31 | 10 cm further ahead (7 to 13) |
| `kneel` | 37 | 15 | 17 | about where he stood (7 back to 7 ahead) |
| `sit_down` | 17 | 43 | 32 | 8 cm further back (3 to 14) |

## Kneeling and sitting

`kneel`: he bows until both hands are on the floor, lets his knees down, sits back and straightens up. There both hands
are free and nothing has to hold him, so this is where he can talk for long without warming his knees: he stays up with
the motors off, and every gesture of the arms works with the legs off (47 gestures in 27 random worlds each, no fall).
A shove of 6 N from the side or 10 N from the front does not throw him over.

`sit_down`: he sits back like on the way to lying and stops there, legs stretched out. Sitting he needs both hands on
the floor: of 14 gestures 12 tipped him over backwards. So on his seat he gestures with nothing.

tonyd sees from his joints and his balance sensor how he is (`motion/recovery.py` `posture`): upright on his knees his
soles look backward, sitting they look forward. On his knees he plays a gesture of the arms with the arm joints alone,
and `kneel` there just brings his arms down. For everything else he first gets up, with the get-up that fits (`"after"`
in its file names the way down; it is checked from where that left him in each world).

| Move | Seconds | Worlds |
|---|---|---|
| `kneel` | 4.9 | 59 of 64 |
| `get_up_kneeling` | 6.0 | 59 of 59 |
| `sit_down` | 6.0 | 63 of 64 |
| `get_up_sitting` | 7.2 | 63 of 63 |

In 128 other worlds he knelt in 120 and came up again in 119 of them; he sat in 122 and came up again in 119. How much
floor it takes stands above, under "Lying down".

What it took, all of it from the simulator:

- On the way down he has to tip onto his hands for certain. With the knees bent all the way he sometimes stayed in a
  low squat, and the next step threw him on his back. With the knees at 132 degrees, his bottom a little higher, he
  always tips. Then his ankles have to bend while the hands are still down: without that step he fell forward as soon
  as his weight was 15 mm too far in front. Like this he kneels in all of 16 worlds with his weight where the model has
  it or 8 mm in front of that, in 15 when it is 8 mm behind, in 14 with 16 mm behind and in 10 with 16 in front.
- On the way to his seat he has to stay leaned back on his hands until his knees are open. With the stand that sits
  further back he leaned only 15 degrees there, and with his weight 12 mm in front he tipped forward over his feet. The
  ankles bend 8 degrees less now, and 16 mm in front are fine (15 of 16).
- Straight up from his knees into a squat works in 96 of 100 at best, because with flat feet his arms are too short to
  reach the floor and he has to swing over the last bit. So he goes over his hands: legs back, then feet up to the
  hands with the knees bent backward, as in `get_up_front`.
- From his seat he lets himself down onto his back over both arms, spread wide: 3 g when he arrives, 9 g without.
- He cannot sit up from lying on his back: his arms are too short to push him over (0 of 32 worlds in 21 ways).

## Getting up

`recovery.py` looks at which side is down and picks the move. `get_up_front` is Hiwonder's own, which never failed on
Tony; `get_up_back` is theirs, tuned. In 1280 simulated falls on carpets (64 random worlds with each of 20 seeds) he
came back to his feet 1264 times: 1233 times with the first try or because he had caught himself, 29 with the second, 2
with the third. In the other 16 something is far off: his weight by more than 2 cm, the floor by 4 to 6 degrees, both
ankles by 3 to 6, or the servos have 70 % of their strength.
Falls onto his side need nothing special, either move also turns him over. What had kept him on his back in 1 % of the
falls was the push with both arms (the fifth keyframe): servos at three quarters of their strength need 0.8 s for it,
not 0.5. The first step waits until every joint can be there, so he also gets up when he fell with his arms in the air.
Both moves end in `stand`.

Reaching his feet was not the end of it. On a carpet he leaned back while he straightened up and tipped over again, in
one of ten falls, every try the same way. So a get-up has `"balance": "both"`, and `"balance_from"` names the keyframe
with which his feet begin to carry him: from there on both ankles answer the balance sensor, forward and back, as on one
leg. Before it the keyframes run whole, because in steps of 50 ms his arms push weaker. That was with the stand for the
CAD's weight: the first try worked in 90 of 100 falls without the ankles and in 97 with them, and with ankles that are 3
degrees off in 75 and 96. In the stand he has now they matter less, 95 and 96.5 of 100, because he comes up in the middle
of his soles. More than 40 degrees from where he should lean the ankles do nothing: then he falls, and that is the
business of tonyd's reflex.

The last step goes straight to the stand. Hiwonder's came up with straight knees, bent them again within 0.4 s and then
put the hips right, and his soles rocked for it: by 2.2 degrees from his front and 1.9 from his back, on average over the
random carpets. Teddy found this out by himself on 23 December and also the cure (his branch `live-task/1223-t29-get-up`,
still with the stand from before). Now it is 1.5 and 1.2 degrees, his body sways less, and he gets up as often as before.

A joint that hangs somewhere (the right arm did, in the one get-up that failed on the real Tony) is let go for a moment
and told again (`tonyd/motor.py`).

## Motors off

`stand` with the motors off needs friction in the gears to stay up: with 0.3 N·m he stays standing in all of 32 random
worlds, with 0.25 in 29, with 0.2 in 21, with 0.15 in 15, as he does in Hiwonder's. The low squat of `rest` needs less:
with 0.25 N·m he stays up in all of them, with 0.15 in 25, with 0.1 in 11. The real Tony stood limp for hours in
Hiwonder's stand, in which his hips are 7 mm further in front, and after each of the six moves of the first round. For a
longer pause he should still go to `rest`; `stand` brings him back up from there.

## Looking around

`look_around(BodyClient())` takes a picture ahead, one with his head 16 degrees to the left and one 16 to the right, and
looks ahead again: four of the neck's careful steps to each side, with a rest in between, about 10 seconds. No foot
moves, so it works as he stands, kneels or sits; only when he lies he gets up first. The pictures become one, 122
degrees wide, with a scale in degrees on top ("30 left" is what he faces after two counts of `turn_left`): his lens, his
lean and how his head was turned are taken out, so upright things are upright and the horizon is a line. How far the
head really turned he knows from the pictures themselves.

`look_around(BodyClient(), STOPS)` does it with his whole body, and so does the plain one while his neck may not turn
(the servo is switched off, or the neck has locked it): ready, ahead, 40 degrees to the left, 40 to the right with the
everyday turns, and back, 170 degrees in 33 seconds. He goes by his gyro and corrects until he is within 9 degrees; in
the simulator he then stood within 4 degrees of where he had begun. Everything that watches over a turn does here too.

A stop, a fall or another wish for his head or his body ends either. When his cable does not allow a side, or his neck
cannot be watched (it is dark, somebody carries him), he shows what he saw, looks ahead again and says why it is not
more. `tools/look_around.py` puts the picture to his others; with `--body --watch` it asks the desk camera before every
turn.

## Turning to somebody

`face(BodyClient(), look)` takes a picture and lets `look` say who is on it and where (the companion's eyes,
`companion/sight.py`, 2 to 3 s). He turns to whoever looks at him, or else to the nearest. Nobody ahead: he looks 60
degrees to the left, then to the right, which with what his lens shows covers 200 degrees, and turns back when nobody is
there. Who knows already where in his picture somebody was gives `x` and saves the first look. In the simulator, with a
person drawn into the room and found in his own crooked picture, he ended within 10 degrees of them ten times of ten:
after 3 s when they stood ahead, 12 to 24 s for up to 100 degrees to the left, about 40 s to the right, 48 s for nobody.

`turn_by(BodyClient(), 90)` turns by so many degrees. Both go by the gyro and correct like `look_around`; a stop, a fall
or another request ends them, also one that came while somebody was still looking at the picture. `bearing(x)` says how
far to the left something is in his picture: his lens sees 91 degrees across, 22 to 24 for each quarter of the picture.

## Coming, and going back

`come(BodyClient(), look)` is "come here": he finds somebody like `face` and then looks down at the floor between them
(`motion/way.py`): knees bent, head at -35 degrees. Over that picture he draws the edges of a strip as wide as he is, with
marks beside it every 10 cm, and a model says how far the strip is free, what lies there, and where somebody's feet stand.
He walks up at most five steps at a time, stops 8 cm before whatever is in his way, and looks again after each walk. With
their feet in the picture he knows how far away they are and keeps his head down until he is there; without them he goes
0.8 of the way that he guesses and looks up for them again. He stops 70 cm in front of them. When his cable allows fewer
steps he makes those, and `why` says that it ends there; it also says when he lost them, or "a black cable is right in
front of me".

On a simulated Tony in a drawn room, with a stand-in for the model that reads the marks correctly, he saw somebody 1.6 m
away and a cable at 45 cm: 11 seconds until he knew that, 30 cm in two walks, and he stood with his toes 12 cm before the
cable. How well a real model reads the marks `tools/way_eval.py` says: 24 drawn rooms with cables, boxes, edges and legs.

`go_back(BodyClient())` is "go back to your place": to where his cables were laid out or somebody set him down, looking
the way he did there. He turns first, then walks back or ahead, then sideways. tonyd says where he is (`ahead_cm` and
`left_cm` in `tether`): it counts his steps and turns, and when he stands still he looks at the carpet and puts that right
(docs/CORE.md, "Where he stands"). With drawn carpets in front of the simulated Tony he ended 1 to 4 cm from his place.
Where he recognizes nothing it goes by his steps alone: 1 to 7 cm in three rehearsals, after coming to somebody.

`BodyClient().come()` and the tool `go` (docs/MOTION_LAYER.md) ask the desk camera only where he cannot see the floor
himself, because his neck is locked or his camera is out, say, and before a turn only what it saw a while ago: that he
does not turn into his cables. `go_back` asks `may_go(move)` before every walk, if it is given one.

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

- 90 of the 116 end on his feet in 22 to 24 worlds, on carpets, among them all of the recorded walks and turns. With his
  weight where the CAD has it there were 61. `tools/try_moves.py --original` takes these 90.
- The others are the kicks (`left_shot`, `right_kick` ...), some that pick something up or put it down, everything for
  stairs and hurdles (`climb_stairs`, `down_floor`, `hurdles`), long sequences (`17` to `24`, `creep_forward`,
  `sit_ups`), and `lie_down`, which is supposed to end lying. They have no balance sensor to answer.
- From random falls on a board `stand_up_front` got him up in 64 of 64, `stand_up_back` in 48; on carpets 23 and 12 of
  24. The real Tony got up with the second one 16 times of 17.
- `stand_up_front` bends the knees backwards (-73 degrees). That is right for this robot.
- On a carpet `go_forward` walks about 30 mm/s, the fast one 50, `back` 10. `turn_left` turns 8 degrees per 1.2 s play,
  `turn_right` 9.

## What the real body has shown

**23 December 2026, on his carpet**, watched by the desk camera: `stand`, `wave_right`, `wave_left`, `hands_on_hips`,
`shrug` and `sway`, one after the other. All done, no fall, and he stayed standing with the motors off after each.

| | leaned at most (degrees) | the simulator said, on a board |
|---|---|---|
| `stand` | 7.1 | 2.4 |
| `wave_right`, `wave_left` | 4.2, 4.5 | 3.5, 2.8 |
| `hands_on_hips`, `shrug` | 4.2, 4.5 | 4.1, 4.3 |
| `sway` | 4.9 | 4.3 |

At the end he leaned 3 degrees forward, 1 by his joints. That is where the simulated carpet comes from, and it was the
first sign of the weight in front.

**The same day at noon**, asked by voice, with the stand and the walk that were made for the CAD's weight: five of six
turns ended on his face after one to three steps, and once he toppled forward when he had got up from his seat. Every
time he came back to his feet by himself. The moves have changed since then ("Where his weight is").

**When he falls**, `tools/why_he_fell.py` says why, or at least what would explain it. Every real move and every fall is
kept as he felt it, 100 times a second (`~/.local/share/tonypi/recordings/`, docs/CORE.md). The tool prints the course of
the last fall, or of the last time he did the move you name, and then lets simulated Tonys play exactly what his servos
were told, from the pose and the lean he had, until it knows in which world it ends like that: where his weight is, which
ankle is off, how the floor slopes. Tried on simulated falls whose cause it was not told: his weight 19 mm in front, found
18; 16 behind, found 17. One short fall alone gives a rough answer, several of them a good one.

**How much does his carpet grip?** Only a turn on the spot tells, because there his soles slide: the more it grips, the
more steps he needs for the same angle. Simulated Tonys do `turn_left:2` in 6 s on a floor with friction 1, in 7.6 s at
1.5, in 9 s at 2 and in 10 to 11 s at 2.6. That is the mean of many: a single turn is off by up to 40 % because of all
else that nobody knows about him, so take the mean of five turns, better ten. `tools/why_he_fell.py turn_left` compares
how far he turned as well; what it says is too low by a third (2.6: found 1.9), but it tells the floors apart. Above
about 2 he should turn still more gently (`SPIN.max_turn` 10: 5 falls in 192 turns, but slow).

Everything else on this page still has to be tried on him. **A simulated Tony goes first**: `tools/rehearse.sh
"try_moves.py --careful turn_left:2" measure_body.py` starts the whole body program and the Motion Lab in a folder of
their own, in a world like his (or another one: `WORLD="friction=2"`), and calls each tool as it will be called on him.
On 24 December the list below went through it, also with the stance he was given by hand: no fall in his own moves (all
90 upright ones in a row take 9 minutes), one in Hiwonder's 90 (`put_down_object`). `look_around.py` and `neck_range.py`
need a real camera. Then he himself, in this order, the gentlest first:

1. `tools/find_middle.py`: is his weight now where the model has it? With `--write` when it says that it is not. Then
   `wave_left`, `sway`, `hands_on_hips`, `shrug`, and a pose that balances with both feet on the floor: does the ankle
   answer the right way?
2. With `tools/try_moves.py --watch --careful`, which ends with his first fall and says at once what explains it:
   `step_in_place`, `step_left` and `step_right`, then `turn_left` and `turn_right`, one or two at a time. The desk camera
   says how many cm are free each way, and the tool lets him go only so far. After each it tells where he sees himself on
   the carpet. Does that agree with the desk camera's numbers before and after? It has never been tried on his carpet.
3. `lie_down`, `stand`, `lie_down_front`, `stand`, and a few seconds of rest each time he lies: both get-ups without a
   fall, and his accelerometer measures its zero point. After that `kneel`, `wave`, `stand`, and `sit_down`, `stand`.
4. `tools/measure_body.py`, one minute: does he stay up with the motors off, standing and resting? How stiff do the
   servos hold? (`knee_bends`: joint error against load at three depths.)
5. The other gestures and the poses; `dance_disco` plays its tune aloud, so not at night. Then `turn_left:3 turn_right:3`
   a few times. How far does it carry him off? In the simulator nothing on average, but 5 cm one way or the other in a
   single turn. Then `tools/look_around.py --watch`, `tools/neck_range.py` and walking. The kicks, the crane,
   `one_leg_left` and `one_leg_right` last.
6. The original moves that end on his feet in simulation.

All three tools keep the whole course of every move (`tools/tape.py`: joints told and measured, balance, what the
simulator beside him expected) in `~/.local/share/tonypi/trials/<time>/`, so the simulator can be compared with him
afterwards. In its `moves.jsonl`, steps and turns also have how far they took him: as his legs tell
(`went_cm`), as he sees it on the carpet (`placed`), and as the desk camera sees it (`before`, `after`).
