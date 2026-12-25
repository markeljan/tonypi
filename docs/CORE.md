# The core: senses, body and imagination with as little as possible in between

Few processes, no broker. Reading never asks anybody: the newest sample is in shared memory. Acting is one message to
one process.

```
            /dev/ttyAMA0, camera                       /run/tonypi (RAM)
 servos ──┐                                 ┌─ body.feed  ring of 100 Hz body samples  ─> BodyFeed
 IMU ─────┼─> tonyd ────────────────────────┼─ eyes/head  the last camera frames        ─> Eye("head")
 camera ──┘   reflexes, moves, jobs         └─ bus/       moved, fell, felt.lifted ...  ─> bus.subscribe
               ^ tonyd.sock
               ├── voice, mind, MCP, companion, phone        (core.client.BodyClient)
               └── the lab: one simulator for everybody      (lab.sock, LabClient, dashboard :8770)
                     ├─ gate      every self-made move is simulated from where he is now before it may run
                     ├─ twin      runs ahead of every real move in 32 likely worlds, warns, and learns from the result
                     └─ dreamer   a process of its own on idle time: tries out moves and keeps what works
```

`src/tonypi/core/` is what every part plugs into:

| Module | What it gives you | Cost |
|---|---|---|
| `core.feed` `BodyFeed` | Every 100 Hz body sample (tilt, gyro, heading, his place on the floor, all joints, temperatures, battery, what he is doing) | ~5 us per read |
| `core.feed` `Eye("head")`, `Eye("desk")` | The newest camera frame of any eye, with its capture time | ~0.1 ms per 640x480 frame |
| `core.bus` | Events between processes: `publish(topic, data)`, `subscribe(prefix)`, `recent(topic)` | ~50 us per event |
| `core.client` `BodyClient` | Act, stop, look, one sentence about the body for a model, and ready function definitions for a live voice model | ~3 ms to the first servo |
| `core.client` `LabClient` | Try a move in the simulator, save it, run it, ask him to dream about something | ~0.25 s per try |

```python
from tonypi.core import bus
from tonypi.core.client import BodyClient
from tonypi.core.feed import BodyFeed, Eye

s = BodyFeed().latest()                       # s.tilt, s.joints, s.busy, s.held, s.mode, s.idle_s ...
frame = Eye("head").latest()                  # frame.bgr, frame.t, frame.meta, frame.jpeg()
for ev in bus.subscribe("felt", "moved"):     # ev.topic, ev.data, ev.t, ev.src
    ...
tony = BodyClient()
tony.act("wave")                              # also moves he made up; those are simulated first
tony.tool_schemas("openai")                   # act, stop, look, see, feel, daydream, practise; or "gemini", "anthropic"
tony.call_tool("act", {"move": "bow"})        # {"ok": true, "takes_about_s": 3.4, ...} or {"ok": false, "why": "..."}
tony.moves()                                  # each with "ok" or "why" not, and how it goes: {"went": {"done": 9, "fell": 1}}
tony.aside("talk_open_left")                  # a gesture by the way, while he talks; BodyError = not now
tony.look_around()                            # his head turns left, right and back (10 s): the room as one wide picture
tony.turn(-45); tony.face()                   # to the right by his gyro; to whoever looks at him ("look at me")
tony.come(); tony.go_back()                   # "come here" and "go back to your place"; "why" says what kept him from it
tony.keep_stance(); tony.forget_stance()      # "stand like this", with him as somebody has put him; and back again
```

A gesture by the way is one that was made for it (tag `talk`; `asides()` lists them) or an everyday one of the arms
alone (tag `arms` without `legs`). It is played only when his body has nothing else to do and he stands or kneels free:
not told to stop, not held, not sitting or lying, no warm servo, nobody holding the robot lock, no other gesture
running. It is no job: no events, not `busy`, and whatever he is asked for takes over from it at once. `aside("stand")`
ends one early. `voice/hands.py` uses them.

`went` counts what his body has done with a move and how often it has thrown him over (`tonyd/record.py`), from the first
time on that he has this very version of it. So a move that was made anew begins at nothing, and one without `went` he has
never tried. What was stopped halfway is not counted. The simulator says what ought to hold up; this says what does.

How he is right now: `state()["posture"]` is standing, kneeling, sitting, lying, leaning or, half way between two of
them, nothing. The feed carries `kneeling` and `sitting` as flags, and `context()` says it in words. On his knees
(`act("kneel")`) his legs are off and his arms do every gesture; whatever needs his feet gets him up first.

**How he stands around** (`tonyd/stance.py`). Every checked move begins and ends with bent knees, because from there he can
walk, squat and catch himself: that pose is called `ready`. Who puts him on his feet as they like it and says "stand like
this" (`keep_stance()`) gives him a *stance*: the 16 servo counts he stands there with, limp, in `stance.json`. From then
on `stand` means the stance. He goes into it by the way (no job, no event) when he is done and before his motors let go;
gestures of the arms leave his legs in it, and whatever needs his feet gets him `ready` first. A program that needs bent
knees asks for `act("ready")`, with `hold_s` to keep them bent until its next move; `state()["in_stance"]` says where he is.
Who first works out what he does next, as the lab does with every self-made move, asks tonyd to `stay {seconds}`: he gets
ready if he is not, and waits like that. Otherwise his motors let go after 1.5 s and he goes back into his stance, while on
his own computer one try in the simulator takes longer.

- Nothing moves when he is told, so it also works after a stop. "Like this" means the pose before his own gestures of the
  last minute, unless hands have moved him since: on 2026-12-23 he talked with his hands while he said yes, and his legs
  went back to the old stand.
- He does not go into it after a stop, in somebody's hands, or while somebody holds the robot lock.
- When he falls out of it twice in ten minutes, as soon as he has taken it, it is put aside and he says so (`warn`, kind
  `stance`). Not when somebody pushes him over: whoever falls by himself begins slowly (`Senses.pushed`).
  The file lists every stance he was ever shown, and one that is not wanted any more says why in `off`.

## How long things take

`tools/latency.py` measures this on the simulated board (`hal/emulator.py`: the real protocol and the real timing of the
servo bus). The same numbers come out while the dreamer uses all four cores. **On the robot they still have to be
measured:** `tools/latency.py --him -n 10` lets the Tony that runs there shrug ten times, stops every second shrug halfway
and reads the times from his own joints. It takes a minute, and both his feet stay on the floor.

| | before 2026-12-22 | now |
|---|---|---|
| Everyday move: command to first servo | 236 ms | 3 ms |
| `stop` to all servos still | 563 ms | 10 ms |
| Raw frames: command to first servo | 41 ms | 3 ms |
| Reading all joints | 39 ms | 0.2 ms |
| Falling (0.6 s to the floor): start to servos letting go | 842 ms | 390 ms |
| One move through the simulator | 351 to 567 ms | 31 to 61 ms |
| A voice asks for a move after a full day: until his body hears of it | 141 ms (until 2026-12-24) | under 1 ms |

## Events

A topic is dot-separated words; subscribing to `felt` also gets `felt.lifted`. Data is a small JSON object.
`bus.recent("moved", n=5)` returns events from before you subscribed, some days of them (not `dream.scene`).

| Topic | From | Data |
|---|---|---|
| `felt.lifted`, `felt.tilted`, `felt.turned`, `felt.limb_moved`, `felt.set_down` | tonyd | `text` (a sentence), `deg`, `parts` |
| `felt.slid` | tonyd | Somebody has pushed him over the carpet, 5 cm or more: `text` ("Someone moved me 12 cm back."), `cm` |
| `moving` | tonyd | A part of a move begins: `job`, `move`, its `frames` ([ms, servo positions]), with `balance` if the ankles of that leg (or both) balance on top of them, or `gait` and `count`; `to_floor` (it takes him down to the floor or up from it, so leaning far is no fall) |
| `moved` | tonyd | A job is over: `move`, `job`, `result` (done, failed, cancelled), `error` (why, whenever it failed), `t_start`, `t_end`, `max_tilt_deg`, `turn_deg` (+ = left), `went_cm` ([ahead, to his left] of where it began, as his legs say; none for a brain's own frames), `lying`, `recoveries` (falls on the way that he got up from), `got_up_first` (he was lying when it began; lean and turn count from his feet on), `guard` (what broke it off: tilt, hot, low_battery, no_imu or cables), `label` |
| `placed` | tonyd | After steps, a turn or a fall he has recognized the carpet: where he stands (`ahead_cm`, `left_cm`, `turned_deg` from where his cables were laid out), `off_cm` (so far off was what he had reckoned), `points` (places on the carpet that say so), `job` (the last one) |
| `falling` | tonyd | He gave a move up because he falls: `tilt`, `ahead` (where the tilt is heading), `move` |
| `fell`, `recovered` | tonyd | He lies there and did not lie down himself, told once: `text` (which way and during which move, or that somebody pushed him over), `tilt`, `up`; he stands again: `tries`, `moves` |
| `caught` | tonyd | A joint hung on something and was let go for a moment: `servo`, `joint`, `at`, `goal`, `times` (in this job) |
| `stopped` | tonyd | `latched` |
| `looked` | tonyd | A look has arrived: `ok`, `pan`, `tilt`, `seen` (the camera agrees), `why`, `turn_body_deg`. After a test of how far his head goes (`BodyClient.explore_neck`) also `explored` (left or right), `range_deg` and the `steps`; after his human has freed his neck (`free_neck`) also `freed` (the axes that move again) |
| `mode` | tonyd | `mode` (active, awake, resting), `idle_s` |
| `warn` | tonyd, shell | `text` (a sentence he can say: battery, charger, heat, camera, neck, falls, his computer went off, his network was stuck, how his update went), sometimes `kind` and `why`. From a shell script: `python -m tonypi.core.bus warn "a sentence" kind` |
| `foreseen` | the twin | He will probably fall in a moment: `job`, `move`, `p_fall`, `in_s`, `turn_deg`, `tilt_deg` |
| `compared` | the twin | A second after a job, or when the next one begins: `job`, `move`, `expected` and `real` (`turn_deg`, `tilt_deg`, fall), `surprise` (above 3: none of his worlds explains it), `late_ms` |
| `learned` | the twin | His moves showed that he, or his floor, is not as he thought: `what` (`ahead`, `stiffness`, `friction`, `soft`, `lean`), `text` (a sentence), `believes`, `give_or_take`, `before`, `unit` |
| `dreaming` | the dreamer | `state` (thinking, or why not), `about`, `tried`, `knows`. When he is through with what somebody asked him to think about, `state` is over and `found` has the names of what came of it, new or better, maybe none |
| `dreamed`, `skill_saved` | the dreamer, the lab (`skill_saved`) | A new move: `name`, `says`, `effect`, `value`, `unit`, `holds_up`; `name`, `description`, `source` |
| `dream.ask`, `dream.scene` | lab, dreamer | A wish for the dreamer; something of a dream to look at |
| `dream.control` | tony autonomy | Wake the dreamer to reread the saved schedule |
| `practising` | the lab | His body practises what he dreamed: `state` begins (`moves`: how many), rests (`why`) or over (`worked`, `tried`, `why`). When he keeps on until somebody stops him, a round ends with waits (the same three, of that round) |
| `practised` | the lab | One of them is through: `name`, `says`, `worked`, `why` not, `gone` (he gives it up), `n`, `of` |
| `heard`, `said`, `seen` | voice, mind | What he heard, said and saw |
| `home.*`, `seen.*`, `eval.desk` | home | Devices, the desk camera, and its score of a finished job (by `job` id) |

## Where he stands (tonyd)

His cables let him go half a metre, so tonyd has to know where he is (`tether` in the state: `ahead_cm`, `left_cm`,
`turned_deg`, `tonyd/leash.py`). Turns count as the gyro has them. How far his steps take him his legs tell
(`tonyd/legs.py`): the foot that carries him stays where it is, so his joints and his balance say how the rest of him moves
over it. When a servo was silent for half a second meanwhile, his usual step counts, as it was measured in the simulator.
In 24 simulated worlds with a carpet that swings like his, and with his joints and his balance 2 degrees off, that was off by

| | his usual step | his legs |
|---|---|---|
| five steps forward | 3.2 cm, at worst 8 | 2.2 cm, at worst 8 |
| five steps backward | 2.7 | 1.9 |
| five steps to a side | 2.8 | 2.0 |
| four turns | 3.6 | 3.0 |

A foot that slides they do not notice, and so it goes wrong in the end: on one and the same carpet a turn of 40 degrees
carries him 3 cm further or less far each time.

His cables end in the middle of a move, too. A turn of 60 degrees on the spot takes him off by 5 cm in most of 64 simulated
worlds, by 10 to 13 in one of ten, and by 36 in the worst, a slippery floor that slopes by 4 degrees, where he hardly gets
round at all. So while he walks and turns his place counts on, and where it is further out than his cables are good for he
puts his feet together and stops: "My cables don't reach any further, so I stopped" (the job has failed, `params.guard` is
`cables`). Near their end he has 10 cm more, or he could not turn round there to go home. Of the way his feet slide his legs
tell about 60 %. Whoever turns him by his gyro (`motion/around.py`) gives up after a turn the wrong way or three that got him
nowhere.

So he looks. Once he stands still for 0.3 s after steps, a turn or a fall, he takes the floor out of the picture of his own
camera, as if seen from straight above, and compares it with how it looked from places he knows (`tonyd/place.py`). The
first of them is where his cables were laid out. That takes 20 to 60 ms on a PC, and `tether.looking` is true until it is done.
Where his lens is, he reckons from his legs: with straight knees it is a centimetre higher and 2.5 further back.
On the simulated Tony, with a drawn room in front of his eyes (three kinds of carpet, the whole daemon each time):

| | reckoned only | with a look |
|---|---|---|
| After three looks around, or four turns: what he thinks is off by | up to 16 cm | 1 cm |
| The same after a fall that he got up from | 10 cm | 1 cm |
| "Go back to your place" ends so far from it | up to 13 cm | 1 to 4 cm |

On a carpet without any pattern he recognizes two of three places and is 2 cm off on average, 10 at worst. In the dark one
picture is mostly noise: there he lays up to twelve on top of each other, for two seconds. When it is quite dark, or with
somebody's feet in front of him, he recognizes nothing and the reckoning goes on alone. On the real carpet he
recognized it after both turns that he looked at (2026-12-23), 1.7 and 1.9 cm from where he had reckoned; the event
`placed` tells how it goes on.

Hands that push him over the carpet are too soft for his sense of touch, and his cables would lie differently from what he
thinks. So he looks again when something has shaken him and he has been still for 2 s since. When he has done nothing
himself since the last look, the carpet decides however far away it says he is, as long as at least 80 places on it agree.
Then his reckoning is right again and the event `felt.slid` says where to he was moved.

## Reflexes (tonyd)

No brain is needed for these and none can switch them off:

- **stop** freezes the servos where they are, at once; its latch refuses every move until the owner asks for one.
- **Falling**: a move is given up when the tilt is heading past its guard (`senses.ahead`), and the servos let go before
  he hits the floor. In the simulator as corrected on 24 December 2026 it caught all 59 falls of his everyday moves, 0.2 s
  before he lay. In 1,981 other runs it let go twice, when he leaned by more than 40° and would just have stayed up. With
  the gentler moves of 25 December it had nothing to do in 2,816 runs (88 moves in 32 worlds each), and did nothing.
- **Getting up**: from the floor with the get-up that fits how he lies (`motion/recovery.py`), up to four tries, then the
  interrupted part of the move once more. As soon as his feet carry him both ankles balance (docs/MOVES.md). A newer
  request ends any other move at once, but a get-up is finished first: half way up nothing else can begin.
- **Getting up by himself**, after a fall while he had nothing to do: five times in ten minutes at most, and only after a real
  fall (fast, with a hit, then still within 3 s), also when he leans on something and is not flat on the floor. Not when he slowly sagged down, not in somebody's hands, and not after
  any `stop`, latched or not, or after joints were switched off by hand, until somebody asks him for a move. If he cannot,
  he says why (`warn`). `TONYPI_SELF_RIGHT=0` turns it off.
- **A joint that is caught**: more than 15° from where it should have arrived a while ago (three readings in a row), it goes
  limp for 0.2 s and is told again, at most twice in a job. Arms at any time, legs only while he lies. The job's record
  counts it (`params.caught`).
- **Limits**: hot servos, an empty battery, a silent IMU, changed servo settings, the charger's cable. A refusal is the
  reason in his own words, for a voice to pass on: "my battery is down to 10.80 V, and below 10.9 V I don't move". One that
  began with "tethered:" had him tell people that his cable had stopped him, whatever came after it.
- **Pulse** (`tonyd/pulse.py`): one row a minute in `~/.local/share/tonypi/pulse.csv` (battery and how fast it changes at
  rest, hottest servo, the computer's heat, load and free memory, which networks are up and whether one is stuck), written
  through to the card: when he falls silent, the last rows say what came before. If he is plugged in and the battery goes
  down all the same, he says so (`warn`, kind `charger`), at the earliest after 25 minutes. When nobody answers him over the
  network, `cut_off()` tells whether it is his own cable: out, or stuck (see Network port).
- **Switched off at any moment**: nobody has to shut him down first. A file he keeps is written beside the old one and then
  takes its place, a new one is on the card before it gets its name (`keep` in `core/files.py`; use it for whatever has to
  last). One that is damaged all the same counts as missing (`kept`): he starts without it, and the log and
  `tools/health.py` name it. `tools/update.sh` ends when everything is on the card.
- **"Update yourself"** (MCP `update_myself`, `core/version.py`): he says what is new, `tools/update.sh` begins 8 s later in
  a unit of its own, and when it is over he says how it went (`warn`, kind `update`). It needs no key to him, and works while
  ChatGPT refuses his sign-in, because the Claude that stands in has the tool too. Only when somebody asks for it.
- **His own changes to his code** (skill `self-upgrade`) are commits on the `main` of his checkout. `tools/update.sh` puts
  them on top of the new version. What does not fit waits on a branch `own/<commit>`, and work that is not committed yet
  stops the update. To give them to everybody: `git format-patch origin/main` on the robot, then `git am` here.
- **Network port**: a Raspberry Pi 5's can stop sending from one moment to the next, with the link up and nothing in the
  log, and it stays like that ([7339](https://github.com/raspberrypi/linux/issues/7339),
  [7661](https://github.com/raspberrypi/linux/issues/7661)). `tonypi-net.service` (`provision/files/tonypi-net-check`,
  root) sees that nothing leaves, switches the port off and on, starts its driver anew if that does not help, and tells
  him (`warn`, kind `network`). `tools/update.sh` keeps it up to date but never turns it on: that is up to the owner.
- **Torque off** 1.5 s after the last job. Every move of the library begins and ends with bent knees (`ready`), which stays
  up limp; if he has a stance, he goes into it first. Out of any other pose, the low squat of `rest` too, he gets ready
  before a move (`movebook._from_here`).
  Also when the daemon is told to end (`systemctl stop`): a move in progress is cancelled and he goes limp, because from
  then on nobody watches his servos.

## Imagination (the lab)

- **Physics** (`lab/physics.py`): MuJoCo rollouts on all cores, many worlds at once. A core of a PC is 140 times faster than
  real time while he stands and 55 times while he walks, on his soft carpet (2026-12-25).
- **Worlds** (`lab/worlds.py`): nobody knows Tony's exact weight, his servos' stiffness or how soft and slippery his carpet
  is, so a move has to hold up in many likely worlds. `Belief` weighs 64 of them by how well they predicted his real moves.
  `ahead` is how many millimetres all of his weight sits further in front than the model has it.
- **A move he made up** (`Lab.run_move`) is tried from where he is before his body gets it: in the likeliest world and in a
  dozen others, a second for 14 seconds of dancing. In his stance he has to bend his knees first, and it is tried from the
  stand meanwhile, so he begins 1.3 to 1.8 s after he was asked (simulated Tony, 2026-12-24).
- **Feeler** (`lab/feel.py`): tonyd's own senses, fed with what his balance sensor would say in such a world: in coarse
  steps, a little off and a little late. Whatever steers by it is tried with that.
- **Twin** (`lab/twin.py`): at every `moving` it plays the same frames ahead of him in the 32 likeliest worlds. It knows
  0.25 to 0.5 s after a move starts how it will probably end. It only tells (`foreseen`, `compared`); it stops nothing.
  Afterwards it compares every joint and his balance with each of those worlds, moment by moment, at the delay that
  suits each world best: a command and a reading take their time on the servo bus, and a late joint looks like a soft
  one. A walk has a rhythm of its own in every world, so there it compares the turn, how he leaned and how far each
  joint gave way under him on average. When he falls, what counts is what he felt until his servos let go. The second
  after a move counts too: with weak servos or on a deep carpet he tips over slowly, when the last pose is long reached.
  Not when something else began in it, or somebody took him. That is how he learns his own body. In three hidden worlds
  of the simulator of 25 December 2026 he knew after 24 gestures how stiffly his servos hold to within 9 %, how strong
  they are to within 3 %, and where his weight sits (`ahead`) to within a millimetre. How deep he sinks in he knew to within
  0.05 mm on two carpets; a board he took for a firm carpet. How heavy he is and how slippery the floor is hardly show in
  such moves: there the guess stays a guess, as wide as before. A few steps show his weight too, to 3 to 5 mm, and without
  a scale. `worlds.json` keeps where the model had its weight then (`centre`), so this stays true when somebody corrects
  that. It also keeps the first guess (`FIELDS`): when somebody has corrected the simulator and fitted that anew to his
  recordings, he begins to learn from there again. `compared` also says how late his servos were (`late_ms`).
- **Recorder** (`lab/recorder.py`): the body feed of every move, from half a second before it until he has stood still for
  eight seconds, with the frames he was given: `~/.local/share/tonypi/recordings/<time>-<move>.npz`, and `-fell` when he
  fell. The last 60 stay and 400 falls, about 100 KB each. `rows, about = recorder.read(path)`: which way he tipped first,
  and which joint gave way. "Watch again" on Tony live shows one of them (`lab/again.py`), without any camera: the real
  one as his joints, the way up and his heading say, and beside him, in step, the simulated one with the same frames in
  the world he takes for his own. How far he went nobody measures: his lower foot stays where it is. On the simulated
  board that found his way again to within 1 cm in ten of thirteen moves and 2 cm in the others.
- **Dreamer** (`lab/dream.py`, `tonypi-dream.service`): varies the moves he knows, keeps the best one for every step of
  32 effects (crouch 1 cm, 2 cm ..., reach, balance on one leg, kick, bob up and down 2 times, 3 times ...), and builds
  the next ones on those. From all of them together he makes up dances (`lab/dance.py`). Where a foot leaves the floor he
  also tries out which ankle should keep his balance meanwhile (`motion/balance.py`). What passes the gate in 90 % of 64
  likely worlds becomes a move of the library (`crouch_5cm`, `lean_forward_30deg`). It waits while he moves, below 11.1 V,
  while his charger does not charge him, and above 75 C, rests more and more from 58 C on, and thinks less and less when
  nothing new turns up. With `tony autonomy dream` it
  skips that last delay and thinks about one effect after the other, except the six that take him somewhere: those only
  on request, because after 680 rounds they got him 2 cm and 20 degrees far, and his steered walks do it better. All
  battery and thermal checks still apply. It only saves simulated moves. On a separate request for physical practice,
  check the body pause, lock, stop latch, battery and servo heat before starting the lab's guarded practice. It
  excludes travel moves and simulates each move again from the measured pose. The library records hardware results
  separately.
- **Practice** (`lab/practice.py`, `LabClient().practise()`): when somebody asks for it, his body does what he has only
  dreamed, one move after the other, and with `keep_on` also what he dreams meanwhile, until somebody stops him
  (docs/MOTION_LAB.md, "Learning").
- **Check** (`tonypi-lab check FILE`): the same worlds for the moves in `data/moves`; tonyd plays only what has passed.
  `tonypi-lab check --his` tries all of them in the worlds that he takes for his own by now, and names those that he should
  be careful with: after somebody has given him something to carry, or when a move goes wrong again and again.

## A simulated Tony

```sh
TONYPI_RUN_DIR=/tmp/tonypi-sim uv run python -m tonypi.tonyd.server --sim     # --start on_back | face_down | on_side
TONYPI_RUN_DIR=/tmp/tonypi-sim uv run tonypi-lab serve                        # http://127.0.0.1:8770
TONYPI_RUN_DIR=/tmp/tonypi-sim uv run tonypi-lab dream
```

This is the real daemon on a simulated board with a body in MuJoCo: he sways, falls, gets up, gets warm. With `--world
friction=0.6 strength=0.8 lean=2` his floor and his servos are not what he expects (the names are in `lab/worlds.py`),
and nobody tells him: a test of whether he finds out and stays on his feet meanwhile. `--puppet` leaves out the physics.
Everything of his lives in `TONYPI_RUN_DIR`, also what the real one keeps in `~/.local/share/tonypi` (`user/`: job log,
self-made moves, what he learned about his body), so the two never meet. To give him the real one's moves and
calibration, copy them there, or point `TONYPI_USER_DIR` at a copy.

`uv run python tools/endurance.py --minutes 4 --seed 1` lets such a Tony live through rough minutes by himself: moves cut
short, storms of requests, stops, shoves, being laid down, his own moves, practice, a killed tonyd or lab. It ends with
what was wrong, for example a joint that moved after a stop, or a program that needs more and more memory. Run it after a
change in `core/`, `tonyd/` or `lab/`, best with three seeds side by side. Its first runs (2026-12-24) found what no test
had asked for: every client left its connection to tonyd open, the lab grew to twice its size, and a move began with
"too fast for the servo" when his arms were up.
