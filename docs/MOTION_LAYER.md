# Motion library and MCP profiles

Everyday requests select named library actions; the model does not generate joint angles. tonyd alone owns
servos/camera and reflexes. The HTTP MCP service defaults to the everyday profile:

| Tool | Arguments / purpose |
|---|---|
| `move` | `direction`: forward, backward, turn_left, turn_right, side_left, side_right; `steps=1`, `wait=true` |
| `turn` | `to`: left, right, somebody; `degrees=90` (10..360), counted by his gyro and right to about 9; somebody: he looks ahead, left and right for people and turns to who looks at him (up to 40 s) |
| `go` | `to`: somebody ("come here": he walks up to 70 cm, looking again after each short walk) or my_place (where his cables were laid out). On his cables only as far as they reach, and to somebody only as far as the floor in front of him is free: he looks down and sees for himself (docs/MOVES.md). Up to two minutes |
| `posture` | `name`: stand (as somebody has shown him, or else with bent knees: docs/CORE.md, "How he stands around"), squat, rest (a low squat that stays up with the motors off), kneel (both hands free, legs off), sit_down (needs his hands), lie_down; `wait=true` |
| `get_up` | `wait=true`; tonyd chooses the get-up from how he lies |
| `gesture` | a `name` from `status`, `wait=true` |
| `look` | `pan_deg=0` (-20..20, the rest is for the body), `tilt_deg=0` (-40..25); goes in small checked steps, returns at once |
| `look_around` | `keep=false`; his head turns left, right and back (about 10 s; all of him while his neck may not turn, 33 s), and the room comes as one wide picture with a scale in degrees (docs/MOVES.md). `keep=true` puts it among his pictures |
| `perceive` | `mode`: snapshot (default) or context |
| `say` | `text` |
| `stop` | stop and latch without motion; never clears the latch |
| `status` | body/job state and every move `run_skill` can do, with the reason when one is not available |
| `run_skill` | `skill`, `count=1`, `wait=true` |
| `lab_moves`, `lab_try`, `lab_save`, `lab_run`, `lab_dream`, `lab_practise` | his own moves: list, design and simulate, save, run by name, dream up, do on the body what he dreamed (docs/MOTION_LAB.md). They ask the running lab; the MCP server has no simulator of its own |
| `update_myself` | "update yourself": the newest version of him, only when somebody asks (docs/CORE.md) |
| `see_myself`, `home_*` | the desk camera and the home's devices (docs/HOME.md) |

Without MCP, any brain has the same through `core.client.BodyClient` (docs/CORE.md).

`turn` and `go` answer when it is over, with `why` when something kept him from it: a stop, another request, a fall, his
cables, nobody there.

Unknown names and invalid counts/arguments fail. A requested distance needs measured calibration; step count is not
distance. A turn by degrees goes by the gyro. If no available action fits, Tony says so and waits for an owner request to learn,
practice or calibrate. He does not route around missing tools with shell/socket calls or an alternate hardware API.
A body task or autonomy goal by itself does not enable fine control.

## Explicit learning profile

After the owner asks to learn/practice/calibrate, use a separate stdio MCP process:

```sh
cd /home/pi/tonypi
TONYPI_MCP_PROFILE=learning uv run tonypi-mcp --transport stdio
```

For a client that needs HTTP (RoboHarness): `sudo systemctl start tonypi-mcp-learning`, then `http://127.0.0.1:8768/mcp`
on the robot itself or through an SSH tunnel.

Do not add either to the everyday Codex configuration. End the learning session by closing its client/process (or
`sudo systemctl stop tonypi-mcp-learning`); the everyday HTTP service (:8765) remains separate.
`run_skill` is the same in both profiles: checked moves only. Learning adds `practice_skill` for the sequences of
recordings that `save_skill` keeps, with a tilt guard of your choice, and `simulate_motion`, which plays any keyframes in
servo counts, or a recording by name, in the lab's simulator without judging them. It also has joint/frame/torque
authoring, calibration, trials, comparison, body sweeps and detailed inspection. It does not bypass tonyd or clear a stop
latch. EEPROM calibration and safety-code changes still require their specific owner authorization.

## How a move becomes an everyday one

There is one library. tonyd plays a move file (Motion Lab format, docs/MOTION_LAB.md) from `~/.local/share/tonypi/moves/`,
or else from `data/moves/`. It has to carry `verified` for exactly its content, and nothing else is played in its place. The
simulator alone gives that proof:

```sh
uv run tonypi-lab convert my_step --travels                                # a recording in servo counts, as such a file
uv run tonypi-lab check --write ~/.local/share/tonypi/moves/my_step.json   # 64 worlds, written when 90 % of them hold
```

What he makes up himself is kept by the lab (`lab_save` after a passed gate, a dream after 90 % of 64 likely worlds) and is
simulated again from his measured pose before every run. Recordings in servo counts, Hiwonder's and those of
`save_motion`, are material to learn from: `simulate_motion`, `trial`, `compare` and `practice_skill` use them, everyday
tools never do. `convert` writes the same keyframes in degrees, from the stand and back into it (`--travels` for a walk or a
turn); most recordings then need slower steps before they hold up on his carpet. A sequence that `save_skill` keeps under
the name of a library move does not change that move.

Keep a move's provenance (source revision, license, original name) with it. Report evidence for what it is: held up in
simulation, completed on the body, or measured success. A stable simulated run does not prove a wave, a kick, a distance,
an obstacle crossing or reliability on the real robot. An improved move also has to win the repeated comparison in
`BODY_LEARNING.md`. Never delete the owner's own motions as cleanup, and never overwrite one silently.

Fall detection → get-up → resume is a tonyd responsibility (docs/CORE.md, "Reflexes"). It must preserve stop/cancel,
battery, thermal, preconditions and job bounds. If recovery cannot run, report failure and remain stopped; an LLM must
not improvise joint-level recovery.

## Supervised real-robot acceptance

Run only what `status` calls available; watching him does not replace the simulator's check. Every move has model evidence
only until it was measured on the robot; walking distance, turning angle and reliability still require measurement. What
the real body has shown so far, and the order for the rest: the last section of docs/MOVES.md.

1. Read `status`: idle, no active job, battery at least 10.9 V, hottest servo below 70 C.
   Check tool discovery: the everyday tools of the table above; the separate learning client exposes fine tools.
2. Call `stop`, then `status`; confirm latch and no motion. Invalid names and counts must fail
   without starting a body job. The owner explicitly requests movement before continuing past a latch.
3. Run available stand, wave and bow individually from their documented starting posture; record jobs, peak/end tilt and video.
4. Run available one-step forward/backward, turn and side-step actions separately. Measure gyro yaw and phone displacement;
   do not derive distance from step count or screenshots. Check stable finish and stop response between jobs.
5. Run squat and rest, then the get-ups from `lie_down` and `lie_down_front`. Confirm orientation choice and stable finish. Test recovery/resume only with a short job and confirm stop cancels pending recovery.
6. Only after applicable prior checks pass, test the kicks and the poses on one leg, one by one. Record failures and
   withhold affected moves; repeat reliability trials before claiming them proven.
