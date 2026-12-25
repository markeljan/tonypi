# tonyd: the body daemon (safety code)

tonyd is the only process on `/dev/ttyAMA0` (servo board, IMU, battery) and the camera. Reading him needs no request:
body samples, camera frames and events are in shared memory (docs/CORE.md). Acting goes through its socket
`/run/tonypi/tonyd.sock` (JSON lines; `client.TonydClient`, or `core.client.BodyClient` for a brain).

## Rules for changing this directory
- This is safety code. Changing or restarting it needs the owner's yes first. Then run
  `uv run pytest -q tests/test_tonyd.py tests/test_motion_runtime.py tests/test_emulator.py` (a simulated board, no robot)
  and `uv run python tools/endurance.py` (a simulated Tony lives through four rough minutes, which finds what no test asks
  for), and restart only when both are fine and Tony is idle in a stable pose (sitting or lying):
  `sudo systemctl restart tonypi-tonyd`. Never mid-motion.
- Keep the reflexes no brain can bypass: `stop` freezes the servos at once, and its latch refuses every move until the
  owner speaks again; the temperature guard (skip a motion at >= 81 C, stop and unload at 83 C); torque off 1.5 s after
  the last job; the 20 s idle watchdog; how far his cables let him go (`leash.py`), before a move and in
  the middle of it; a silent IMU ends a guarded move.
- Falling: when the tilt is heading past the guard the move is given up and the servos let go. One recovery per
  everyday job (up to four tries of the get-up that fits how he lies), then the interrupted part once more. Never after a
  cancellation, a latch, heat, an empty battery or while somebody moves him. Still and leaning 20 to 60 degrees counts as
  lying, unless his own pose bends him that far on a flat foot (a bow) or somebody holds him. Raw learning jobs have the
  opt-in `guard_tilt_deg` and no recovery.
- Kneeling and sitting are told from the joints as they are, never from the last move (`motion/recovery.py` `posture`,
  `Body.posture`). On his knees a gesture of the arms moves the arm servos alone and the legs stay off; everything else
  first gets him up. Half way down (a stop, a push) he is simply somewhere on the floor, and the usual get-ups fit.
- The newest request takes over at once, only from a get-up it does not: half way up nothing else can begin (`Body.recover`).
- After a fall outside a job he gets up by himself, five times in ten minutes at most (`TONYPI_SELF_RIGHT=0` turns this
  off): only after a fast fall with a hit that ends within 3 s, never in somebody's hands, and never after any `stop` or
  `torque` request until somebody asks for a move (`stay_down`). When he can't, `warn` says why.
- A failed job always carries its reason in `error`.
- Everyday moves come from `data/moves` and the owner's library, only with a `verified` digest of exactly this content
  (`movebook.py`), and begin in the stand with bent knees, `ready`. What he made up himself comes through the Motion Lab as
  a `play` job.
- `stance.py` how he stands around: `stand` is the pose somebody gave him with their hands and told him to keep.
- The head: the pan servo is off unless `TONYPI_PAN=1` (it broke). Every look goes in small steps that the camera checks
  (`motion/neck.py`); a neck that does not follow is locked until his human says that it is free. A stop or a newer look
  overrules at once.
- Nothing slow in the control loop: log files, events and replies are written by the postman thread.
- Never open the board or camera from another process. `tools/bench.py` needs `sudo systemctl stop tonypi-tonyd` first.

## Files
- `server.py` socket, jobs, latch, self-righting, job log. `body.py` guards around every move, recovery.
- `motor.py` keyframes and gaits to servo packets, on time. `movebook.py` which moves he may do and how they compile.
- `senses.py` balance (tilt, heading, where a lean is heading), joints, temperatures, read in the background.
- `touch.py` being lifted, tilted, turned, a limb moved. `head.py` looks and head gestures. `look.py` snapshot, scan, burst.
- `camera.py` frames into shared memory. `studio.py` user motions, skills, calibration (`~/.local/share/tonypi/`).
- `leash.py` how far his cables let him go. `legs.py` how far his legs have carried him. `place.py` where he stands, seen on the carpet in front of him (it only puts the
  leash's reckoning right and never moves him), also when somebody has pushed him. `client.py` the socket client.
- `pulse.py` one row a minute about battery, heat and the computer in `~/.local/share/tonypi/pulse.csv` (what came before
  he fell silent?), and the word that his charger does not charge.

## Ops
`act {move, count 1-5, wait}, moves, stop {latch}, unlatch, state, job {id}, head {pan_deg, tilt_deg}, snapshot, scan, burst,
relax, tether, ping, subscribe, aside {move}` (a gesture of the arms while he talks: no job, no event, and only when
nothing else is going on), `stay {seconds}` (he waits, ready, for a move that somebody still tries in the simulator).
`execute` and `catalog` are the older names of `act` and `moves`. Learning: `run {skill,
count, wait, guard_tilt_deg, trace}, play {frames, hold_s, guard_tilt_deg, balance, balance_from}, pose, torque, joints,
skills, motions, motion_get/save/delete, skill_save/delete, calibration, servo_calibration, servo_calibrate {id, offset,
limits, save, reason}`. `run` knows no library move: only `sleep`, `settle`, the head's gestures and the sequences saved with
`skill_save`. `balance` is "left", "right" or "both", the legs that carry him from frame `balance_from` on: their
ankles answer the balance sensor meanwhile (`motion/balance.py`).
- Every finished job is appended to `~/.local/share/tonypi/jobs.jsonl` (wall-clock t_start/t_end, max_tilt_deg,
  yaw_deg, rot_deg, end tilt, lying_after, hottest servo before/after, battery). The last 200 stay in memory for `job`.
  `trace: true` writes an IMU trace to `~/.local/share/tonypi/traces/<id>.jsonl`.
- `servo_calibrate` writes servo EEPROM: owner's yes plus a reason; every call is logged to
  `servo-calibration-log.jsonl`.
- Try things on a simulated Tony first: `TONYPI_RUN_DIR=/tmp/tonypi-sim uv run python -m tonypi.tonyd.server --sim`.
