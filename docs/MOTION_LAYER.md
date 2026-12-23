# Motion library and MCP profiles

Everyday requests select named library actions; the model does not generate joint angles. tonyd alone owns
servos/camera and reflexes. The HTTP MCP service defaults to the everyday profile:

| Tool | Arguments / purpose |
|---|---|
| `move` | `direction`: forward, backward, turn_left, turn_right, side_left, side_right; `steps=1`, `wait=true` |
| `posture` | `name`: stand, squat, rest (a low squat that stays up with the motors off), lie_down; `wait=true` |
| `get_up` | `wait=true`; tonyd chooses the get-up from how he lies |
| `gesture` | known catalog `name`, `wait=true` |
| `look` | `pan_deg=0` (-35..35), `tilt_deg=0` (-40..25); goes in small checked steps, returns at once |
| `perceive` | `mode`: snapshot (default) or context |
| `say` | `text` |
| `stop` | stop and latch without motion; never clears the latch |
| `status` | body/job state and every move `run_skill` can do, with the reason when one is not available |
| `run_skill` | `skill`, `count=1`, `wait=true` |
| `lab_moves`, `lab_try`, `lab_save`, `lab_run`, `lab_dream` | his own moves: list, design and simulate, save, run by name, dream up (docs/MOTION_LAB.md). They ask the running lab; the MCP server has no simulator of its own |
| `see_myself`, `home_*` | the desk camera and the home's devices (docs/HOME.md) |

Without MCP, any brain has the same through `core.client.BodyClient` (docs/CORE.md).

Unknown names and invalid counts/arguments fail. A requested distance or turn angle needs measured calibration;
step count is not distance. If no available action fits, Tony says so and waits for an owner request to learn,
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
`sudo systemctl stop tonypi-mcp-learning`); the everyday HTTP service (:8765) remains separate. Learning adds `practice_skill` for experimental/legacy skill execution with an optional custom tilt guard.
`run_skill` keeps the same curated-only contract and `skill/count/wait` schema in both profiles.
Learning retains joint/frame/torque authoring, calibration, trials,
comparison, body sweeps, detailed inspection, simulation and evidence-gated `promote_skill` tools. It does not bypass tonyd or clear a stop latch.
EEPROM calibration and safety-code changes still require their specific owner authorization.

## Evidence and promotion

Keep provenance (source revision, license, original action name), preconditions, duration, calibration/servo limits
and safety metadata with a motion. Imported or saved frames are candidates, not automatically everyday actions.
Reject unknown channels, invalid frames, limit clipping and stale calibration/content evidence. Validate exact
content through kinematic/servo-limit checks and simulation before library verification. Composite skills must
resolve entirely to allowed verified actions; saving a composite cannot launder an unverified motion.

Report evidence separately: source available, model verification passed, hardware action completed, measured task
success. A stable simulator run does not prove a wave, kick, distance, obstacle crossing or real-robot reliability.
The audit entrypoint is `uv run python tools/audit_motion_library.py`; it reads calibration and runs model-only
experiments, never physical moves. Inspect the source/license findings in `docs/MOTION_SOURCES.md` and exact
per-action evidence in `data/motion_catalog.json`; a raw asset's presence does not make its action available.
For an owner-authorized learned candidate, after the verification and measured-trial gates are satisfied,
`uv run python tools/promote_motion.py <name> <simulation-report-id>` records the promoted exact frame sequence.
It never moves the body and refuses missing/stale/insufficient evidence. Promotion requires at least five
exact-frame, calibration/start-matched, no-fall job and ledger records. Promoted sequences support count 1 only
and are refused while tethered until their walking accounting is verified. This is not an everyday MCP tool.

Physical acceptance is supervised and records exact motion/calibration hashes, job IDs, conditions and failures.
An improved motion additionally follows the repeated comparison criteria in `BODY_LEARNING.md` before promotion.
The idle-only `tools/archive_motion_candidates.py --apply` moves legacy user motions/skills to a timestamped archive
with checksums and restore instructions. Archive superseded user motions/skills under `~/.local/share/tonypi` with an inventory and restore path; never delete
them as cleanup or silently overwrite a user-authored override.

Fall detection → get-up → resume is a tonyd responsibility (docs/CORE.md, "Reflexes"). It must preserve stop/cancel,
battery, thermal, preconditions and job bounds. If recovery cannot run, report failure and remain stopped; an LLM must
not improvise joint-level recovery.

## Supervised real-robot acceptance (owner runs later)

No physical motion is part of this rework's deployment verification. Leave the deliberately muted voice stopped.

The checklist is conditional: run only actions currently available in `status`. Model failures and clipping
remain blocked; supervised acceptance does not bypass that gate. Every move has model evidence only until it was measured
on the robot; walking distance, turning angle and reliability still require measurement.

1. Read `status`: idle, no active job, battery at least 10.9 V, hottest servo below 70 C; inspect catalog evidence.
   Check tool discovery: the everyday tools of the table above; the separate learning client exposes fine tools.
2. Call `stop`, then `status`; confirm latch and no motion. Invalid names/counts and unverified composites must fail
   without starting a body job. The owner explicitly requests movement before continuing past a latch.
3. Run available stand, wave and bow individually from their documented starting posture; record jobs, peak/end tilt and video.
4. Run available one-step forward/backward, turn and side-step actions separately. Measure gyro yaw and phone displacement;
   do not derive distance from step count or screenshots. Check stable finish and stop response between jobs.
5. Run squat and rest, then the get-ups from `lie_down` and `lie_down_front`. Confirm orientation choice and stable finish. Test recovery/resume only with a short job and confirm stop cancels pending recovery.
6. Only after applicable prior checks pass, test available kicks and composites individually. Record failures and withhold affected actions;
   repeat reliability trials before claiming them proven. Leave voice stopped until the owner chooses to unmute it.
