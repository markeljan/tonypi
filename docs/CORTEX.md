# Cortex: a brain-region harness for Tony (2026-12-09)

`src/tonypi/cortex/` is an experimental harness that splits Tony's control into brain-region modules sharing a
global workspace, instead of one monolithic LLM loop. It complements the live mode (docs/BRAIN.md): it can be
driven from a request, it runs against the real robot only through tonyd's everyday `execute` op, and it runs
deterministically in a pure-Python simulator so that configurations can be compared as hypotheses.

It is a research harness. Nothing in it is wired into the voice service or autonomy, and it changes no existing
behaviour.

## Regions

```
             ┌────────────────────────── Global Workspace (slots, ignition, habituation) ──────────────────────────┐
             │  broadcast to all regions · stream of consciousness log (stream.jsonl)                              │
             └──▲───────────▲────────────────▲─────────────────▲──────────────────▲─────────────────▲──────────────┘
                │percepts   │drives/affect   │objects          │prediction errors │dopamine RPE     │goals/thoughts
 tonyd state ─► brainstem ─► hypothalamus    columns (TBT) ◄── hippocampus (pose, map, episodes, replay)
                            (vetoes, gains)   ▲ camera features          ▲                 │
                                              │                          │                 ▼
                                    body.observe()               cerebellum (forward models) ◄─ job outcome
                                                                         │                 ▲
 request ─► prefrontal (System 1 rules · System 2 LLM on impasse) ─► proposals ─► basal ganglia ─► motor ─► tonyd
```

| Region | File | What it does | Brain idea |
|---|---|---|---|
| Brainstem | `brainstem.py` | tonyd state → interoception; posts only changes (fell, latched, camera) | Sensory relay |
| Hypothalamus | `brainstem.py` | Drives (energy, heat, stability, curiosity), affect (valence, arousal), vetoes, attention gains | Homeostasis |
| Cortical columns | `columns.py` | Each column covers a sector of the view and holds whole-object models as features at locations. Sensed features vote for (object, origin) hypotheses. Columns vote laterally. An object needs more than half its distinct features. Unexplained recurring features become new objects. | Thousand Brains (Hawkins; Monty) |
| Cerebellum | `cerebellum.py` | Per library skill forward model (yaw/step, tilt, fall risk, duration, stride), delta-rule learning from prediction error, turn/step planning with the learned models. Seeded from `jobs.jsonl`. | Forward models, climbing-fibre error |
| Basal ganglia | `basal_ganglia.py` | Go (value, urgency, Q) vs NoGo (predicted fall risk, recent failure, vetoes). A softmax picks among proposals over threshold. Reward prediction error updates Q. | Disinhibition, dopamine RPE |
| Hippocampus | `hippocampus.py` | Path integration (IMU heading + predicted displacement), place map of objects, episodic log, replay of surprising episodes | Grid/place cells, sharp-wave replay |
| Prefrontal | `prefrontal.py` | Goals (find, approach, face, turn, gesture, explore, rest, say) and System 1 policies. An optional System 2 `Deliberator` is called only for unparsed requests or impasses: Claude Opus 5.6 by default (`claude_deliberator`), Claude Fable 5.2 with `--deliberate fable` for hard cases, or Gemini (`gemini_deliberator`). Its replies use structured output, so they stay in the goal vocabulary. | Executive control, dual process |
| Workspace | `workspace.py` | Up to `slots` contents ignite each cycle. Salience is base × (1 + surprise) × drive gain, with habituation. | Global Workspace Theory |
| Precision | `brain.py` | REBUS dial. An impasse relaxes precision: hotter selection, lower ignition, faster learning, weaker lateral priors, less fear of falling. Precision consolidates again after a few cycles. | REBUS / entropic brain |

One `Brain.step()` is one cognitive cycle: sense → perceive → feel → attend → propose → select → act → learn.

## Safety contract (CLAUDE.md hard rules)

- The only motion path is `TonydBody.execute`, which calls tonyd's `execute` op, the same path as the MCP everyday tools. That keeps the curated catalog, count limit 1..5, temperature and battery refusals, the stop latch and idle torque. Skills outside the everyday set are refused before tonyd is called.
- The body is observe-only by default. `--allow-motion` also takes the shared robot lock (`/run/lock/tonypi-robot.lock`) and refuses to start if another process holds it.
- The cortex never sets or clears a stop latch. A latch vetoes every motion family, the head included.
- No joint angles are produced. The cerebellum learns which library skill to use and how many steps, not how to move joints.
- Falls: the brainstem proposes the library `get_up` (as an everyday brain would). Pass `--no-auto-get-up` to leave recovery to tonyd and the owner. A latch always wins.
- System 2 (LLM) outputs goals in the small vocabulary only. Malformed goals are dropped.

## Running

```sh
uv run tonypi-cortex presets                                   # the configurations (hypotheses)
uv run tonypi-cortex sim --scenario cluttered --stream         # watch one run's stream of consciousness
uv run tonypi-cortex experiment --seeds 30 --out runs/cortex   # presets × scenarios × seeds → results.{jsonl,md}
# on the robot (stop the voice brain from moving him first; the shared lock is checked):
uv run tonypi-cortex run "find the red ball"                       # observe-only
uv run tonypi-cortex run "go to the red ball" --allow-motion       # moves with everyday skills
# System 2 needs Anthropic credentials on the Pi (`ant auth login` or ANTHROPIC_API_KEY); without them it stays silent
# and System 1 carries on. Calls happen only on impasses, so no token budget is set.
```

On the robot, logs go to `~/.local/share/tonypi/cortex/` (`stream.jsonl`, `episodes.jsonl`, `cerebellum.json`).
Perception runs on Claude Opus 5.6 over wifi (owner's direction: flagship cloud models, nothing local). Each look
sends the head-camera snapshot and gets back labelled objects with their image column and an estimated distance.
Bearing comes from the column and the lens (91° from edge to edge). A look is reused for 4 s unless the head or body moved, so a cycle
does not cost a call. `--vision colors` uses LAB colour blobs from `data/lab_colors.yaml` instead (plain OpenCV, no
model).

## Hypotheses as presets

The presets map to the research thread's hypotheses (consci-harness-v0):

| Preset | Hypothesis | Change from `balanced` |
|---|---|---|
| `reflexive` | baseline | no columns, no learning, 1 slot, greedy, fixed precision, broadcasts everything |
| `balanced` | default | 3 columns, learning, 3 slots, prediction-error messaging, relax-then-consolidate |
| `thousand_brains` | H1 | 8 columns, lateral voting, 5 slots |
| `no_voting` | H1 ablation | 8 columns, no lateral voting |
| `rebus` | H2 | permanently relaxed precision, 7 slots, low ignition |
| `chatty` | H5 ablation | every recognition is posted, not only prediction errors |
| `sleepy` | H7 (sleep) | hippocampal replay after every goal |

Scenarios (`experiment.py`):

- `fetch_behind`: a ball behind-right. turn_right is weak (~2°/step vs 9° left), so the learned cerebellum goes the long way.
- `long_walk`: 2.6 m ahead. Visual odometry corrects the stride prior.
- `cluttered`: a chair, a table and a ball. The chair and table share leg features.
- `cluttered_noisy`: the same scene, with a sensor patch that hallucinates features in half of the looks.

### First results (simulation, 30 seeds, 2026-12-09)

Reached = ended within 0.45 m of the target by ground truth. Full table: `tonypi-cortex experiment --seeds 30`.

| Scenario | reflexive | balanced | thousand_brains | no_voting | rebus | chatty |
|---|---|---|---|---|---|---|
| fetch_behind reached | 29/30 | 30/30 | 30/30 | 30/30 | 29/30 | 30/30 |
| fetch_behind sim s | 172 | 116 | 116 | 116 | 130 | 116 |
| cluttered reached | 0/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 |
| cluttered_noisy reached | 0/30 | 29/30 | 29/30 | 29/30 | 30/30 | 29/30 |
| cluttered_noisy messages | 1260 | 21 | 19 | 49 | 14 | 281 |
| long_walk reached | 30/30 | 29/30 | 29/30 | 30/30 | 30/30 | 29/30 |

Read with care: this is a toy world built to show the mechanisms. It is not evidence about brains or about the
real robot.

- **Learned forward models help.** With them, fetch_behind takes 116 s instead of 172 s, and the yaw error falls from 1.4°/step to 0.1°/step.
- **Object models are what solve clutter.** `reflexive` fails every cluttered run.
- **H5 holds.** Prediction-error-only messaging cut messages by 2-13x with identical outcomes (`balanced` vs `chatty`).
- **H1 voting shows mainly in message count.** Under hallucination, `no_voting` posted 49 messages against 19 for `thousand_brains`, with the same success. 8 columns did no better than 3 here.
- **H2 is mixed.** `rebus` was best under hallucination (no impasses, 74 s vs 88 s) but slower in fetch_behind (130 s vs 116 s). That fits "relaxed precision helps when priors mislead and costs when they are right".

## Limits and next steps

- The simulator is kinematic: there is no MuJoCo body and falls are random draws. The Motion Lab's MuJoCo world (`lab/sim.py`) could back a `SimBody` later.
- Cloud vision gives labels and guessed distances, not object parts, so on the robot each object is a single-feature model. The phone's LiDAR (`phone_depth_at`) could replace the guessed distances.
- Displacement is never measured by tonyd. The cerebellum learns stride only from visual odometry, which is noisy at range.
- Not yet on hardware: first run observe-only, then `--allow-motion` with the owner present (docs/ACCEPTANCE.md).
- Swarm-of-agents ideas (an LLM per column, H3 criticality) belong in the separate swarm work. The interfaces here (`Content`, `Proposal`, `Deliberator`) are where they would plug in.
