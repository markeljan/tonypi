# TonyPi

TonyPi is an experimental from-scratch software stack for a Hiwonder TonyPi humanoid on a Raspberry Pi 5. Who lives in it is **Teddy**, a small mechanical companion in the spirit of the bear from *A.I. Artificial Intelligence*: calm, loyal, slightly weary ([soul.md](soul.md)). He listens and looks all the time, without a wake word, remembers what he is told, tries out new moves in a simulation of himself while nobody needs him, and keeps the ones that work.

`tonyd` owns the robot's body, sensors and camera; local reflexes and safety checks do not depend on a language model. On top of it a quick mind talks and moves (a live voice at ElevenLabs), a deep one works things out (Codex or Claude, on their subscriptions), and a memory keeps the days ([the mind](docs/MIND.md)). An optional [iPeripheral](https://github.com/markeljan/iPeripheral) iPhone app supplies additional sensing and a face.

```mermaid
flowchart LR
  Human(["his human"]) <--> Quick["the quick half<br/>a live voice: hears, talks, acts"]
  Quick -- think --> Deep["the deep half<br/>Codex or Claude: web, code, long work"]
  Deep -- answer --> Quick
  Engine["companion engine<br/>notices, wakes the voice, stops the body"] --> Quick
  Quick <--> Memory[("memory<br/>one SQLite file")]
  Deep <--> Memory
  Quick --> Body["tonyd<br/>body, camera, reflexes"]
  Deep --> MCP["tonypi-mcp<br/>127.0.0.1:8765/mcp"] --> Body
  Engine <--> Body
  Dreamer["dreamer and lab<br/>MuJoCo"] <--> Body
  Phone["iPhone / iPeripheral"] <--> Bridge["phone bridge"] <--> Body
  Local["offline fallback<br/>LFM3-Omni + Piper, off by default"] --> Body
```

Everyday motion uses [ten named tools](docs/MOTION_LAYER.md); joint control (`play_frames`, `simulate_motion`, `set_pose`) is available only from a separate, loopback-only learning server that runs when you start it (`tonypi-mcp-learning.service`, `127.0.0.1:8768`). [Motion provenance and model results](docs/MOTION_SOURCES.md) distinguish available library candidates from actions still blocked pending validation. Hardware acceptance remains supervised.

## Hardware

- Hiwonder TonyPi humanoid, servo controller, servos and IMU; Raspberry Pi 5 (the documented system uses 8 GB).
- Robot camera, microphone and speaker; a suitable power supply and battery.
- Optional iPhone with supported cameras and LiDAR for the companion bridge. Features depend on the device.

## Getting started

This is a hardware-specific, evolving system, not a turnkey distribution. Read [acceptance and safety](docs/ACCEPTANCE.md) and inspect the provisioning scripts before running them. The scripts assume Raspberry Pi OS Lite 64-bit, a `pi` user and a checkout at `/home/pi/tonypi`; they install packages, services and models and modify system configuration. Adapt these assumptions to your machine.

```sh
git clone https://github.com/markeljan/tonypi.git ~/tonypi
cd ~/tonypi
# Review provision/provision.sh and provision/systemd/ first.
sudo ./provision/provision.sh
```

Provisioning installs the Python dependencies, the simulator's model, Claude Code and Codex, builds `llama.cpp`, and downloads the models of the offline fallback. Then tell him who pays for his thoughts, in `/home/pi/tonypi/.env` (from [.env.example](.env.example), `chmod 600`, never in Git):

```sh
# his voice: an ElevenLabs workspace with a voice called Teddy
ELEVENLABS_API_KEY=
# your Claude plan: `claude setup-token` on any computer makes this
CLAUDE_CODE_OAUTH_TOKEN=
# Google: quick looks through the camera
GEMINI_API_KEY=
```

ChatGPT comes through a Codex sign-in instead of a key ([the brain](docs/BRAIN.md)). Everything is optional: each job has a list of models, the first one that works does it, and `tony models` shows which that is and what is missing. [Which model does what, and why](docs/MIND.md#which-model-does-which-job).

### RoboHarness Streamable HTTP MCP

Tony's own brain connects to `tonypi-mcp.service` (`http://127.0.0.1:8765/mcp`), which offers the everyday tools only. External harnesses such as **RoboHarness** also need joint control and the simulator (`play_frames`, `simulate_motion`). Those are on a second server that never starts by itself:

```sh
sudo systemctl start tonypi-mcp-learning        # on the robot: http://127.0.0.1:8768/mcp
ssh -L 8765:127.0.0.1:8768 pi@tonypi.local      # on a laptop: RoboHarness finds it at its default address
```

Both listen on loopback only, and the learning server refuses any other address.

### Motion Lab dashboard (sim-first self-made moves)

```sh
uv sync --extra lab --extra simulation && uv run tonypi-sim install
uv run tonypi-lab serve            # http://127.0.0.1:8770; on the Pi: tonypi-lab.service, for the home network
uv run tonypi-lab link             # on the Pi: the address of the live page, with its key, and a code for your phone
```

`/live` shows what he imagines beside what he does, his cameras, and every move to try, on a phone or a computer.

Calibrate every servo against MuJoCo, chat with Claude by text, image or voice, design moves in joint space,
simulate them, run them on Tony only after the simulation gate passes, refine them numerically and save them.
Tony's voice brain gets the same lab through MCP (`lab_try`, `lab_save`, `lab_run`). See
[docs/MOTION_LAB.md](docs/MOTION_LAB.md).

### MuJoCo 4.0.1 + MuJoCo Studio simulation

For local development or pre-hardware motion verification (macOS or Linux Pi 5):

```sh
uv sync --extra agent --extra gemini --extra simulation --group dev
uv run --extra simulation tonypi-sim status
uv run --extra simulation tonypi-sim studio --gfx web --port 8080
```

MuJoCo 4.0.1 Studio serves an interactive 3D WebAssembly viewer (Filament PBR, Dear ImGui, and `SimHistory` timeline scrubbing) at `http://localhost:8080/`, while headless simulation automatically picks `MUJOCO_GL=cgl` on macOS and `MUJOCO_GL=osmesa` on Linux Pi 5. See [docs/SIMULATION.md](docs/SIMULATION.md).

Tony's own moves are in `data/moves` and Hiwonder's 116 official ones in `data/original` (MIT, Copyright (c) 2026 Hiwonder); [moves](docs/MOVES.md) says what works. 23 older recordings in the catalog exist only on the owner's Hiwonder image/SD card: import those from your own `.d6a` files into `~/.local/share/tonypi/factory-motions`, see [factory motions](docs/FACTORY_MOTIONS.md). Without them the library actions that use them stay unavailable.

## Safety

Keep a person at the robot and a clear, padded area during testing. Use the stop controls, secure the robot against falls, watch battery and servo temperatures, and test unfamiliar motions in simulation before hardware. `tonyd` owns the hardware; avoid competing processes and never assume a model or simulation guarantees physical safety. See [body learning](docs/BODY_LEARNING.md), [simulation](docs/SIMULATION.md) and [acceptance](docs/ACCEPTANCE.md).

## Models and documentation

[The mind](docs/MIND.md) says which cloud model does which job, how the memory works and what both were measured against. [Models and benchmarks](docs/MODELS.md) describes the local LFM3-Omni-2B offline fallback setup and alternatives. Before downloading, review and accept [each model's terms](THIRD_PARTY.md). LFM3-Omni-2B and LFM3-1.7B use Liquid's LFM Open License v1.0 with a US$10 million annual-revenue commercial-use threshold. Piper's runtime is GPL-3.0-or-later; the configured Lessac voice's card points to research-only dataset terms, so unrestricted/commercial weight rights remain unresolved. The two configured sherpa-onnx models identify Apache-2.0 terms separately from the Apache-2.0 runtime. No weights are distributed here. [Brain](docs/BRAIN.md), [Companion](docs/COMPANION.md) (how he notices without a wake word), [Cortex](docs/CORTEX.md) (experimental brain-region harness: Thousand-Brains columns, cerebellar forward models, basal ganglia, global workspace; `tonypi-cortex`), [GPT-Live](docs/GPT_LIVE.md), [body experiments](docs/BODY_EXPERIMENTS.md), and the [roadmap](docs/ROADMAP.md) describe implementation and outstanding work. Robot behavior, reliable walking, fall recovery and autonomy remain active areas of testing.

The previous harness experiments remain on `deprecated/harness-own` (custom Claude SDK loop), `deprecated/harness-hermes` (Hermes Agent) and `deprecated/harness-pi` (pi agent). See the [archived bake-off](docs/archive/HARNESS_BAKEOFF.md).

## License

Project-authored material is MIT licensed; see [LICENSE](LICENSE). Hiwonder's official moves in `data/original` carry Hiwonder's own MIT notice. Other user-imported Hiwonder frames are outside Git, are not redistributed and are not covered by that grant. Third-party software and models have their own licenses, including the optional GPL Piper integration and model-use restrictions. See [THIRD_PARTY.md](THIRD_PARTY.md) before use or redistribution; the MIT grant is not a license for a combined binary or downloaded model.
