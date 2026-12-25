# Roadmap

Status markers: [x] done · [~] in progress · [ ] todo

## 0. Clean OS (2026-10-28)
- [x] Audit of the old Hiwonder image (users, services, hardware, protocol)
- [x] Motion library converted to JSON (`data/motions`, 83 motions)
- [x] New HAL (`src/tonypi/hal`) tested live: IMU 102 Hz, battery, 16 servos, head PWM
- [x] Reflash to Raspberry Pi OS Lite 64-bit (trixie 2026-10-06) with cloud-init: user `pi`, same SSH host keys, Wi-Fi, this repo in `/home/pi/tonypi`
- [x] First-boot provisioning (`provision/provision.sh`): packages, groups, udev, journald cap, uv, llama.cpp, LFM models, systemd units
  (ran clean 2026-10-28; `tools/bench.py` passes on the new OS, I2C-1 still empty)

## 1. Local models (first priority)
- [x] llama.cpp built natively (NEON/KleidiAI); `llama-bench` + task benchmarks on this Pi → `docs/MODELS.md` (2026-10-29)
- [x] `tonypi-llm.service`: llama-server on 127.0.0.1:8080 with **LFM3-Omni-2B** (brain + vision + speech-to-text), ~2 s per command (2026-10-29; replaced LFM2.5-1.2B)
- [x] Vision: same LFM3-Omni server (no separate VLM service), ~15 s per image
- [x] Speech-to-text second pass with LFM3-Omni: 0% word errors on the robot mic vs 18% streaming-only
- [x] Tested audio straight into the plan (1.3 s faster, less accurate: kept as `TONYPI_VOICE=direct`); end-to-end voice latency 7.3 s → ~3.5 s (2026-10-29)
- [x] Follow-up window: 6 s to start a follow-up without the wake phrase after each answer (no tones)
- [ ] Always-on listening: audio-only addressee detection was 5–8/12 on real speech (docs/MODELS.md); try name-anywhere + d1, or a visual "facing me" cue
- [ ] Same prompts against the Mac's OpenAI-compatible endpoint (LM Studio) for comparison

## 2. Body runtime (`tonyd`)
- [x] One program owns the board and the camera; torque off when idle; watchdogs for heat, battery and balance (2026-10-29)
- [x] Rebuilt (2026-12-22, `docs/CORE.md`): body and pictures in shared memory, events, everything else a client. Simulated
  board, 2026-12-25: 5 ms from a request to the first servo, 9 ms from a stop to the last one
- [x] Falls: he feels one coming, lets go, gets up from his face, his back and his side and finishes what he was doing. On
  the real body he has done so after every fall since 23 December; he also says whether somebody pushed him
- [~] Walking and turning, steered by his sense of balance: four real turns on 24 December without a fall, the walk fell. The
  walk of 25 December, made for his soft carpet, holds up in the simulator and still has to be walked
- [~] He knows where he stands, by his legs, the gyro and the carpet that his camera sees (2026-12-24): simulated within
  4 cm; the real one has recognized his carpet after two turns
- [~] "Come here" and "go back to your place", looking at the floor in front of him first (2026-12-25): simulated only
- [ ] Measure on the real one: `tools/latency.py --him`, `tools/way_eval.py`

## 3. Senses
- [x] Camera service in tonyd: continuous capture, latest frame, ~30 ms JPEG snapshot (M1)
- [ ] Detectors on the live frame (person/YOLO26n, AprilTag)
- [x] Audio: always-on mic → "hey Tony" wake word → streaming STT → command; Piper TTS → speaker (2026-10-28)
- [ ] Barge-in while speaking; better far-field mic
- [x] No wake word: the companion engine hears, sees and feels all the time (2026-12-09, `docs/COMPANION.md`)
- [~] "Stop" while it is being said, with every voice: live transcription reads along while he moves or talks
  (2026-12-22); its speed is to be measured on the robot

## 4. Brain
- [x] Robot MCP server `tonypi-mcp` (Streamable HTTP :8765); current everyday and learning profiles are documented
  in `docs/MOTION_LAYER.md` (original broad interface replaced).
- [x] Local fast loop: JSON-schema plan (say + ≤6 enum actions), offline, ~2–4 s (`tonypi-agent`, 2026-10-28; LFM3-Omni since 2026-10-29)
- [x] Harness bake-off own / Hermes / pi (2026-10-30, `docs/archive/HARNESS_BAKEOFF.md`): retired to branches
  `deprecated/harness-*`; live mode (GPT-Live-1 voice + Codex brain) is the one harness, LFM3 agent the offline fallback
- [x] Live mode default at boot; root `AGENTS.md` self-model, skills in `.agents/skills/`, robot-specific compaction
  (2026-10-30, `docs/BRAIN.md`)
- [~] Goals and the autonomy scheduler: built 2026-10-30, to be proven by `docs/ACCEPTANCE.md`
- [x] Teddy (2026-12-22, `docs/MIND.md`): `soul.md` in every prompt; a voice of his own that acts by itself while the deep
  brain works; a list of models for every job, subscriptions first; the memory in one searchable file, tidied at night
- [ ] The same on the robot: >= 9/10 spoken commands done exactly once; first motion after "wave" < 2 s
  (`docs/ACCEPTANCE.md`)
- [ ] Finish the memory test with answers (`tools/memory_eval.py`): 6 of 45 questions are done
- [ ] "Go get that": phone/camera target → turn by gyro → walk in checked legs (skill walk-to-target), then visual servoing
- [~] Cortex harness (2026-12-09, `docs/CORTEX.md`): brain-region modules (columns, cerebellum, basal ganglia,
  hippocampus, prefrontal, global workspace) in simulation; next: observe-only run on hardware, then supervised motion

## 5. Better motion
- [x] One library (2026-12-23): a move file that the simulator has checked in 64 worlds, or nothing (`docs/MOTION_LAYER.md`)
- [x] A simulator that explains him: one set of numbers for his servos, his weight and his carpet fits every recording of
  24 December (2026-12-25, `docs/MOVES.md`, "On a carpet")
- [x] A twin beside every real move, dreams of new moves, dances with their tunes, practice when asked (`docs/MOTION_LAB.md`)
- [~] The checked moves on the real body, in the order of `docs/MOVES.md`, "What the real body has shown": 34 of them so far.
  A pass in the simulator is no proof
- [~] Body learning (`docs/BODY_LEARNING.md`): he learns how stiffly his servos hold and where his weight sits from every
  move; the measured trials of 2026-10-30 (`trial`, `compare`, `body_sweep`) stay in the learning profile
- [ ] Goals g1-g4: body model of 16 servos, get_up >= 9/10 both sides, walk 1 m straight 3/3, turn 90 deg +-10
- [ ] A learned walk (policy, 50 Hz), once his real steps agree with the simulated ones
