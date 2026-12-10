# Tony's mind: architecture and runbook (2026-10-30)

One harness: **live mode**. GPT-Live-1 is the voice; a Codex app-server is the brain. It is the only harness with a
shell, web, the phone, native goals and skills. The bake-off harnesses (own, Hermes, pi) are retired to branches
`deprecated/harness-{own,hermes,pi}`; what worked there was ported (own's measured `trial` and task contract, the
pi/Hermes skill texts, pi's "few photos" lesson). The local LFM3 agent (`tonypi-agent`) stays as the offline fallback.
Agent-facing summary: `AGENTS.md`. Measurable checks: `docs/ACCEPTANCE.md`.

## Parts
```
mic/speaker ── tonypi-voice (src/tonypi/voice/service.py) ── stop reflex (STOP_WORDS → tonyd stop + latch, no LLM)
                 │ GPT-Live-1 realtime (WebRTC), prompt prompts/live_voice.md: delegates every request
                 ▼
               codex app-server, CODEX_HOME ~/.config/tonypi/codex-live (src/tonypi/voice/live.py)
                 ├ L: persistent brain thread (gpt-6.2-sol, low, fast) ← AGENTS.md + codex_developer.md + memory snapshot
                 ├ tasks: tony_start_task workers (persistent threads, sol|astra, optional Codex goal)
                 └ autonomy: one session thread at a time (sol, medium, Codex goal) ← codex_autonomy.md
               MCP: tonypi (10 everyday library tools, :8765) · phone (iPhone bridge, :8767, optional)
tonyd (body daemon, safety reflexes) ← every move; jobs.jsonl
brain dir ~/.local/share/tonypi/brain (memory, goals, journal, learning) ← `tony` CLI, the learning runner
```

## Voice
- `tonypi-voice.service` runs live mode by default (`TONYPI_VOICE_MODE=live`), enabled at boot. GPT-Live hears and
  speaks; it hands every request to L (Codex `clientManagedHandoffs:false`, bemTags). The service bridges requests
  GPT-Live answered itself or Codex missed: fragments are merged (2 s of no new speech), 1-2 word fragments dropped,
  duplicates logged once. A fragment is bridged only if the companion engine judged it addressed to Tony (a TV
  isn't answered); an identical delegation within 10 s of one Codex took is not bridged again.
- No wake word (owner, 2026-12-09; design in docs/COMPANION.md): the mic, camera and body sensors run all the time
  through the companion engine (`src/tonypi/companion/`). The GPT-Live session is connected only while there is
  something to hear. The app-server,
  L, tasks and autonomy keep running; only the realtime session on L stops (`thread/realtime/stop`) and starts
  again (~4.5 s; capped at 25 s, failing fast if Codex reports it closed). It disconnects after `TONYPI_VOICE_IDLE_S` (60)
  s without a real exchange (a delegation, an L turn, a running task, Tony speaking or given words to say, a typed
  request, held audio still replaying); speech that leads nowhere (a TV) keeps it up at most `TONYPI_HEARD_AWAKE_S`
  (120) s past the last exchange. Autonomy doesn't keep it awake.
- Reconnect: the engine's energy voice detector (no model) hears every mic chunk. A speech onset that stands out
  from habituated background talk, or any speech while someone is engaged with Tony (conversation, facing him,
  touching him), holds the mic from 2 s before the onset and replays it into the session once it is ready (0.5 s
  lead-in, 1.5x, silences over 0.2 s skipped), so "Tony, wave" arrives whole. People arriving or waving (camera)
  and being handled (IMU/joints) connect it too. Speech during a start holds too.
- Without a session: typed/phone requests start one in the background (L's turn doesn't wait); text for GPT-Live
  while it starts waits in `pending_speech`; with no session at all, `speak()` and L's answers to the owner's turns
  use Piper. A session that drops while L works reconnects with backoff (not after a planned sleep). Two failed starts
  in a row: with local models "fallback" (`tonypi-models`), the local ears (continuous streaming ASR, no wake word)
  send what the engine judges meant for Tony to L (`local_asr`) and Piper answers; with local models "off" (the
  default) nothing local loads and Tony waits for the cloud. GPT-Live is retried every 120 s; the brain stays up.
  `status`: `session`, `idle_s`, `busy`, `wakes`, `replay`, `local_models`, `companion`.
- Stop is an intent in the engine, not a keyword override: a stop at the start of an utterance stops a moving body on
  the partial transcript (latched, before any model); while nothing moves, only a stop judged meant for Tony stops
  and latches, and a doubtful one goes to L with an <attention> note. A sudden shout pauses a moving body (no
  latch); a move that starts while Tony is held is paused. Every stop interrupts L, cancels body tasks and ends an
  autonomy session. The latch lifts when the owner speaks to Tony again (addressed, Tony's own mic, no stop word,
  not the replay around the stop).
- Phone mic requests are labelled; one Tony's own mic also heard is dropped. Only Tony's own mic clears the latch.

## Brain L
- Persistent thread (state in `~/.local/share/tonypi/live/state.json`). Developer instructions =
  `prompts/codex_developer.md` + the memory snapshot (`tony memory`). Project doc = root `AGENTS.md`.
- Rotated to a new thread when older than 20 h or its context passes 90k input tokens (checked at service start); the
  new one gets a continuity note pointing at the brain dir and the journal. Compaction at 80k with a robot-specific
  `compact_prompt`.
- Short turns: quick body work and corrections itself; anything over ~20 s goes to a task.

## Background tasks
`tony_start_task(title, brief, uses_body, effort, tier, goal)`: a persistent worker thread (`codex_worker.md`), tier
sol or astra, `goal` = measurable success criteria set as the thread's Codex goal. Result: status
done|partial|failed|blocked, spoken_sentence (spoken once), details, lesson, commits, needs_voice_restart, question
(owner-only decisions). Each task is a line in `live/tasks.jsonl` and the journal; a lesson goes to MEMORY.md.
Task ids persist across restarts (`1030-t7`).
Worker goals have no per-task token budget: `thread/goal/set` omits `tokenBudget`, which creates a goal with
`tokenBudget: null` on both new and forked threads. Usage is still recorded. This applies to workers created after
the voice reloads; existing goals keep their stored budgets. From L, use `tony_restart_voice` once all tasks finish;
background workers report `needs_voice_restart: true` instead of restarting the service themselves.

## Autonomy (`src/tonypi/voice/autonomy.py`)
- Off by default (owner's direction, 2026-10-30: no tokens while Tony only waits for the wake word). It runs only
  while `wander_until` is in the future (`tony autonomy wander [MIN]`, default 30 min; the owner says "go wander")
  or for one session after `tony autonomy now`; `tony autonomy stop` ends both. A wander ending ends its session.
- Every 15 s while allowed: if nobody spoke and L was idle for 75 s, no body task runs, no session runs, 90 s since the last one,
  autonomy tokens today < 25M and the rate-limit windows are under 70 % / 60 %, start a session.
- Goal: `store.next_goal(body_ok)`: owner goals first by priority, then active self goals, then proposed self goals;
  none → the next unmet curriculum rung or a non-body self-review. At most 4 sessions per goal per day.
- body_ok: battery >= 11.0 V (or unknown with the tether on), hottest servo < 70 C, no stop latch, not body-paused.
- Session: a new thread (`codex_autonomy.md` + snapshot), `thread/goal/set {objective, tokenBudget 400k}`, 15 min wall
  cap. Ends on goal complete/blocked/budget, 60 s without a turn, the cap, or owner speech (within 2 s: goal paused,
  turn interrupted, body stopped without a latch). A spoken stop also sets `body_paused_until` = now + 30 min.
- Owner control (via L or a shell): `tony autonomy wander [MIN]`, `stop`, `now`, `pause [MIN]`, `body-pause [MIN]`,
  `resume`, `status`.

## Memory (`tonypi.brain`, BRAIN_DIR = `~/.local/share/tonypi/brain`, a local git repo, never pushed)
| File | What |
|---|---|
| `MEMORY.md` | <= 4 KB: Who I am, Owner, Body, Home, Lessons, Recent (<= 10 lines) |
| `goals.json` | goal ledger: id, title, why, origin owner/self, priority 1-5, state, success, next_step, notes (10), attempts, evidence |
| `journal/YYYY-MM-DD.md` | `- HH:MM [kind] text` (talk, task, goal, autonomy, learn, fall, code, note) |
| `inbox.md` | things to tell the owner next time |
| `autonomy.json` | wander_until, stop_at, paused_until, body_paused_until, run_now, tokens and sessions today |
| `curriculum.json` | skill ladder with prerequisites and measurable targets (docs/BODY_LEARNING.md) |
| `learning/` | `ledger.jsonl`, `body_model.json`, `library.json` (src/tonypi/learn) |
| `history.sqlite` | FTS5 index over conversations, journals, tasks and the ledger (`tony recall`) |
Other data: `~/.local/share/tonypi/live/` (conversation.jsonl, tasks.jsonl, state.json),
`~/.local/share/tonypi/jobs.jsonl` (every tonyd job), `~/.local/share/tonypi-phone/episodes/` (phone recordings).
Codex native memories stay off (opaque, noisy ASR input); the brain dir is the source of truth.

## Motion tools and learning
The everyday HTTP profile exposes exactly `move`, `posture`, `get_up`, `gesture`, `look`, `perceive`, `say`,
`stop`, `status`, `run_skill`, plus the Motion Lab's `lab_moves`, `lab_try`, `lab_save`, `lab_run` (2026-12-10).
Use `status` for available catalog names. The brain prefers library actions and validated composites; a move the
library lacks is designed as a lab move, simulated in MuJoCo and run only if the gate passes (docs/MOTION_LAB.md).
It never sends joint frames any other way.
`docs/MOTION_LAYER.md` defines the interface, evidence levels and later supervised acceptance.

Fine control requires an explicit owner request to learn/practice/calibrate and a separate stdio server with
`TONYPI_MCP_PROFILE=learning`. Do not configure that server into L or autonomy by default. A body goal alone does
not enable it. `docs/BODY_LEARNING.md` and the learning skills then govern trials, comparison and promotion.
Simulation/limits verification gates exact candidates before everyday use; hardware success stays separate.
Fall recovery/resume belongs in tonyd and cannot override a stop latch. No shell/socket bypass of hidden tools.

## Ops runbook
- Status: `systemctl status tonypi-voice tonypi-tonyd tonypi-mcp tonypi-phone`; `journalctl -u tonypi-voice -f`.
- What Tony did: `tony history --today`, `tony goal list`, `tony autonomy status`, `tail
  ~/.local/share/tonypi/live/tasks.jsonl`.
- Quiet please: `tony autonomy pause 120` (or say "pause your own work"). Body only: `tony autonomy body-pause 60`.
- Keep deliberately muted voice stopped during motion-layer deployment; prompt changes load when the owner next
  starts it. Restart the voice: `sudo systemctl restart tonypi-voice` (L is resumed; tasks are lost). From L itself only via
  `tony_restart_voice`.
- Offline: say "switch to local" (or `sudo systemctl start tonypi-agent`; it stops the voice). Back: "switch to live"
  (or `sudo systemctl start tonypi-voice`).
- Config: `~/.config/tonypi/codex-live/config.toml` = `provision/files/codex-live.config.toml`. Auth is shared from
  Hermes by `tools/share_chatgpt_login.py` (timer `tonypi-chatgpt-share`); Hermes stays installed only as the token
  refresher. Never `codex login/logout` there.
- Roll back a bad self-edit: `git log --oneline` (`live:`, `live-task:`, `auto:` commits), `git revert <sha>`, restart
  the service it touched. Memory edits: `git -C ~/.local/share/tonypi/brain log`.
- Robot tests from Claude Code: hold `flock /run/lock/tonypi-robot.lock` (the learning runner refuses; the autonomy
  scheduler starts no body session and ends a running one within a tick, ~15 s) and `tony autonomy pause` first.
