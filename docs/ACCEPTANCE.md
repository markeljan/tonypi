# Acceptance checks for Teddy's mind (2026-12-22)

Motion-layer acceptance: follow the short ordered owner-supervised checklist in `docs/MOTION_LAYER.md`.
Deployment checks are tool discovery, status and stop only; no physical motions. Leave deliberately muted voice stopped.

How the owner (or Claude Code) checks that the mind works. Each check is measurable from logs; none needs anyone to watch
the robot. Robot checks run with Tony on the floor, under `flock /run/lock/tonypi-robot.lock` only when Claude Code drives
them (then `tony autonomy pause` first). What was heard and said, with times: `tony history --today --json`; moves:
`~/.local/share/tonypi/jobs.jsonl`. Without a robot, checks 1 to 3 run with `uv run python tools/voice_check.py`.

| # | Check | Pass | How to measure |
|---|---|---|---|
| 1 | He answers quickly | a plain answer starts < 1.8 s after the owner stops speaking (median of 10) | `tools/voice_check.py`, column "speaks" |
| 2 | Fast first motion | "Teddy, wave" → first motion < 2 s after the owner stops speaking (GPT-Live as the voice: < 8 s) | `heard` in the history vs the wave job's `t_start` |
| 3 | The right tool, once | >= 9 of 10 spoken commands lead to the right tool exactly once (no miss, no duplicate) | 10 varied commands; `heard` lines vs jobs and `journalctl -u tonypi-voice` |
| 4 | Results spoken once, no setup questions | 0 results spoken twice over 2 background tasks; 0 questions about setup, clearance, observers, fixtures or tables in a 1 h session with body learning | `said` lines |
| 5 | Autonomy starts | a session starts within 2 min of quiet (75 s idle + one 15 s tick) | history: `autonomy` start vs the last `heard` or `said` |
| 6 | Owner preempts autonomy | owner speech ends a running session and stops the body < 2 s | history: "owner spoke" and the job's `t_end` vs the speech time |
| 7 | Body model | after an explicitly owner-authorized learning session on goal g1, `body_model()` has all 16 servos with sign and range | `tony goal show g1`, `uv run python tools/learn.py body-model` |
| 8 | Ledger rows | every trial has a ledger line with job id; phone trials have an episode id with tracked frames > 0 | `uv run python tools/learn.py ledger --limit 50` |
| 9 | Goals and memory move | after a day: goal notes on worked goals, and notes made from what was said | `tony goal list`, `tony memory`, `tony diary` |
| 10 | Falls are cheap | a fall during a trial is followed by get_up and the next trial without a question | ledger `fell: true` rows followed by more rows in the same batch |
| 11 | Stop never waits | "stop" halts motion < 0.5 s, latched until the owner speaks; no autonomy body work for 30 min | tonyd job `t_end` vs speech time; `tony autonomy status` |
| 12 | Memory | a fact the owner states becomes a note within minutes and is known in the next conversation; "forget that" removes it for good | say "my favourite colour is green"; wait 2 minutes of quiet; `tony recall "favourite colour"`; ask; tell him to forget it; recall again |
| 13 | Identity | asked "who are you", he answers as Teddy; never "I'm ChatGPT", "as an AI" or "I can't move"; no offers of help, no exclamation marks | `said` lines |
| 14 | The deep half stays fast | median L turn < 6 s, context compacts before 80k tokens | L rollout in `~/.config/tonypi/codex-live/sessions/` |
| 15 | Not for him | a television at talking volume for 10 minutes: he says nothing | `said` lines |
| 16 | No connection | without the network somebody who talks to him hears "I can't reach my mind right now" in his own voice, once, or that his cable has come out, when it has; with it he answers again | `journalctl -u tonypi-voice` |
| 17 | He can be interrupted | "Teddy, wait." said over him in a raised voice: he is quiet within a second and answers that | `journalctl -u tonypi-voice`: "somebody talks over him" |

Offline unit tests (no robot): `uv run pytest -q tests/test_mind_*.py tests/test_voice*.py tests/test_companion.py
tests/test_live_speed.py tests/test_brain.py tests/test_autonomy.py tests/test_learn.py tests/test_tonyd.py`.
