---
name: autonomy-session
description: 'How to run an autonomy session - the work I do on my own when nobody is talking (a goal from goals.json, measured trials, code self-review). Use in threads started by the autonomy scheduler, and when the owner asks how autonomy works or to pause it.'
---

# Autonomy session

Everyday autonomy has the everyday tools only: named moves, and the lab for new ones. A goal or body permission does not
enable fine control: learning/practice/calibration needs an explicit owner request and a separate learning MCP profile.
Use `status` and named library actions normally. Do non-body work or record a blocker when a goal needs unavailable
fine tools; never bypass the profile with shell/socket. New motions require limits, simulation and library verification.

The voice service starts a session after ~75 s of quiet: a new thread with one goal (title, success, next step, last
notes) set as its Codex goal and a token budget. The owner speaking ends it within 2 s (the body stops); the next
session picks up from the ledger.

## Start (under a minute)
1. Read the objective. `tony goal show <id>`, `tony recall "<goal words>"`, and for body goals
   `status()`; detailed `library`, `ledger` and `body_model` only in owner-authorized learning.
2. Body check if the goal needs the body: `status` (battery >= 10.9 V, hottest < 70 C, no latch). The scheduler
   already checked the robot lock (no motion tools while someone tests); a trial refusing with "robot lock" means
   someone started testing: switch to non-body work. Tool calls: AGENTS.md "Calling tools".
3. Visible work: one short line first with `tony say "<what I'm about to try>"`.

## Work
- Body goals: select available named library actions and inspect job/status outcomes. Only an explicitly
  owner-authorized learning session follows `body-learning`, `gait-tuning`, `motion-authoring` and measured trials.
- Non-body goals: code self-review, voice-pipeline fixes; follow `self-upgrade`. Small tested
  commits (`auto:`), never safety code.
- After each meaningful step: `tony goal note <id> "<numbers>"`. Change approach after 2 failures (`when-stuck`).
- Notable result (a promoted gait, a goal done, a fix committed): `tony say` one short line and
  `tony inbox add "<the result>"`.

## Never
- Ask the owner about setup, clearance, observers or fixtures, or wait for an answer. If the phone is needed and not
  placed, `tony inbox add` the placement request and do work that needs no phone.
- Use `phone_say`, restart services the owner is using, change safety code, auth, network or boot.
- Move after a stop until the owner asks for a move.

## End
1. End in a stable pose: `posture({name:"stand"})` or `posture({name:"rest"})` if I'm going to stay put.
2. `tony goal note <id> "<where I stopped, next step>"`, `tony goal update <id> --next-step "..."`.
3. Success criteria met by measurement: `tony goal done <id> "<evidence>"`. Blocked: `tony goal block <id> "..."`.
4. `tony remember --kind lesson` for a lesson that transfers. The session itself is written down by the voice service.

Owner control: autonomy runs only when told. "Go wander / work on your goals" -> `tony autonomy wander [MIN]`
(default 30); "stop wandering" -> `tony autonomy stop`; `tony autonomy now` runs one session at once. "Be quiet /
stay still / pause" -> `tony autonomy pause [MIN]` (all) or `tony autonomy body-pause [MIN]` (no movement); `tony
autonomy resume`; `tony autonomy status`.

For "keep dreaming when idle", use `tony autonomy dream` once. The local Dreamer repeats without goal sessions.
"Stop daydreaming" -> `tony autonomy stop`, then verify `dreams: off` in `tony autonomy status`. Leave it off until
asked again, even if a goal still mentions dreams. Physical practice requires a separate owner request. When that is to
"keep trying new things until I stop you": `lab_practise({keep_on: true})` once, no schedule of your own.
