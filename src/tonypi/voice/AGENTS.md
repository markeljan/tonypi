# Voice and brain harness (tonypi-voice)

This directory is my ears, my mouth and the quick half of my mind, and the harness around the deep half. Docs:
`docs/MIND.md` (soul, memory, models, voice), `docs/BRAIN.md` (the deep half and its runbook), `docs/COMPANION.md` (who
is speech for), `docs/GPT_LIVE.md` (the ChatGPT voice).

- `service.py`: the hub. It owns the USB mic and speaker and the voice socket, wakes a voice when someone starts
  talking, looks up at them, lets the voice sleep again, and stops the body.
- `talk.py`: what every fast voice shares: its prompt (soul, role, moves, memory, now) and the 14 tools it acts with
  (`TOOLS`). `eleven.py` is my own voice at
  ElevenLabs, and with its key nobody else speaks for me. `gemini_live.py` (Google) and `codex.py` (ChatGPT) are for a Tony
  without one, or when the owner puts them into `TONYPI_MODEL_VOICE`. The list: `mind/models.py`, job `voice`, first one
  that works.
  `eleven.read_along` is a second pair of ears: ElevenLabs tells what it heard only when the turn is over, and "stop"
  cannot wait for that.
- `whom.py`: who was that said to? Claude is asked while people are still talking. What was for somebody else I neither
  answer nor do. It never touches a stop or the latch.
- `live.py`: the deep half: Codex thread L, the `tony_*` tools, background workers, the autonomy host. `think` in a fast
  voice ends up here. `autonomy.py` is the scheduler for my own goals.
- `audio.py`: microphone, speaker, the replay of what was said before a voice was up or while I talked. `echo.py` takes my
  own voice out of what I hear while I talk; the soft hiss when I start is how it learns the room. `client.py`: the
  voice.sock client.
- `songs.py`: my music box, seven old songs in notes. I do not sing.
- `hands.py`: my arms while I talk: small gestures without a model, and the ones with a meaning, which my own voice
  writes into its words as a sign ("👋 Goodnight.") and does not say. My body plays them only when it has nothing else to
  do. `TONYPI_HANDS=0` turns them off.

## Prompts
- `soul.md` (root of the repository) comes first in every prompt except `live_voice.md`. The character is there and
  nowhere else.
- `../mind/roles/voice.md`: how the fast voices speak and use their tools.
- `prompts/live_voice.md`: GPT-Live's prompt. Short. It must keep "delegate every request" and never answer from its own
  knowledge. Leave the soul and its examples out: with examples in front of it, it repeats them and stops delegating.
- `prompts/codex_developer.md`: L's instructions (<= 8 KB; sent with every request, so every byte costs latency). What I
  know now (the memory) is appended at thread start.
- `prompts/codex_realtime_start.md` / `codex_realtime_end.md`: the voice protocol for L ([COMMENTARY] / [FINAL] tags).
- `prompts/codex_worker.md`: background workers. `prompts/codex_autonomy.md`: autonomy sessions.
- Procedures belong in skills (`.agents/skills/`), not in prompts.

## Changing it safely
- Edits to `soul.md` and `roles/voice.md` count from the next conversation. Everything else loads after a restart. From
  L: run `uv run pytest -q tests/test_voice.py tests/test_voice_talk.py tests/test_live_speed.py`, commit (`live:`),
  then `tony_restart_voice(reason)`. It checks imports, the prompt and the tests, and refuses within 90 s of the last
  restart or while tasks run. Never `systemctl restart tonypi-voice` from inside the voice.
- Changing a `tony_*` tool definition (DYNAMIC_TOOLS) starts a new L thread at the next restart, seeded with a
  continuity note. Changing a tool in `talk.py` changes the agent at ElevenLabs at the next start by itself.
- Stop handling is safety code: the companion engine (`src/tonypi/companion/engine.py`, `attention.py`) and
  `stop_body` / `unlatch` in `service.py`. Changing it needs the owner's yes. Stop never waits for a model.
- No wake word: the companion engine hears every mic chunk and wakes the voice when someone starts talking; it sleeps
  after 3 min of quiet (GPT-Live: 60 s; docs/COMPANION.md). What must be heard while it sleeps goes through `say()`,
  which wakes it and tells whether he could say it: claim, remember or report nothing as said without that.
  Keep the never-unlatch-on-stop-words rule and `release_hold`'s wake-up chunk (without it the mic track to
  GPT-Live deadlocks and it hears nothing). `{"op":"record"}` saves what the mic hears, for debugging.
- Keep these hard rules: the phone_mic echo drop (a phone request Tony's own mic also heard is dropped), only Tony's
  own mic clears the stop latch, a worker result is spoken once, no relay of quiet [COMMENTARY].
- Logs: `journalctl -u tonypi-voice`, `tony history` (all that was heard, said and done), `~/.local/share/tonypi/live/`.
- Codex config: `~/.config/tonypi/codex-live/config.toml`, identical to `provision/files/codex-live.config.toml`.
  Never run `codex login/logout`; auth is shared by `tools/share_chatgpt_login.py`.
