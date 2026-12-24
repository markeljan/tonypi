# Home: the desk camera and the home's devices

`docs/HOME.md` has the setup, Blink's limits, the requests, events and settings. This is for changing the code.

## Files
- `service.py` `tonypi-home`: the only process that opens cameras and talks to Homebridge; HTTP on 127.0.0.1:8771.
- `eye.py` one shared live view per camera: watches, sessions, the last minutes, clips, the daily limit.
- `hap.py` opens a stream as a HomeKit controller, `rtp.py` receives it (SRTP, H.264, AAC-ELD, Opus), `media.py`
  decodes.
- `moves.py` cuts out and scores finished moves; `judge.py` asks the vision model, also where he is and whether he may
  walk.
- `homebridge.py` Homebridge's REST API and live page; `scan.py` what is on the network.
- `tools.py` the agent's tools (`register(mcp)`); `desk.py` the client for other processes; `cli.py` the terminal.
- `album.py`, `album.html` his moves as a page of clips and pictures, which the lab's dashboard mounts at `/desk`;
  `film.py` the best of them as one MP4.
- `owner.py` setup, and the sign-ins only the owner types.

## Rules
- It only watches. No import of anything that can move Tony, and no reading of the desk picture in a control loop.
- One session per camera, opened only while somebody holds a watch, and never by itself unless `auto_watch` is on (off by
  default; owner, 2026-12-24: only when somebody asks). Never poll a camera, never add a retry without a
  growing pause, never sign in again from code: Blink limits and suspends accounts for that.
- Never pass on a picture that may be old as live. `still`, `age_s` and `no_verdict` exist for this.
- People live in that room. Once it is known where he is, a model sees only him and what is right around him
  (`media.reach`). Of a move that nobody asked to film only his part of the picture is kept, without sound, and nothing
  without a score or with somebody undressed (`moves.py`); what is written is about him alone. No picture of the home goes
  into Git.
- Never print, log, store or ask for passwords, account names or codes; they pass only through `owner.py`.
- Tests use `tests/home_fakes.py` (a HomeKit camera with real SRTP); they never touch the network.
