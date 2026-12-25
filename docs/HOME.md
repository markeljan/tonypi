# Home: Tony sees himself from the desk and uses the devices of the house

Homebridge runs on the Pi and knows the home's devices, the Blink camera on the desk among them. `tonypi-home`
(`src/tonypi/home/`, `tonypi-home.service`) opens that camera while Tony moves or somebody looks, shares the picture
with every other process, scores each move from outside, and gives the agent tools to find, set up, read and switch
devices. It only watches: nothing here can move Tony, and its picture comes through a cloud and stops for seconds at
times, so it never belongs in a control loop.

```
Blink camera -> Blink's cloud -> Homebridge (Blink plugin) -> tonypi-home -> Eye("desk")       live picture, shared memory
                                                                         -> eval.desk         every finished move, scored
lights, plugs, sensors ... <--> Homebridge (their plugins) <-----------> -> home.changed      every change of a device
                                                                         -> see_myself, home_* the agent's tools
```

## Setting it up

1. On the Pi: `sudo /home/pi/tonypi/provision/homebridge.sh` (part of `provision.sh`; safe to repeat). It installs
   Homebridge from its own Debian repository, makes an account for Tony, installs the Blink plugin and starts
   `tonypi-home`. The service runs from the checkout whose script was run last, so a branch can be tried in its own.
2. The owner signs in to Blink, once: `ssh -t pi@tonypi.local tonypi-home blink`. It asks for the email, the password
   and the code that Blink sends, lets the owner pick the camera that looks at Tony, and tries it. Nobody else types
   these, and no agent ever asks for them. A sign-in that is stopped or fails leaves everything as it was, and a new
   window ends one that is still open elsewhere.
3. Optional: `ssh -t pi@tonypi.local tonypi-home page` gives the owner a login for Homebridge's page,
   http://tonypi.local:8581, where the home can also be added to Apple's Home app.

The camera should be one on USB power (Blink Mini), stand still, and show the whole of Tony with some floor around him:
without his feet and the floor nobody can say where he may walk, and of a move only what the picture shows is judged.
For sound, Audio Streaming must be on in the Blink app (the camera's settings, Privacy).

## What Blink allows

- There is no local stream: everything goes through Blink's cloud. It arrives 0.2 to 0.4 s late, but where the camera's
  Wi-Fi is weak it often stops for a second or two and then catches up, and a few seconds at a time never arrive.
- A live view ends after 5 minutes ([Blink](https://support.blinkforhome.com/en_US/extended-live-view)); it is opened
  again by itself, with a gap of about 7 s.
- One viewer at a time. While the owner watches in the Blink app, Tony may get no picture, and the other way round.
- On batteries live view is precious: Blink's "two years" include 98 minutes of it in all
  ([product page](https://manuals.plus/asin/B086DL32R3)). The daily limit is therefore 10 minutes for a camera on
  batteries and 120 for one on USB power (`daily_minutes`).
- [Blink's terms](https://blinkforhome.com/terms-of-service) forbid other programs, and accounts have been limited
  for too much polling and too many sign-ins. So the camera opens only when needed, and nothing repeats a sign-in.
- Some cameras get a relay that only Blink's app can play
  ([blinkpy #1375](https://github.com/fronzbot/blinkpy/issues/1375)). Then the plugin sends its last still picture as if
  it were live; `tonypi-home` notices, says so, and does not pass it on.

## Looking

| From | How |
|---|---|
| The agent | `see_myself()` now, `see_myself(seconds=8)` the last seconds as one sheet of pictures, `see_myself(job=12)` how that move looked, `see_myself(where=True)` whether he may walk |
| Python, any process | `from tonypi.home import desk`: `with desk.watching("why"): ...`, `desk.get("picture").data`, `desk.verdict(job)`, `desk.where()` |
| Python, every picture | `Eye("desk").latest(None)` (`tonypi.core.feed`); `frame.t` is when it was taken, with the delay taken off |
| A browser, a dashboard | `http://127.0.0.1:8771/stream` (MJPEG), `/picture`, `/clip?last=8`, `/sheet?last=8`, `/sound?last=5` |
| A terminal | `tonypi-home status`, `tonypi-home picture > now.jpg`, `tonypi-home where`, `tonypi-home check`, `tonypi-home film > night.mp4` (his best moves as one film) |

A look opens the camera (some seconds, at most half a minute) and it stays open for 30 s; `watching` keeps it open for
the length of its block. It does not open by itself: people live in that room. With `auto_watch` true in the settings it
does, while Tony moves and when a conversation with him begins, until 60 % of the day's minutes are used up; the rest is
for who asks. The last 4 minutes stay in memory, still encoded, so a move can be cut out afterwards.

## Judging moves

For every `moved` event while the camera is live, `tonypi-home` cuts the move out, puts 12 moments on one sheet, cut out
around him whoever else moves in the room, and asks a vision model (`tonypi.mind.models`, job "judge") whether he did it.
The judge also says where he stands (`him`), so that the next move is cut out as closely. The result is
published as `eval.desk`, with a sentence that his memory keeps, and stored with its sheet, its MP4 and a photo of the
move's height in `~/.local/share/tonypi/home/moves` (the last 300). The lab's dashboard shows them all as a page, `/desk`,
among the pictures and videos that he took when somebody asked him to (`~/.local/share/tonypi/pictures`):

```json
{"job": 12, "move": "wave", "visible": true, "did_it": "yes", "score": 88, "fell": false, "seen": "...", "fix": "...",
 "people": "nobody", "missed_s": 0.0, "sheet": "...jpg", "photo": "...jpg", "clip": "...mp4"}
```

People live in that room, and nobody asks them before he moves. So the judge sees only him, with what moves together with
him and a foot's length of the floor around that: never more than his size and a half to each side and above his feet
(`media.reach`). It gets the whole view only while nobody knows where he is in it (at first, after somebody carried him,
after steps that the camera did not see) and for a film. And only his part of the picture is kept (where he was before and
after the move, and what moved within his reach), without sound. Of a move without a score, and of one with somebody
undressed in what the judge saw, only the words are kept, and the judge writes about him alone: `people` says nobody,
somebody, a face or undressed. A video of him that somebody asked for (`watch` with why = "a film") keeps the whole view
with its sound, and `box` says where he is in it. `tonypi-home film` puts the best moves into one silent film, none
that shows a face. Moves from before 2026-12-23 have no `people`; their pictures show the whole room, so only their words
are handed out.

There is no score (`null`) when he is not in the picture, when what matters is not to be seen, or when more than half of
the move never arrived; `no_verdict` says why. `missed_s` says how much did not arrive, and the judge is told when. Sound
that never arrived is silence in clips, so everything after it stays in time.

A picture is 0.1 to 0.3 s old when it arrives (22 moves in 5 views, compared with the clock of his body; once 1.1 s, in a
view full of holes), so 0.2 s are taken off everywhere (`EyeConfig.lag_s`). Another camera may need another number.

From the picture after the move the judge also says whether all of him is in it (`whole`) and where his feet are (`place`:
on his place, at its edge, off it).

## Where he may walk

To somebody who calls him he walks by his own eyes: he looks at the floor in front of him (docs/MOVES.md, "Coming, and
going back"). This camera decides where he cannot see that himself, and for tests from outside (`tools/try_moves.py
--watch`): then he may walk only where it sees him, on his place, `place` in the settings ("the carpet"). `desk.where()`
(or `tonypi-home where`) takes one picture and lets a model say where he is, for his next step:

```json
{"may_walk": true, "why_not": "", "may_go": ["left"], "into_view": [], "aim": "", "place": "on", "feet": true,
 "whole": true, "free_cm": {"forward": 1, "right": 22, "back": 46, "left": 55}, "pose": "standing", "faces": "near",
 "room": {"forward": "none", "right": "cable", "back": "cable", "left": "plenty"}, "cables": "free",
 "somebody": "nobody", "box": [354, 468, 536, 988], "seen": "...", "reckoned": false, "age_s": 9.4}
```

`may_walk` is about him (on his place, his feet and the floor under them in the picture, standing, his cables loose,
nobody within reach; a head that is cut off is no reason against it), `may_go` about the ways: a step only where it says
so, and a turn on the spot only when it says "turn" (no cable near his feet). `free_cm` is how far the free floor goes
on in his own directions, whichever way he is turned, and `room` the same in a word: none, little (less than the five
steps he takes at once need), plenty (35 cm and more), unclear, or `cable` where one lies beside his feet. `into_view`
are the free ways that bring him back into the picture when its edge cuts him off: then one or two steps that way, and
another look. It never steers him while he walks. `aim` is how the camera would have to look to show all of him
("lower", "further to its left", "from further away"), reckoned from where the edge cuts him off, because a model that
is asked for it can say it the wrong way round.

When a look shows his feet no more, though the one before did, the camera was knocked round or he was put down elsewhere.
Then he says so, once (`warn`, kind `desk camera`). He does not ask for it again: how the camera stands is up to the people
who live there, and he makes do with what it shows.

A look, too, shows no more of the room than it has to: the floor around him and nothing above his head (1.2 times his size
above his feet), so hardly ever a face. That is two thirds of the picture when he is 50 to 80 cm from the camera and less
than a third at a metre; right in front of it he fills the picture himself, and nothing can be left out. No floor that
counts gets lost. Only when he is not there does the model get the whole view.

A look takes about 20 seconds, nearly all of it thinking (`claude-opus-5-6`, low effort; medium was no better at this), and
up to 20 more while the camera opens: far too long to wait for before every few steps.
With `auto_watch` the service therefore looks by itself when somebody begins to talk to him, and again when he has gone
somewhere while he is talked to or was asked about it: not once 60 % of the day's minutes are used up, and not when his
cable setting (`tether`) is off, because then he may walk where nobody sees him. Without it the first walk waits for a
look. And a look stays good while he goes on: what he walked and turned since then, as his body feels it (`went_cm`
and `turn_deg` of its `moved` event), is taken off, with something for the doubt, and what the look did not measure
becomes "unclear" (`judge.carried`; `reckoned` is true then). It ends when he falls, sits or lies down, or somebody
takes him up. In a thousand made-up rooms, with steps that come out a little different each time, a "plenty" reckoned
like that was wrong in 2.7 of 100 cases, one straight from a look with perfect eyes in 1.6.

- `desk.where()` always looks anew.
- `desk.where(max_age_s=300)` answers at once when the last look is not older than that, else it looks.
- `desk.where(wait_s=0, max_age_s=300)` never waits: `HomeError` "no_picture" when there is no such look.

A "yes" from an earlier look is enough to walk; before believing a "no", look anew.

How good a model is at this shows `tools/where_eval.py`: it draws rooms in the simulator, of which every distance is
known, asks about them and counts what matters, above all how often "plenty" is said where there is not. One run costs 24
questions of the owner's plan. The first three rows are rooms 24 to 47 with the whole view (`--first 24 --whole`), the
others rooms from 0 on as a look shows them now; with the whole view rooms 0 to 23 gave 22 right and 24, 3.

| 24 rooms, 2026-12-23 | which way he faces | "plenty", of these wrong | enough floor (40 cm) called plenty | one look |
|---|---|---|---|---|
| `claude-opus-5-6` low | 22 right | 23, 3 | 13 of 18 | 18 s |
| `claude-opus-5-6` medium | 22 right | 22, 3 | 13 of 18 | 22 s |
| `claude-sonnet-5-6` low | 18 right | 35, 15 | 12 of 18 | 15 s |
| `claude-opus-5-6` low, 2026-12-24 | 23 right | 27, 3 | 22 of 24 | 17 s |
| the same, 14 rooms, only his legs in the picture, 2026-12-25 | 12 right | 17, 0 | 13 of 20 | 16 s |

In the three wrong ones of the last row but one something stood right behind him, seen from the camera, and he hid a part of
it. Two of them the model gave to one way only, though they reached into the next, and one it took for further away. (He
would not have walked: his cables were tight there, or he stood at the edge.)

So a head that is cut off does not lead him astray: where the picture ends above his legs (`--cut head`), both wrong ways he
faces were the next one, 45 degrees off, and no "plenty" was wrong. With his feet cut off (`--cut feet`, 4 rooms) the look
saw that each time, and he might walk in none.

## Devices

Tools: `home_devices`, `home_set`, `home_camera`, `home_scan`, `home_setup`. To add a device: `home_scan` (what is on the
network), `home_setup("search", "philips hue")`, `install`, `settings`, `configure`, `restart`. Each new plugin runs in its
own process, so one that crashes takes nothing else down. Every change of a device is published as `home.changed`
`{device, kind, what, value, was}`.

Limits that do not depend on a prompt:
- Only plugins that Homebridge has verified are installed; others need the owner.
- Passwords, account names and codes are refused: the owner types them in Homebridge's page.
- Locks, doors, garage doors and alarms are refused until the owner lists them under `allow`.
- Homebridge's plugins cannot open Tony's serial port, cameras, microphone or GPIO
  (`provision/files/homebridge-tonypi.conf`).

## Settings: `~/.config/tonypi/home.json` (chmod 600)

`desk_camera` (its name), `daily_minutes`, `auto_watch` (false), `place` (where Tony may walk), `allow` (devices the agent
may switch although they are guarded), and `homebridge` (Tony's login, written by the setup). Changes count at once.

## When there is no picture

`tonypi-home status` says why in `problem`. `tonypi-home log` shows the end of Homebridge's log, `journalctl -u tonypi-home`
the sessions with their length, pictures and losses.

| It says | Do |
|---|---|
| Blink is not signed in | The owner signs in: `ssh -t pi@tonypi.local tonypi-home blink` |
| Homebridge has no camera yet | Blink refused the sign-in or has no camera: `tonypi-home log` says which |
| an old still picture instead of live video | The cloud gave no live view it can play: offline, battery empty, in use in the app, or the unsupported relay |
| today's ... minutes are used up | It starts again tomorrow; `daily_minutes` changes it |
| no sound arrived | Audio Streaming is off in the Blink app |

## Checked so far

On Tony with the real camera, a Blink Mini (`owl`) on USB power (2026-12-22): first picture after 15.6 s, then 71 s of
1920x1080 at 23 pictures/s with 0 packets lost, 193 kbit/s, sound at 24 kHz.

With Homebridge 2.6 and a stand-in camera that is 3.2 s late and hangs up after 35 s (2026-12-22): first picture after
7.5 s, 0 of 2,000 packets lost, reopened by itself with a gap of 11 s, a clip in 0.2 s, device changes within 0.3 s.

Its sound is 0.2 to 0.4 s late (compared twice with Tony's own microphone). A view ended after 301 s, and the next one
showed its first picture 7 s later. In 50 s the picture came late 17 times by 0.4 to 2 s and caught up again; once 3.5 s
of picture and 2.6 s of sound never arrived. The stream's own clock stays true through all of that.

The first real scores (2026-12-22 and 23): 77 to 90 for six poses and gestures that his body finished without a fall, 5
each for two turns whose clips show him falling. Two of the first six moves were lost in holes of the picture. Four that
were outside it got 0 then; now they have no score. `where` found his feet cut off when they were.

With the view open the service takes about a tenth of one of the Pi's four cores (2026-12-23).

Tests: `uv run pytest -q tests/test_home_*.py` (no network, no robot, no Homebridge).
