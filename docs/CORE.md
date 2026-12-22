# The core: senses, body and imagination with as little as possible in between

`src/tonypi/core/` is what every part of Tony plugs into. No broker, no server, no model: a few hundred lines.

| Module | What it gives you | Cost |
|---|---|---|
| `core.feed` `BodyFeed` | Every 100 Hz body sample (tilt, gyro, heading, all joints, temperatures, battery, what he is doing) from shared memory | ~5 us per read |
| `core.feed` `Eye("head")`, `Eye("desk")` | The newest camera frame of any eye, with its capture time | ~0.1 ms per 640x480 frame |
| `core.bus` | Events between processes: `publish(topic, data)`, `subscribe(prefix)` | ~50 us per event |
| `core.client` `BodyClient` | Act, stop, look, a one-line description of the body for a model, and ready function definitions for a live voice model | ~1 ms to the first servo |

```python
from tonypi.core import bus
from tonypi.core.feed import BodyFeed, Eye, EyeWriter

s = BodyFeed().latest()                       # s.tilt, s.joints, s.busy, s.held, s.mode, s.idle_s ...
frame = Eye("head").latest()                  # frame.bgr, frame.t, frame.meta, frame.jpeg()
bus.publish("heard", {"text": "hi"}, src="voice")
for ev in bus.subscribe("felt", "moved"):     # ev.topic, ev.data, ev.t, ev.src
    ...
```

Everything lives in `/run/tonypi` (RAM). `TONYPI_RUN_DIR` moves it, so a simulated Tony (`tonyd --sim`) and the tests
never meet the real one.

## Events

A topic is dot-separated words; subscribing to `felt` also gets `felt.lifted`. Data is a small JSON object.

| Topic | From | Data |
|---|---|---|
| `felt.lifted`, `felt.tilted`, `felt.turned`, `felt.limb_moved`, `felt.set_down` | tonyd | `text` (a sentence), `parts`, `detail` |
| `moved` | tonyd | A finished move: `move`, `job`, `count`, `result` (done, failed, cancelled), `t_start`, `t_end`, `max_tilt_deg`, `yaw_deg`, `error` |
| `falling`, `fell`, `recovered` | tonyd | `tilt_deg`, `job`, `move`, `tries` |
| `stopped` | tonyd | `latched`, `ms` (request to servo stop) |
| `mode` | tonyd | `mode` (active, awake, resting), `idle_s` |
| `warn` | tonyd | `text`, `kind` (battery, heat, camera, neck) |
| `skill_saved`, `dreamed` | the lab | A new move that passed, or a summary of a daydream |
| `heard`, `said`, `seen` | voice, mind | What he heard, said and saw |
| `home.*`, `seen.*`, `eval.desk` | home | Devices, the desk camera, and its score of a finished job (by `job` id) |

`bus.recent("moved", n=5)` returns events from before you subscribed.
