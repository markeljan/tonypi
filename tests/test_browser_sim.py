"""The page of tools/browser_sim has its own copy of the gait: it has to step exactly like motion/gait.py."""

import importlib.util
import json
import math
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from tonypi.motion import gait

PAGE = Path(__file__).parents[1] / "tools" / "browser_sim"
ASKED = [{"forward": 60, "seconds": 3.0}, {"forward": -45, "seconds": 2.0}, {"side": 25, "seconds": 2.0}, {"seconds": 1.5},
         {"heading": 40.0}, {"turn": 12.0, "forward": 20.0}]
PLAY = """
const { Walk } = await import(process.argv[1]);
const { numbers, played } = JSON.parse(require("node:fs").readFileSync(0));
console.log(JSON.stringify(played.map(([asked, senses]) => {
  const walk = new Walk(numbers, asked);
  return senses.map((s, i) => (i ? walk.step(s, numbers.FRAME_S) : walk.start(s)));
})));
"""


def _build():
    spec = importlib.util.spec_from_file_location("browser_sim_build", PAGE / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _senses(rng: random.Random, turn: float) -> list[dict]:
    """Six seconds of somebody who sways, and turns by `turn` degrees in the first four."""
    out, sway = [], [(rng.uniform(1, 5), rng.uniform(2, 9), rng.uniform(0, 6)) for _ in range(2)]
    for i in range(round(6 / gait.FRAME_S)):
        t = i * gait.FRAME_S
        pitch, roll = (math.radians(a * math.sin(w * t + p)) * min(1.0, t) for a, w, p in sway)
        out.append({"up": [-math.cos(pitch) * math.cos(roll), math.sin(roll), math.sin(pitch)],
                    "gyro": [rng.gauss(0, 5) * min(1.0, t) for _ in range(3)],
                    "heading": (170 + turn * min(1.0, t / 4) + 180) % 360 - 180})
    return out


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_page_steps_as_he_does():
    rng = random.Random(4)
    played = [(asked, _senses(rng, asked.get("heading", 20.0) + 1)) for asked in ASKED]
    ran = subprocess.run(["node", "--input-type=commonjs", "-e", f"(async () => {{{PLAY}}})()", str(PAGE / "tony.js")], text=True,
                         input=json.dumps({"numbers": _build().walking(), "played": played}), capture_output=True, timeout=60)
    assert ran.returncode == 0, ran.stderr[-600:]
    for (asked, senses), poses in zip(played, json.loads(ran.stdout)):
        walk = gait.Walk(**asked)
        mine = [walk.start(senses[0])] + [walk.step(s, gait.FRAME_S) for s in senses[1:]]
        assert walk.done or "turn" in asked, asked
        for i, (here, there) in enumerate(zip(mine, poses, strict=True)):
            assert there == pytest.approx(here, abs=1e-6), f"{asked}, frame {i}"
