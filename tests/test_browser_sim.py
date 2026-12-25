"""The page of tools/browser_sim has its own copy of the gait, of his balance sensor and of the ankle that answers it: they
have to do exactly what motion/gait.py, lab/feel.py and motion/balance.py do."""

import importlib.util
import json
import math
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tonypi.lab import feel
from tonypi.lab import moves as lab_moves
from tonypi.lab.calibration import Calibration
from tonypi.lab.joints import JOINTS
from tonypi.lab.physics import SIDS
from tonypi.motion import gait, recovery

PAGE = Path(__file__).parents[1] / "tools" / "browser_sim"
ASKED = [{"forward": 50, "seconds": 3.0}, {"forward": -32, "seconds": 2.0}, {"side": 25, "seconds": 2.0}, {"seconds": 1.5},
         {"heading": 40.0}, {"heading": -40.0}, {"turn": 12.0}, {"turn": 12.0, "forward": 20.0}]
WALKS = """
({ numbers, played }) => played.map(([asked, senses]) => {
  const walk = new page.Walk(numbers, asked);
  return senses.map((s, i) => (i ? walk.step(s, numbers.FRAME_S) : walk.start(s)));
})"""
FEELS = """
({ numbers, up, wrong, samples }) => {
  const feel = new page.Feel(numbers, up, wrong);
  return samples.map(([acc, gyro]) => { feel.read(acc, gyro); return [...feel.up, ...feel.gyro, ...feel.bias, feel.heading]; });
}"""
BALANCES = """
({ numbers, frames, leg, senses, dt }) => {
  const he = new page.Balanced(numbers, frames, leg);
  return senses.map((s) => [he.step(s, dt), he.done]);
}"""
TOLD = "({ counts, poses }) => poses.map((pose) => page.whole(pose, counts))"
POSTURES = """
({ names, limits, seen }) => seen.map(([up, joints]) => Object.create(page.Tony.prototype, {
  senses: { value: { up, gyro: [0, 0, 0] } }, joints: { value: names.map((n) => joints[n]) },
  facts: { value: { recovery: limits } }, body: { value: { joints: names } } }).posture)"""

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def _build():
    spec = importlib.util.spec_from_file_location("browser_sim_build", PAGE / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _in_the_page(does: str, given: dict):
    """What a function of the page's code makes of `given`."""
    run = f"""(async () => {{ const page = await import(process.argv[1]), does = {does};
      console.log(JSON.stringify(does(JSON.parse(require("node:fs").readFileSync(0))))); }})()"""
    ran = subprocess.run(["node", "--input-type=commonjs", "-e", run, str(PAGE / "tony.js")], input=json.dumps(given),
                         text=True, capture_output=True, timeout=60)
    assert ran.returncode == 0, ran.stderr[-600:]
    return json.loads(ran.stdout)


def _senses(rng: random.Random, turn: float) -> list[dict]:
    """Seven seconds of somebody who sways, and turns by `turn` degrees in the first four."""
    out, sway = [], [(rng.uniform(1, 5), rng.uniform(2, 9), rng.uniform(0, 6)) for _ in range(2)]
    for i in range(round(7 / gait.FRAME_S)):
        t = i * gait.FRAME_S
        pitch, roll = (math.radians(a * math.sin(w * t + p)) * min(1.0, t) for a, w, p in sway)
        out.append({"up": [-math.cos(pitch) * math.cos(roll), math.sin(roll), math.sin(pitch)],
                    "gyro": [rng.gauss(0, 5) * min(1.0, t) for _ in range(3)],
                    "heading": (170 + turn * min(1.0, t / 4) + 180) % 360 - 180})
    return out


def test_the_page_steps_as_he_does():
    rng = random.Random(4)
    played = [(asked, _senses(rng, asked.get("heading", 20.0) + 1)) for asked in ASKED]
    there = _in_the_page(WALKS, {"numbers": _build().walking(), "played": played})
    for (asked, senses), poses in zip(played, there, strict=True):
        walk = gait.Walk(**asked)
        mine = [walk.start(senses[0])] + [walk.step(s, gait.FRAME_S) for s in senses[1:]]
        assert walk.done or "turn" in asked, asked
        for i, (here, page) in enumerate(zip(mine, poses, strict=True)):
            assert page == pytest.approx(here, abs=1e-6), f"{asked}, frame {i}"


@pytest.mark.parametrize("faces, tries", [
    (lambda t: 2.0 * min(t, 3), 0),  # a floor on which he does not get on
    (lambda t: min(30.0, 10 * t) - 9 * (4.5 < t < 7), 1),  # the pile turns him back while he puts his feet together
])
def test_the_page_ends_a_turn_as_he_does(faces, tries):
    times = [i * gait.FRAME_S for i in range(round(14 / gait.FRAME_S))]
    senses = [{"up": [-1.0, 0.0, 0.0], "gyro": [0.0, 0.0, 0.0], "heading": faces(t)} for t in times]
    walk = gait.Walk(heading=30)
    mine = [walk.start(senses[0])] + [walk.step(s, gait.FRAME_S) for s in senses[1:]]
    assert walk.done and gait.TURN_TRIES - walk._tries == tries
    there, = _in_the_page(WALKS, {"numbers": _build().walking(), "played": [({"heading": 30}, senses)]})
    for i, (here, page) in enumerate(zip(mine, there, strict=True)):
        assert page == pytest.approx(here, abs=1e-6), f"frame {i}"


def test_the_page_tells_his_servos_whole_counts():
    cal, rng = Calibration(), random.Random(2)
    poses = [[rng.uniform(-90, 90) for _ in SIDS] for _ in range(50)]
    counts = [[cal.to_deg(s, 0), cal.to_deg(s, 1) - cal.to_deg(s, 0)] for s in SIDS]
    for pose, page in zip(poses, _in_the_page(TOLD, {"counts": counts, "poses": poses}), strict=True):
        assert page == pytest.approx([cal.to_deg(s, cal.to_pulse(s, v)) for s, v in zip(SIDS, pose)], abs=1e-6)


def test_the_page_feels_as_he_does():
    """Standing still, swaying, jolts, a moment in the air, lying still: with a crooked sensor and wrong zero points."""
    rng, wrong = np.random.default_rng(7), np.random.default_rng(1)
    he = feel.Feeler(up := [0.05, -0.02, 0.998], np.random.default_rng(1))
    crooked, zero = wrong.normal(0, feel.CROOKED_DEG, 2), wrong.uniform(-1, 1, 3) * feel.ZERO_DPS
    samples, seen, rests = [], [], 0
    for i in range(620):
        t = i * feel.IMU_S
        sways, jolts, flies, lies = 1.2 < t < 4, 2.5 < t < 2.8, 3 < t < 3.1, t > 4
        lean = math.radians(20) * math.sin(4 * (t - 1.2)) if sways else 0.0
        way = np.array([0, 1, 0.02]) if lies else np.array([0.03, math.sin(lean), math.cos(lean)])
        acc = 9.81 * way / np.linalg.norm(way) + rng.normal(0, 0.05 if not jolts else 6, 3)
        gyro = np.array([-math.radians(80) * math.cos(4 * (t - 1.2)), 0.3, 0.5]) * sways + rng.normal(0, 0.003, 3)
        samples.append(((acc * (0.01 if flies else 1)).tolist(), gyro.tolist()))
    for acc, gyro in samples:
        he.read(np.array(acc), np.array(gyro))
        rests += he.gyro == (0.0, 0.0, 0.0)
        seen.append([*he.up, *he.gyro, *he.bias, he.heading])
    assert 100 < rests < 500
    there = _in_the_page(FEELS, {"numbers": _build().balancing()[0], "up": up, "samples": samples,
                                 "wrong": {"crooked": crooked.tolist(), "zero": zero.tolist()}})
    np.testing.assert_allclose(there, seen, atol=1e-7)


@pytest.mark.parametrize("name", ["kick_left", "pose_crane", "get_up_back"])  # on his right leg, his left leg, both
def test_the_page_balances_as_he_does(name):
    move = lab_moves.read_file(PAGE.parents[1] / "data" / "moves" / f"{name}.json")["move"]
    _, he = lab_moves.steering(lab_moves.compile_move(move, Calibration(), lab_moves.standing()))
    ms = np.diff([0, *he.ends]) * 1000
    senses = _senses(random.Random(5), 0) * 3
    there = _in_the_page(BALANCES, {"numbers": _build().balancing()[1], "leg": move["balance"], "dt": gait.FRAME_S,
                                    "senses": senses, "frames": [[float(t), pose] for t, pose in zip(ms, he.poses)]})
    moved, ankle = 0, f"{he.legs[0]}_ankle_pitch"
    for i, (sense, (page, done)) in enumerate(zip(senses, there, strict=True)):
        here = he.step(sense, gait.FRAME_S)
        moved = max(moved, abs(here[ankle] - he.pose()[ankle]))
        assert page == pytest.approx(here, abs=1e-6) and done == he.done, f"frame {i}"
        if done:
            break
    assert he.done and moved > 2


def test_the_page_tells_knees_and_seat_apart_as_he_does():
    """Every keyframe of the ways down and up again, leaning by anything from flat on his back to flat on his face."""
    build, names = _build(), [JOINTS[s].name for s in SIDS]
    rows = {name: build.for_the_page(PAGE.parents[1] / "data" / "moves" / f"{name}.json")
            for name in ("kneel", "sit_down", "lie_down", "bow", "get_up_kneeling", "get_up_sitting")}
    seen = [([-math.cos(math.radians(lean)), 0.02, math.sin(math.radians(lean))], dict(zip(names, pose)))
            for row in rows.values() for *_, pose in row["keys"] for lean in range(-90, 91, 10)]
    limits = {"upright_deg": recovery.UPRIGHT_DEG, "off_his_soles_deg": recovery.OFF_HIS_SOLES_DEG}
    there = _in_the_page(POSTURES, {"names": names, "limits": limits, "seen": seen})
    mine = [recovery.posture({"up": up, "joints": joints}) for up, joints in seen]
    lies = lambda how: how if how in ("standing", "kneeling", "sitting") else "lying"  # noqa: E731
    assert there == [lies(how) for how in mine]
    assert {"standing", "kneeling", "sitting", "lying"} == set(there)
    assert [row.get("to") for row in rows.values()] == ["kneeling", "sitting", "lying", None, "up", "up"]
