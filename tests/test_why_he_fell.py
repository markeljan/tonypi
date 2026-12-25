"""tools/why_he_fell.py: a recording of a move, and the simulated Tonys that explain it."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from tonypi.core.feed import BODY_DTYPE, UNKNOWN
from tonypi.lab import worlds
from tonypi.lab.calibration import Calibration
from tonypi.lab.moves import standing
from tonypi.lab.physics import SIDS, Physics, Program, Trace
from tonypi.lab.sim import controller, model_path, radians
from tonypi.motion import gait

from test_lab import needs_model

TOOL = Path(__file__).parents[1] / "tools" / "why_he_fell.py"
spec = importlib.util.spec_from_file_location("why_he_fell", TOOL)
why = importlib.util.module_from_spec(spec)
spec.loader.exec_module(why)
ROCK_DEG = 7.0


def recording(p: Physics, path, walk: str = "", count: int = 2, **facts) -> Trace:
    """What the lab would keep of him in a world like this, 100 samples a second: he rocks on his ankles, or walks."""
    cal, here = Calibration(), worlds.variant(({k: t for k, (t, _) in worlds.FIELDS.items()} | facts).values())
    counts = lambda q: np.array([cal.to_pulse(s, d) for s, d in zip(SIDS, np.degrees(q))])  # noqa: E731
    stand, model = radians(standing()), p.variant(here)
    start, frames = p.settle(stand, [here], [model]), []
    if walk:
        trace = p.steer(start, [controller(gait.MOVES[walk](count), cal)], [here], [model], gait.FRAME_S, settle_s=1.2)
    else:
        rock = [stand + np.radians(deg) * np.isin(SIDS, (2, 10)) for deg in (-ROCK_DEG, ROCK_DEG, 0)]
        frames = list(zip((500, 800, 500), rock))
        program = Program(np.round(np.cumsum([ms for ms, _ in frames]) / 1000 / p.dt).astype(int), np.array(rock))
        trace = p.run(start, [program], [here], [model], settle_s=1.2)
    at = np.round(np.arange(0, trace.tilt.shape[1] - 1, 0.01 / p.dt)).astype(int)
    rows = np.zeros(len(at) + 20, BODY_DTYPE)
    rows["mono"] = 100 + 0.01 * (np.arange(len(rows)) - 20)
    rows["up"][20:], rows["tilt"][20:], rows["heading"][20:] = trace.up[0, at], trace.tilt[0, at], trace.yaw()[0, at]
    rows["joints"][20:], rows["battery_mv"] = [counts(q) for q in trace.joints[0, at]], 12000
    for name in ("up", "tilt", "joints"):
        rows[name][:20] = rows[name][20]
    program = trace.programs[0]
    rows["goals"] = UNKNOWN
    if walk:  # he steers it himself: only what he told his servos is known
        frame = np.minimum(np.searchsorted(program.ends, at, "right"), len(program.ends) - 1)
        rows["goals"][20:] = [counts(q) for q in program.goals[frame]]
        rows["goals"][:20] = rows["joints"][20]
    frames = [[ms, {str(s): int(c) for s, c in zip(SIDS, counts(q))}] for ms, q in frames]
    down = rows["mono"][rows["tilt"] > 45]
    told = [{"topic": "moving", "mono": 99.98} | ({"gait": walk, "count": count} if walk else {"frames": frames}),
            *({"topic": "fell", "mono": t, "text": "I fell forward during rock."} for t in down[:1]),
            {"topic": "moved", "mono": 100 + program.ends[-1] * p.dt}]
    about = {"job": 1, "move": walk or "rock", "fell": len(down) > 0, "told": told}
    np.savez_compressed(path, rows=rows, about=json.dumps(about))
    return trace


def test_he_leaned_that_way():
    up = lambda forward, right: [-1.0, -np.tan(np.radians(right)), np.tan(np.radians(forward))]  # noqa: E731
    assert why.leans(np.array([up(10, 0), up(-5, 20)])) == pytest.approx(np.array([[10, 0], [-5, 20]]), abs=1e-6)
    assert why.where((30, 2)) == "forward" and why.where((-20, -15)) == "back and to his left"


@needs_model
@pytest.mark.parametrize("ahead,fell,close", [(18.0, True, 12), (-10.0, False, 6)])
def test_it_finds_a_weight_that_nobody_told_it_about(tmp_path, monkeypatch, capsys, ahead, fell, close):
    """A single fall is over soon and has more than one explanation, so there it only knows roughly how much."""
    p, cal, found = Physics(model_path()), Calibration(), {}
    recording(p, tmp_path / "rock.npz", ahead=ahead)
    angles = lambda counts: np.radians([cal.to_deg(s, float(c)) for s, c in zip(SIDS, counts)])  # noqa: E731
    explain = why.explain
    monkeypatch.setattr(why, "explain", lambda *a: found.update(more=explain(*a)[1]))
    why.look(tmp_path / "rock.npz", p, angles, 64)
    said = capsys.readouterr().out
    assert ("he did not fall" in said) != fell and ("30 degrees forward after" in said) == fell, said
    assert abs(found["more"][0] - ahead) < close and abs(found["more"][1]) < close, said


@needs_model
def test_a_turn_shows_how_much_the_floor_grips(tmp_path, monkeypatch, capsys):
    """His soles slide in a turn, so on a floor that grips he turns less with the same steps."""
    p, cal, found = Physics(model_path()), Calibration(), {}
    recording(p, tmp_path / "turn.npz", "turn_left", friction=2.4)
    angles = lambda counts: np.radians([cal.to_deg(s, float(c)) for s, c in zip(SIDS, counts)])  # noqa: E731
    explain = why.explain
    monkeypatch.setattr(why, "explain", lambda *a: found.update(world=explain(*a, rounds=4)[0]))
    why.look(tmp_path / "turn.npz", p, angles, 32)
    assert found["world"].friction > 1.5, capsys.readouterr().out


def test_nobody_told_him_to_move(tmp_path):
    rows = np.zeros(10, BODY_DTYPE)
    assert why.told(rows, {"told": [{"topic": "fell", "mono": 1.0}]}, None, 0.004) is None
