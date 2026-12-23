"""Is a move good enough for every day? It is played the way tonyd plays it, in many worlds and from many starts.

    tonypi-lab check data/moves/wave.json                       one move, or a sequence of moves in the same folder
    tonypi-lab check data/moves/get_up_*.json                   the get-ups together, from real falls
    tonypi-lab check --write ...                                and store the result in the file as "verified"

tonyd plays a move file only with `verified`, and only while it is exactly the move that was checked (its digest).
An everyday move has to pass the gate in 9 of 10 worlds; a gait or a move with `balance` is steered in each of them. The
get-ups have to bring him back on his feet in 19 of 20 falls within the tries tonyd gives them (motion/recovery.py
chooses the get-up, as it does on the robot).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from tonypi.motion.recovery import TRIES, recovery

from . import gate
from .calibration import Calibration
from .joints import JOINTS
from .moves import MoveError, compile_move, file_digest, from_anywhere, read_file, standing, steering
from .physics import SIDS, Program, Variant
from .sim import World
from .worlds import sample

WORLDS = 64
EVERYDAY, STANDS_UP = 0.9, 0.95  # shares that have to work out
START_NOISE_DEG = 0.7  # he never stands exactly the same way (0.65 in the legs after his first round on the carpet)
GAIT_TILT_DEG = 25
STEPS = 3  # how often the "*" part of a sequence is repeated


def parts(path: Path) -> list[dict]:
    """The moves a file stands for, in the order they are played."""
    row, out = read_file(path), []
    if "move" in row:
        return [row["move"]]
    for name in row["sequence"]:
        out += parts(path.with_name(name.lstrip("*") + ".json")) * (STEPS if name.startswith("*") else 1)
    return out


def joined(moves: list[dict], cal: Calibration, start: dict[int, float]) -> dict:
    """Several moves as one compiled move, the way tonyd plays them (movebook.MoveBook)."""
    if any("balance" in m for m in moves):
        raise MoveError("a sequence cannot hold a move with balance")
    done = [compile_move(m, cal, start if from_anywhere(m) else standing()) for m in moves]
    limits = dict(done[0]["move"]["limits"])
    for c in done[1:]:
        lim = c["move"]["limits"]
        limits = {**limits, "max_tilt_deg": max(limits["max_tilt_deg"], lim["max_tilt_deg"]),
                  **{k: limits[k] or lim[k] for k in ("allow_ground_contact", "locomotion")}}
    return {**done[0], "move": {**done[0]["move"], "limits": limits}, "errors": [e for c in done for e in c["errors"]],
            "frames_deg": [f for c in done for f in c["frames_deg"]], "start_deg": start}


def everyday(world: World, path: Path, cal: Calibration, n: int = WORLDS, seed: int = 0) -> dict:
    """Share of worlds in which the move passes the gate, what stopped the others, and how far it carries him."""
    rng, moves, stand = np.random.default_rng(seed), parts(path), standing()
    starts = [{s: stand[s] + float(e) for s, e in zip(SIDS, rng.normal(0, START_NOISE_DEG, 16))} for _ in range(n)]
    if len(moves) == 1 and "balance" in moves[0]:
        return _result(path, *balancing(world, moves[0], cal, sample(n, seed), seed)[1:])
    compiled = [joined(moves, cal, q) for q in starts]
    if all(c["errors"] for c in compiled):
        raise MoveError(f"{path.stem}: " + "; ".join(compiled[0]["errors"][:3]))
    rows = world.judged(world.run(compiled, sample(n, seed)))
    verdicts = [{"passed": False, "blocked_by": ["too fast or too far from where he stood"]} if c["errors"]
                else gate.verdict(gate.checks(c, r)) for c, r in zip(compiled, rows)]
    steps = STEPS if "sequence" in read_file(path) else 1
    return _result(path, rows, verdicts, travels=steps if compiled[0]["move"]["limits"]["locomotion"] else 0)


def _radians(pose: dict[str, float], cal: Calibration) -> np.ndarray:
    """What the servos make of it: whole counts, within their range."""
    return np.radians([cal.to_deg(s, cal.to_pulse(s, pose[JOINTS[s].name])) for s in SIDS])


def controller(walk, cal: Calibration):
    """A walk of motion/gait.py, or a balanced move, for Physics.steer."""
    begun = False

    def step(senses, dt: float) -> np.ndarray | None:
        nonlocal begun
        if not begun:
            walk.start(senses)
            begun = True
        return None if walk.done else _radians(walk.step(senses, dt), cal)

    return step


def _steer(world: World, make: Callable, compiled: dict, cal: Calibration, worlds: list[Variant], seed: int):
    """What `make()` gives (`start`, `step`, `done`), steered in every world by one of its own from what the balance
    sensor says there: the trace, its numbers and the gate's verdicts."""
    from tonypi.motion import gait

    p, noise = world.physics, np.random.default_rng(seed).normal(0, START_NOISE_DEG, (len(worlds), 16))
    models = [p.variant(w) for w in worlds]
    starts = p.settle(_radians(gait.stand(), cal) + np.radians(noise), worlds, models)
    trace = p.steer(starts, [controller(make(), cal) for _ in worlds], worlds, models, gait.FRAME_S, seed=seed)
    rows = world.judged(trace)
    return trace, rows, [gate.verdict(gate.checks(compiled, r)) for r in rows]


def walked(world: World, name: str, cal: Calibration, worlds: list[Variant], seed: int = 0, count: int = STEPS):
    from tonypi.motion import gait

    limits = {"max_tilt_deg": GAIT_TILT_DEG, "allow_ground_contact": False, "locomotion": True}
    return _steer(world, lambda: gait.MOVES[name](count), {"errors": [], "move": {"limits": limits}}, cal, worlds, seed)


def balancing(world: World, move: dict, cal: Calibration, worlds: list[Variant], seed: int = 0):
    c = compile_move(move, cal, standing())
    if c["errors"]:
        raise MoveError(f"{move['name']}: " + "; ".join(c["errors"][:3]))
    return _steer(world, lambda: steering(c)[1], c, cal, worlds, seed)


def steered(world: World, path: Path, cal: Calibration, n: int = WORLDS, seed: int = 0, count: int = STEPS) -> dict:
    trace, rows, verdicts = walked(world, read_file(path)["gait"], cal, sample(n, seed), seed, count)
    steps = float(np.median([q.ends[-1] for q in trace.programs]))
    return _result(path, rows, verdicts, travels=count) | {"seconds": round(steps * world.physics.dt, 1)}


def _result(path: Path, rows: list[dict], verdicts: list[dict], travels: int = 0) -> dict:
    n, passed, why = len(rows), sum(v["passed"] for v in verdicts), [w for v in verdicts for w in v["blocked_by"]]
    out = {"digest": file_digest(path), "worlds": n, "passed": passed, "ok": passed >= EVERYDAY * n,
           "tilt_deg": round(max((r["max_tilt_deg"] for r, v in zip(rows, verdicts) if v["passed"]), default=0), 1),
           "why_not": {w: why.count(w) for w in sorted(set(why), key=why.count, reverse=True)}}
    if travels:  # what he does with this many steps: the middle of all worlds
        mid = lambda k: round(float(np.median([r[k] for r in rows if r["finite"]])), 3)  # noqa: E731
        out["travel"] = {"steps": travels, "forward_m": mid("forward_m"), "left_m": mid("left_m"), "turn_deg": mid("yaw_deg")}
    return out


def _rise(world: World, states: np.ndarray, compiled: list[dict], cal: Calibration, worlds: list[Variant], models: list,
          seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Get-ups as tonyd plays them, the ankles balancing as soon as his feet carry him: who stands, and the ends."""
    from tonypi.motion import gait

    p, stands, ends = world.physics, np.zeros(len(compiled), bool), states.copy()
    parts = [steering(c) for c in compiled]
    plain = [Program.of(c["frames_deg"][:k], p.dt) for c, (k, _) in zip(compiled, parts)]
    kinds = [(q.ends[-1], rest is not None) for q, (_, rest) in zip(plain, parts)]
    for kind in set(kinds):  # the ones that take equally long together
        idx = [i for i, k in enumerate(kinds) if k == kind]
        ws, ms = [worlds[i] for i in idx], [models[i] for i in idx]
        trace = p.run(states[idx], [plain[i] for i in idx], ws, ms, settle_s=0.0 if kind[1] else 1.0)
        if kind[1]:
            steps = [controller(parts[i][1], cal) for i in idx]
            trace = p.steer(trace.end, steps, ws, ms, gait.FRAME_S, seed=seed, before=trace)
        stands[idx] = [gate.passes(compiled[i], r) for i, r in zip(idx, world.judged(trace))]
        ends[idx] = trace.end
    return stands, ends


def get_ups(world: World, paths: list[Path], cal: Calibration, n: int = WORLDS, seed: int = 0) -> dict[str, dict]:
    """Knock him over n times and let the get-ups bring him back, chosen like on the robot. Per move: how often it was
    tried and worked, and the share of falls that ended on his feet with all of them together."""
    p, moves = world.physics, {q.stem: read_file(q)["move"] for q in paths}
    rng, worlds = np.random.default_rng(seed), sample(n, seed)
    models = [p.variant(w) for w in worlds]
    stand = standing()
    pose = np.radians([stand[s] for s in SIDS]) + np.radians(rng.normal(0, 10, (n, 16)))
    states = p.falls(pose, worlds, models, rng)
    tried, worked, up_after = dict.fromkeys(moves, 0), dict.fromkeys(moves, 0), [0] * TRIES
    todo = np.arange(n)
    for attempt in range(TRIES):
        off = np.radians([worlds[i].offsets for i in todo])
        joints = states[todo][:, p.q0 + p.qadr] - off
        lying = p.run(states[todo], [Program(np.array([1]), q[None]) for q in joints], [worlds[i] for i in todo],
                      [models[i] for i in todo], settle_s=0).up[:, -1]
        compiled, names = [], []
        for q, u in zip(np.degrees(joints), lying):
            choice = recovery({"up": tuple(float(x) for x in u), "attempt": attempt}) or [next(iter(moves))]
            if choice[0] not in moves:
                raise MoveError(f"motion/recovery.py asks for {choice[0]}; check it together with {', '.join(moves)}")
            c = compile_move(moves[choice[0]], cal, {s: float(v) for s, v in zip(SIDS, q)})
            if c["errors"]:
                raise MoveError(f"{choice[0]}: " + "; ".join(c["errors"][:3]))
            names.append(choice[0])
            compiled.append(c)
        stands, states[todo] = _rise(world, states[todo], compiled, cal, [worlds[i] for i in todo],
                                     [models[i] for i in todo], seed * TRIES + attempt)
        for name, ok in zip(names, stands):
            tried[name] += 1
            worked[name] += bool(ok)
        todo = todo[~stands]
        up_after[attempt] = n - len(todo)
        if not len(todo):
            up_after[attempt:] = [n] * (TRIES - attempt)
            break
    return {name: {"digest": file_digest(q), "worlds": n, "passed": up_after[-1], "ok": up_after[-1] >= STANDS_UP * n and worked[name] > 0,
                   "up_after_tries": up_after, "tries": tried[name], "tries_that_worked": worked[name]}
            for q in paths for name in [q.stem]}


def check(world: World, paths: list[Path], cal: Calibration | None = None, n: int = WORLDS, seed: int = 0,
          write: bool = False) -> dict[str, dict]:
    """Every file with its result; `write` stores it in the files that are good enough."""
    paths, cal = [Path(p) for p in paths], cal or Calibration()
    ups = [p for p in paths if "move" in read_file(p) and (read_file(p)["move"].get("limits") or {}).get("objective") == "recover"]
    out = get_ups(world, ups, cal, n, seed) if ups else {}
    for p in paths:
        if p not in ups:
            out[p.stem] = (steered(world, p, cal, n, seed) if "gait" in read_file(p) else
                           everyday(world, p, cal, n, seed))
    if write:
        for p in paths:
            if (got := out[p.stem])["ok"]:
                row = json.loads(p.read_text())
                row["verified"] = {k: v for k, v in got.items() if k not in ("ok", "why_not")} | {"t": time.strftime("%Y-%m-%d")}
                p.write_text(json.dumps(row, indent=1) + "\n")
    return out
