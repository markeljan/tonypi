"""Is a move good enough for every day? It is played the way tonyd plays it, in many worlds and from many starts.

    tonypi-lab check data/moves/wave.json                       one move, or a sequence of moves in the same folder
    tonypi-lab check data/moves/get_up_*.json                   the get-ups together, from real falls
    tonypi-lab check --write ...                                and store the result in the file as "verified"
    tonypi-lab check --his                                      all of them in the worlds he takes for his own by now
    tonypi-lab convert my_wave                                  a recording in servo counts as such a file, to check it

tonyd plays a move file only with `verified`, and only while it is exactly the move that was checked (its digest).
An everyday move has to pass the gate in 9 of 10 worlds; a gait or a move with `balance` is steered in each of them. The
get-ups have to bring him back on his feet in 19 of 20 falls within the tries tonyd gives them (motion/recovery.py
chooses the get-up, as it does on the robot), and one that begins on his knees or his seat ("after" in the move) in 19
of 20 of the worlds in which he got down there.

The digest says nothing about the simulator. `verified.simulator` does (`simulator` below): when it has been corrected, all
moves have to be checked again, or he goes on playing them on the word of the old one. tests/test_check.py watches that.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from tonypi.core.files import keep
from tonypi.motion.recovery import TRIES, recovery

from . import gate
from .calibration import Calibration
from .joints import JOINTS
from .moves import (MoveError, compile_move, file_digest, from_anywhere, objective_of, read_file, standing, steering,
                    validate)
from .physics import SIDS, Program, Variant
from .sim import World, controller, radians
from .worlds import Belief, sample

WORLDS = 64
EVERYDAY, STANDS_UP = 0.9, 0.95  # shares that have to work out
START_NOISE_DEG = 0.7  # he never stands exactly the same way (0.65 in the legs after his first round on the carpet)
GAIT_TILT_DEG = 25
TOUCHES = ("body_", "jnt_", "dof_", "geom_", "actuator_")  # the numbers of a model that say how it moves
ITS_WAY = 0.25  # a walk that goes less than this share of its usual way got nowhere, or the wrong way
STEPS = 3  # how often the "*" part of a sequence is repeated


def simulator(physics) -> str:
    """His simulated body, the floor and the worlds that moves are tried in as one short word: how a jerk of all joints goes
    in four of them, and the numbers behind it. Another word as soon as somebody corrects anything: then what held up before
    has proved nothing yet."""
    worlds, stand = sample(4), np.radians([standing()[s] for s in SIDS])
    models = [physics.variant(w) for w in worlds]
    jerk = Program(np.array([25, 50]), np.stack([stand + 0.1, stand]))
    trace = physics.run(physics.settle(np.tile(stand, (4, 1)), worlds, models), [jerk] * 4, worlds, models, settle_s=0.3)
    numbers = [v for m in (*models, physics.limp(models[0])) for k in dir(m)
               if k.startswith(TOUCHES) and (v := getattr(m, k)).dtype == np.float64]
    return hashlib.sha1(b"".join((np.round(v, 5) + 0.0).tobytes() for v in (trace.joints, trace.up, *numbers))).hexdigest()[:10]


def from_recording(name: str, studio, travels: bool = False) -> Path:
    """A recording in servo counts (tonyd/studio.py: one that a learning brain saved, or Hiwonder's) as a move file beside
    his own everyday moves: the same keyframes in degrees, from the stand and back into it. travels: a walk or a turn."""
    cal, trim = Calibration.load(studio.user_dir / "lab" / "calibration.json"), studio.calibration()["trim"]
    move = {"name": name, "description": studio.get_motion(name)["description"], "return_to_start": True,
            "limits": {"locomotion": travels},
            "keyframes": [{"ms": f.ms, "ease": "linear",
                           "pose": {JOINTS[s].name: round(cal.to_deg(s, p + trim.get(s, 0)), 2)
                                    for s, p in f.pos.items() if s in JOINTS}} for f in studio.load_motion(name).frames]}
    path = studio.user_dir / "moves" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(validate(move), indent=1)
    with path.open("x") as file:  # never over one that is there
        file.write(text + "\n")
    return path


def parts(path: Path) -> list[dict]:
    """The moves a file stands for, in the order they are played."""
    row, out = read_file(path), []
    if "move" in row:
        return [row["move"]]
    if not row:
        raise MoveError(f"there is no move in {path}")
    for name in row["sequence"]:
        out += parts(path.with_name(name.lstrip("*") + ".json")) * (STEPS if name.startswith("*") else 1)
    return out


def joined(moves: list[dict], cal: Calibration, start: dict[int, float]) -> dict:
    """Several moves as one compiled move, the way tonyd plays them (movebook.MoveBook)."""
    if len(moves) > 1 and any("balance" in m for m in moves):
        raise MoveError("a sequence cannot hold a move with balance")
    done = [compile_move(m, cal, start if from_anywhere(m) else standing()) for m in moves]
    limits = dict(done[0]["move"]["limits"])
    for c in done[1:]:
        lim = c["move"]["limits"]
        limits = {**limits, "max_tilt_deg": max(limits["max_tilt_deg"], lim["max_tilt_deg"]),
                  **{k: limits[k] or lim[k] for k in ("allow_ground_contact", "locomotion")}}
    return {**done[0], "move": {**done[0]["move"], "limits": limits}, "errors": [e for c in done for e in c["errors"]],
            "frames_deg": [f for c in done for f in c["frames_deg"]], "start_deg": start}


def _starts(n: int, seed: int) -> list[dict[int, float]]:
    """n stands, each a little different."""
    rng, stand = np.random.default_rng(seed), standing()
    return [{s: stand[s] + float(e) for s, e in zip(SIDS, rng.normal(0, START_NOISE_DEG, 16))} for _ in range(n)]


def everyday(world: World, path: Path, cal: Calibration, n: int = WORLDS, seed: int = 0, draw=sample) -> dict:
    """Share of worlds in which the move passes the gate, what stopped the others, and how far it carries him."""
    moves = parts(path)
    compiled = [joined(moves, cal, q) for q in _starts(n, seed)]
    if all(c["errors"] for c in compiled):
        raise MoveError(f"{path.stem}: " + "; ".join(compiled[0]["errors"][:3]))
    rows = world.judged(world.run(compiled, draw(n, seed), seed=seed))
    verdicts = [{"passed": False, "blocked_by": ["too fast or too far from where he stood"]} if c["errors"]
                else gate.verdict(gate.checks(c, r)) for c, r in zip(compiled, rows)]
    steps = STEPS if "sequence" in read_file(path) else 1
    return _result(path, rows, verdicts, travels=steps if compiled[0]["move"]["limits"]["locomotion"] else 0)


def walked(world: World, name: str, cal: Calibration, worlds: list[Variant], seed: int = 0, count: int = STEPS):
    """A walk or a turn, steered in every world by what the balance sensor says there: the trace, its numbers and the
    gate's verdicts."""
    from tonypi.motion import gait

    p, noise = world.physics, np.random.default_rng(seed).normal(0, START_NOISE_DEG, (len(worlds), 16))
    models = [p.variant(w) for w in worlds]
    starts = p.settle(radians(standing()) + np.radians(noise), worlds, models)
    trace = p.steer(starts, [controller(gait.MOVES[name](count), cal) for _ in worlds], worlds, models, gait.FRAME_S, seed=seed)
    limits = {"max_tilt_deg": GAIT_TILT_DEG, "allow_ground_contact": False, "locomotion": True}
    rows = world.judged(trace)
    return trace, rows, [gate.verdict(gate.checks({"errors": [], "move": {"limits": limits}}, r)) for r in rows]


def steered(world: World, path: Path, cal: Calibration, n: int = WORLDS, seed: int = 0, draw=sample, count: int = STEPS) -> dict:
    trace, rows, verdicts = walked(world, read_file(path)["gait"], cal, draw(n, seed), seed, count)
    for v, share in zip(verdicts, _its_way(rows)):
        if share < ITS_WAY:
            v["passed"] = False
            v["blocked_by"].append("goes the way it should")
    steps = float(np.median([q.ends[-1] for q in trace.programs]))
    return _result(path, rows, verdicts, travels=count) | {"seconds": round(steps * world.physics.dt, 1)}


def _its_way(rows: list[dict]) -> np.ndarray:
    """How far a walk went in every world, as a share of what it does in the middle one. Below 0: the other way."""
    went = np.nan_to_num([[r["forward_m"] / 0.05, r["left_m"] / 0.05, r["yaw_deg"] / 15] for r in rows])
    usual = np.median(went, 0)
    main = int(np.argmax(np.abs(usual)))
    return went[:, main] / usual[main] if abs(usual[main]) > 0.5 else np.ones(len(rows))  # or he steps on the spot


def _result(path: Path, rows: list[dict], verdicts: list[dict], travels: int = 0) -> dict:
    n, passed, why = len(rows), sum(v["passed"] for v in verdicts), [w for v in verdicts for w in v["blocked_by"]]
    out = {"digest": file_digest(path), "worlds": n, "passed": passed, "ok": passed >= EVERYDAY * n,
           "tilt_deg": round(max((r["max_tilt_deg"] for r, v in zip(rows, verdicts) if v["passed"]), default=0), 1),
           "why_not": {w: why.count(w) for w in sorted(set(why), key=why.count, reverse=True)}}
    if travels:  # what he does with this many steps: the middle of all worlds
        mid = lambda k: round(float(np.median([r[k] for r in rows if r["finite"]])), 3)  # noqa: E731
        out["travel"] = {"steps": travels, "forward_m": mid("forward_m"), "left_m": mid("left_m"), "turn_deg": mid("yaw_deg")}
    return out


def _rise(world: World, states: np.ndarray, compiled: list[dict], worlds: list[Variant], models: list,
          seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Get-ups as tonyd plays them, the ankles balancing as soon as his feet carry him: who stands, and the ends."""
    stands, ends = np.zeros(len(compiled), bool), states.copy()
    kinds = [(rest is None, sum(f["ms"] for f in c["frames_deg"][:k])) for c in compiled for k, rest in [steering(c)]]
    for kind in set(kinds):  # the ones that take equally long until then together
        idx = [i for i, k in enumerate(kinds) if k == kind]
        trace = world.play(states[idx], [compiled[i] for i in idx], [worlds[i] for i in idx], [models[i] for i in idx], seed=seed)
        stands[idx] = [gate.passes(compiled[i], r) for i, r in zip(idx, world.judged(trace))]
        ends[idx] = trace.end
    return stands, ends


def get_ups(world: World, paths: list[Path], cal: Calibration, n: int = WORLDS, seed: int = 0, draw=sample) -> dict[str, dict]:
    """Knock him over n times and let the get-ups bring him back, chosen like on the robot. Per move: how often it was
    tried and worked, and the share of falls that ended on his feet with all of them together."""
    p, moves = world.physics, {q.stem: read_file(q)["move"] for q in paths}
    rng, worlds = np.random.default_rng(seed), draw(n, seed)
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
        stands, states[todo] = _rise(world, states[todo], compiled, [worlds[i] for i in todo],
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


def risen(world: World, path: Path, cal: Calibration, n: int = WORLDS, seed: int = 0, draw=sample) -> dict:
    """A get-up from his knees or his seat, from wherever the move that leads there left him in each world."""
    move = read_file(path)["move"]
    way_down = read_file(path.with_name(f"{move['after']}.json"))["move"]
    down = [joined([way_down], cal, q) for q in _starts(n, seed)]
    trace = world.run(down, draw(n, seed), seed=seed)
    there = [i for i, (c, r) in enumerate(zip(down, world.judged(trace))) if gate.passes(c, r)]
    joints = np.degrees(trace.joints[:, -1])
    up = [compile_move(move, cal, dict(zip(SIDS, map(float, joints[i])))) for i in there]
    if wrong := [e for c in up for e in c["errors"]]:
        raise MoveError(f"{path.stem}: " + "; ".join(wrong[:3]))
    worlds, models = [trace.worlds[i] for i in there], [trace.models[i] for i in there]
    stands, _ = _rise(world, trace.end[there], up, worlds, models, seed)
    return {"digest": file_digest(path), "worlds": len(there), "passed": int(stands.sum()),
            "ok": len(there) >= EVERYDAY * n and int(stands.sum()) >= STANDS_UP * len(there)}


def check(world: World, paths: list[Path], cal: Calibration | None = None, n: int = WORLDS, seed: int = 0,
          write: bool = False, draw=sample) -> dict[str, dict]:
    """Every file with its result; `write` stores it in the files that are good enough. draw(n, seed): the worlds."""
    paths, cal = [Path(p) for p in paths], cal or Calibration()
    ups = [p for p in paths if (m := read_file(p).get("move")) and objective_of(m) == "recover" and not m.get("after")]
    out = get_ups(world, ups, cal, n, seed, draw) if ups else {}
    for p in paths:
        if p not in ups:
            row = read_file(p)
            way = steered if "gait" in row else risen if row.get("move", {}).get("after") else everyday
            out[p.stem] = way(world, p, cal, n, seed, draw)
    if write:
        proof = {"t": time.strftime("%Y-%m-%d"), "simulator": simulator(world.physics)}
        for p in paths:
            if (got := out[p.stem])["ok"]:
                row = json.loads(p.read_text())
                row["verified"] = {k: v for k, v in got.items() if k not in ("ok", "why_not")} | proof
                keep(p, row)
    return out


def on_his_body(world: World, root: Path, paths: list[Path], n: int = WORLDS, seed: int = 0) -> dict[str, dict]:
    """The same in the worlds that he takes for his own by now (worlds.json), the worst first: which moves he has to be
    careful with, the way he is built and stands today. It is stored nowhere, `verified` counts for every Tony."""
    belief = Belief(root / "worlds.json", centre=world.physics.centre_mm)
    out = check(world, paths, Calibration.load(root / "calibration.json"), n, seed,
                draw=lambda n, seed: belief.worlds(n, seed, open_minded=0.0))
    return dict(sorted(out.items(), key=lambda row: row[1]["passed"] / row[1]["worlds"]))
