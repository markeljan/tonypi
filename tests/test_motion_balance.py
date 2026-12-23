"""motion.balance: the ankle he stands on answers his balance sensor, the right way round and within its limits."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tonypi.lab import moves
from tonypi.motion import balance, gait

FOLDER = Path(__file__).parents[1] / "data" / "moves"
ROWS = {p.stem: json.loads(p.read_text()) for p in FOLDER.glob("*.json")}
BALANCED = {name: row["balance"] for name, row in ROWS.items() if "balance" in row}
STAND = gait.stand()
CRANE = [(0, STAND), (1000, STAND | {"left_ankle_roll": -12.0}), (1000, STAND | {"left_ankle_roll": -12.0}), (1000, STAND)]


def leaning(forward: float = 0.0, left: float = 0.0, gyro=(0.0, 0.0, 0.0)) -> dict:
    """What the balance sensor says about that lean, in degrees."""
    f, s = math.tan(math.radians(forward)), math.tan(math.radians(left))
    n = math.sqrt(1 + f * f + s * s)
    return {"up": (-1 / n, s / n, f / n), "gyro": gyro}


def test_it_reads_the_sensor():
    assert balance.felt(leaning(5, -3)) == pytest.approx((5, -3, 0, 0))
    assert balance.felt(leaning(gyro=(1, 2, 3))) == pytest.approx((0, 0, -2, 3))  # tipping forward, to the left
    assert balance.felt(None) is None and balance.felt({"up": None}) is None


@pytest.fixture(scope="module")
def flat_sole():
    """Which way the torso leans when the sole of one leg is flat on the floor, from the model's own kinematics."""
    from tonypi.lab.joints import JOINTS

    try:
        import mujoco as mj

        from tonypi.lab.sim import model_path
        from tonypi.motion.body_model import load_model

        m = load_model(model_path())
    except (ImportError, FileNotFoundError) as e:
        pytest.skip(f"MuJoCo or the PAB47 model is not installed: {e}")
    d = mj.MjData(m)

    def lean(pose: dict, leg: str) -> tuple[float, float]:
        mj.mj_resetDataKeyframe(m, d, m.key("home").id)
        for j in JOINTS.values():
            d.qpos[m.joint(j.sim).qposadr[0]] = math.radians(pose[j.name])
        mj.mj_kinematics(m, d)
        sole = d.site(f"{leg[0]}_ankle_roll_site").xmat.reshape(3, 3)
        x, y, z = d.body("torso").xmat.reshape(3, 3).T @ sole[:, 2]  # up for the sole, in the torso: left, back, up
        return math.degrees(math.atan2(y, z)), math.degrees(math.atan2(-x, z))

    return lean


@pytest.mark.parametrize("leg", ["left", "right"])
def test_the_lean_of_a_pose_is_the_one_of_the_body(flat_sole, leg):
    rng = np.random.default_rng(3)
    for _ in range(20):
        pose = {joint: deg + rng.uniform(-15, 15) for joint, deg in STAND.items()}
        assert balance.lean(pose, leg) == pytest.approx(flat_sole(pose, leg), abs=1e-3)


@pytest.mark.parametrize("leg", ["left", "right"])
def test_a_degree_more_of_the_ankle_takes_a_degree_off_the_lean(flat_sole, leg):
    """The direction of the answer. The wrong way round it would push him over."""
    was = flat_sole(STAND, leg)
    for joint, axis in ((f"{leg}_ankle_pitch", 0), (f"{leg}_ankle_roll", 1)):
        now = flat_sole(STAND | {joint: STAND[joint] + 1}, leg)
        assert now[axis] - was[axis] == pytest.approx(-1, abs=0.1)
        assert now[1 - axis] == pytest.approx(was[1 - axis], abs=0.1)


def play(state, leg: str = "left", dt: float = 0.05) -> list[dict]:
    move, out = balance.Balanced(CRANE, leg), []
    while not move.done:
        out.append(move.step(state(move) if callable(state) else state, dt))
    return out


def as_he_should(move) -> dict:
    return leaning(*balance.lean(move.pose(), move.leg))


def test_without_a_lean_or_without_a_sensor_it_is_just_the_move():
    plain = play(None)
    assert len(plain) == 60 and plain[-1] == pytest.approx(STAND)  # 3 s, and it ends in the last pose
    assert plain[9]["left_ankle_roll"] == pytest.approx((STAND["left_ankle_roll"] - 12) / 2)  # half way there
    for a, b in zip(play(as_he_should), plain):
        assert a == pytest.approx(b, abs=1e-6)


@pytest.mark.parametrize("leg", ["left", "right"])
def test_the_ankle_of_that_leg_takes_off_what_he_leans_too_far(leg):
    plain = play(None, leg)
    for forward, left in ((4, 0), (0, 4), (-4, -4)):
        got = play(lambda m: leaning(*(w + x for w, x in zip(balance.lean(m.pose(), leg), (forward, left)))), leg)
        off = [{j: a[j] - b[j] for j in a if abs(a[j] - b[j]) > 1e-9} for a, b in zip(got, plain)]
        assert {j for o in off for j in o} == {f"{leg}_ankle_{n}" for n, x in (("pitch", forward), ("roll", left)) if x}
        for joint, x in ((f"{leg}_ankle_pitch", forward), (f"{leg}_ankle_roll", left)):
            fix = np.array([o.get(joint, 0.0) for o in off])
            assert (fix * x >= 0).all() and abs(fix[30]) >= abs(balance.PER_DEG * x)  # the same way, and more in time
            assert abs(fix).max() <= balance.MOST + 1e-9 and abs(np.diff(fix)).max() <= balance.FASTEST * 0.05 + 1e-9
            assert abs(fix[0]) < 1 and fix[-1] == 0  # it begins and ends gently


def test_a_jolt_is_answered_within_limits():
    got = np.array([p["left_ankle_pitch"] for p in play(leaning(40, 0, gyro=(0, -300, 0)))]) - STAND["left_ankle_pitch"]
    assert got.max() == pytest.approx(balance.MOST) and abs(np.diff(got)).max() <= balance.FASTEST * 0.05 + 1e-9


def test_the_moves_on_one_leg_ask_for_it():
    assert BALANCED == {"kick_left": "right", "kick_right": "left", "pose_crane": "left", "pose_hip": "left",
                        "pose_disco": "left", "model": "left"}
    for name in BALANCED:  # what runs by the way while he talks is played without it
        assert "talk" not in moves.read_file(FOLDER / f"{name}.json")["move"].get("tags", ())


def test_a_move_file_says_which_leg():
    row = json.loads((FOLDER / "pose_crane.json").read_text())
    crane = moves.validate(row)
    assert crane["balance"] == "left" and moves.mirror_move(crane, "x")["balance"] == "right"
    with pytest.raises(moves.MoveError, match="balance"):
        moves.validate(row | {"balance": "both"})
    without = moves.validate({k: v for k, v in row.items() if k != "balance"})
    assert "balance" not in without and moves.move_digest(without) != moves.move_digest(crane)


def test_in_the_simulator_the_crane_stands_on_a_carpet_only_with_it():
    from tonypi.lab import check, sim
    from tonypi.lab.calibration import Calibration
    from tonypi.lab.physics import Program

    try:
        world = sim.World(threads=2)
    except (ImportError, FileNotFoundError, ValueError) as e:
        pytest.skip(f"MuJoCo or the PAB47 model is not installed: {e}")
    move, cal = moves.read_file(FOLDER / "pose_crane.json")["move"], Calibration()
    worlds = [w for w in check.sample(32, 5) if w.soft > 0.8]
    fell = lambda trace: int((trace.tilt.max(1) > 40).sum())  # noqa: E731
    with_it, _, verdicts = check.balancing(world, move, cal, worlds, seed=5)
    p, models = world.physics, [world.physics.variant(w) for w in worlds]
    start = p.settle(check._radians(STAND, cal), worlds, models)
    frames = moves.compile_move(move, cal, moves.standing())["frames_deg"]
    without = p.run(start, [Program.of(frames, p.dt)] * len(worlds), worlds, models)
    assert len(worlds) >= 8 and fell(with_it) <= 1 < len(worlds) / 2 < fell(without)
    assert sum(v["passed"] for v in verdicts) >= 0.85 * len(worlds)
