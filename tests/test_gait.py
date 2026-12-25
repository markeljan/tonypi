"""The steerable walk and the shipped moves, on the corrected body in MuJoCo with only what the IMU can tell them."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tonypi.motion import body_model, gait

FILES = {p: json.loads(p.read_text()) for p in sorted((Path(__file__).parents[1] / "data" / "moves").glob("*.json"))}
STANDING = [p for p, m in FILES.items() if "keyframes" in m and not m.get("limits", {}).get("objective")]
NAMES = [f"{side}_{part}" for side in ("left", "right") for part in
         ("ankle_roll", "ankle_pitch", "knee", "hip_pitch", "hip_roll", "elbow", "shoulder_roll", "shoulder_pitch")]


def _path():
    try:
        import mujoco  # noqa: F401

        from tonypi.lab.sim import model_path

        return model_path() if model_path().is_file() else None
    except (ImportError, FileNotFoundError):
        return None


PATH = _path()
needs_model = pytest.mark.skipif(PATH is None, reason="MuJoCo or the PAB47 model is not installed")


class Body:
    """Tony on a carpet like his, as the lab simulates him (lab/worlds.py: typical in every way), with a perfect balance
    sensor. LX servos: every command is a straight line from where the joint is to the target."""

    model = None

    def __init__(self, pose):
        import mujoco as mj

        self.mj = mj
        if Body.model is None:
            from tonypi.lab import physics, worlds

            Body.model = physics.Physics(PATH, 1).variant(worlds.variant([typical for typical, _ in worlds.FIELDS.values()]))
        m, self.d = Body.model, mj.MjData(Body.model)
        short = [n.replace("left_", "l_").replace("right_", "r_") for n in NAMES]
        self.q = np.array([m.joint(n).qposadr[0] for n in short])
        self.act = np.array([m.actuator(n).id for n in short])
        self.torso = m.body("torso").id
        mj.mj_resetDataKeyframe(m, self.d, m.key("home").id)
        self.d.qpos[self.q] = self.radians(pose)
        mj.mj_kinematics(m, self.d)
        soles = [m.geom(f"{s}_ankle_roll_sole").id for s in "lr"]
        self.d.qpos[2] += 0.0005 - min(self.d.geom_xpos[g, 2] - m.geom_size[g, 2] for g in soles)
        self.max_tilt = 0.0
        self.move(pose, 0.3)
        self.start = self.where()

    @staticmethod
    def radians(pose):
        return np.radians([pose[n] for n in NAMES])

    def move(self, pose, seconds):
        begin, goal, dt = self.d.qpos[self.q].copy(), self.radians(pose), Body.model.opt.timestep
        steps = max(1, round(seconds / dt))
        for k in range(steps):
            self.d.ctrl[self.act] = begin + (goal - begin) * (k + 1) / steps
            self.mj.mj_step(Body.model, self.d)
            self.max_tilt = max(self.max_tilt, self.tilt())

    def tilt(self):
        return math.degrees(math.acos(min(1.0, self.d.xmat[self.torso, 8])))

    def state(self):
        """What tonyd knows: up and gyro in IMU axes (x down, y right, z backward), and the heading."""
        up = self.d.xmat[self.torso].reshape(3, 3)[2]  # torso axes: x left, y back, z up
        spin = np.degrees(self.d.qvel[3:6])
        return {"up": (-up[2], -up[0], up[1]), "gyro": (-spin[2], -spin[0], spin[1]), "heading": self.where()[2]}

    def where(self):
        """Forward, left (mm) and heading (degrees)."""
        r, p = self.d.xmat[self.torso].reshape(3, 3), self.d.subtree_com[self.torso]
        return np.array([-1000 * p[1], 1000 * p[0], math.degrees(math.atan2(r[1, 0], r[0, 0]))])

    def walk(self, walk, seconds, imu=True, during=lambda t: None):
        self.move(walk.start(self.state() if imu else None), 0.3)
        for k in range(round(seconds / gait.FRAME_S)):
            during(k * gait.FRAME_S)
            self.move(walk.step(self.state() if imu else None, gait.FRAME_S), gait.FRAME_S)
            if walk.done:
                break
        return self.where() - self.start


# ---- geometry -------------------------------------------------------------------------------------------------------


@needs_model
@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("forward,out,height", [(-9, 46, 206), (30, 40, 190), (-25, 60, 195)])
def test_the_leg_puts_the_foot_where_it_is_told(side, forward, out, height):
    name = "left" if side == 1 else "right"
    body = Body(gait.stand())
    body.d.qpos[:7] = (0, 0, 0, 1, 0, 0, 0)
    body.d.qpos[body.q] = body.radians(gait.stand() | {f"{name}_{k}": v for k, v in
                                                       gait.leg(side, forward, out, height).items()})
    body.mj.mj_kinematics(Body.model, body.d)
    sole = Body.model.geom(f"{name[0]}_ankle_roll_sole").id
    hip = body.d.xanchor[Body.model.joint(f"{name[0]}_hip_roll").id]
    x, y, z = 1000 * body.d.geom_xpos[sole]
    assert (-y, side * x, 1000 * hip[2] - z) == pytest.approx((forward, out, height), abs=0.8)
    assert body.d.geom_xmat[sole].reshape(3, 3)[2, 2] == pytest.approx(1, abs=1e-4)  # flat


def test_every_walk_starts_and_ends_in_the_stand():
    walk = gait.Walk(forward=60, side=10)
    assert walk.start() == pytest.approx(gait.stand())
    for _ in range(40):
        pose = walk.step(None, gait.FRAME_S)
    assert pose != pytest.approx(gait.stand(), abs=1)
    walk.finish()
    for _ in range(50):  # the step he is in, one that puts the feet side by side, and he rocks to a halt
        if not walk.done:
            pose = walk.step(None, gait.FRAME_S)
    assert walk.done and pose == pytest.approx(gait.stand())


def test_he_shifts_his_weight_before_he_lifts_a_foot():
    """On his first walk over the real carpet the right foot came up while his weight was still 5 cm beside the left one."""
    walk = gait.Walk(forward=50)
    poses = [walk.start()] + [walk.step(None, gait.FRAME_S) for _ in range(40)]
    right, left, foot = (np.array([p[k] for p in poses]) for k in ("right_knee", "left_knee", "right_ankle_roll"))
    lifts = int(np.argmax(abs(right) - abs(left) > 10))  # both knees bend while he sways, this one more to come up
    assert 0.6 < lifts * gait.FRAME_S < 1.6
    over_right = foot[:lifts + 1] - foot[0]  # with both feet flat the ankles tell where his body is
    assert over_right.max() > 3 and over_right[-1] < -5  # first over the right foot, then all the way over the left one


def test_every_pose_is_inside_the_joint_ranges():
    for want in ((90, 40, 0), (-90, -40, 0), (0, 0, 40), (0, 0, -40), (90, 0, -40)):
        walk = gait.Walk(*want)
        for k in range(80):
            pose = walk.step({"up": (-1, 0.3, 0.3 * (-1) ** k), "gyro": (0, 200, -200)}, gait.FRAME_S)
            for name, value in pose.items():
                lo, hi = body_model.range_deg(name.replace("left_", "l_").replace("right_", "r_"))
                assert lo <= value <= hi, name


# ---- walking --------------------------------------------------------------------------------------------------------


@needs_model
@pytest.mark.parametrize("want,least", [((60, 0), (110, 0)), ((-45, 0), (-20, 0)), ((0, 25), (0, 50)),
                                        ((0, -25), (0, -50))])
def test_he_walks_where_he_is_told(want, least):
    """The model's servos are soft; with stiffer ones (docs/MOVES.md) he gets closer to the speed asked for."""
    body = Body(gait.stand())
    moved = body.walk(gait.Walk(*want), 4.5)
    for got, need in zip(moved, least):
        assert got * np.sign(need) >= abs(need)
    assert body.max_tilt < 15 and abs(moved[2]) < 12


@needs_model
@pytest.mark.parametrize("heading", [45, -45])
def test_he_turns_to_a_heading_and_stops(heading):
    body = Body(gait.stand())
    walk = gait.Walk(heading=heading)
    moved = body.walk(walk, 22.0)
    body.move(gait.stand(), 0.5)
    assert walk.done and moved[2] == pytest.approx(heading, abs=10)
    assert np.hypot(*moved[:2]) < 120 and body.max_tilt < 15


@needs_model
def test_he_walks_without_an_imu_too():
    body = Body(gait.stand())
    assert body.walk(gait.Walk(60), 3.0, imu=False)[0] > 80 and body.max_tilt < 15


@needs_model
@pytest.mark.parametrize("name", gait.MOVES)
def test_everyday_walks_by_name(name):
    body = Body(gait.stand())
    walk = gait.MOVES[name](5)
    forward, left, turned = body.walk(walk, 32.0)
    assert walk.done and body.max_tilt < 15
    got = {"walk": forward, "step": left, "turn": turned}[name.split("_")[0]]
    if name != "step_in_place":  # backward is slow in this model, its servos are soft
        assert got * (-1 if name.endswith(("backward", "right")) else 1) > 5


@needs_model
@pytest.mark.parametrize("slope", [4, -4])
@pytest.mark.parametrize("want", [(-45, 0), (0, 25), (60, 0)])
def test_he_levels_himself_on_a_sloping_floor(want, slope):
    """Degrees, + = the floor rises in front of him, so he hangs back."""
    body = Body(gait.stand())
    g = 9.81 * np.array([0, math.sin(math.radians(slope)), -math.cos(math.radians(slope))])
    Body.model.opt.gravity[:] = g
    try:
        body.move(gait.stand(), 0.5)
        up = -g / 9.81
        body.state = lambda r=Body.state, b=body: r(b) | {"up": tuple(
            np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]]) @ (b.d.xmat[b.torso].reshape(3, 3).T @ up))}
        walk = gait.Walk(*want, seconds=4)
        body.walk(walk, 9.0)
        assert walk.done and body.max_tilt < 15
        assert walk.off_level * slope < 0  # rising floor: toes up, that is, the ankles lean him forward
    finally:
        Body.model.opt.gravity[:] = (0, 0, -9.81)


@pytest.mark.parametrize("lean", [2.0, -2.0, 30.0])
def test_he_moves_over_when_he_leans_to_one_side(lean):
    """Degrees to the left, all the time. A foot that carries too much never comes free of a carpet."""
    walk, up = gait.Walk(turn=15), (-math.cos(math.radians(lean)), math.sin(math.radians(lean)), 0.0)

    def after(seconds, up):
        for _ in range(round(seconds / gait.FRAME_S)):
            walk.step({"up": up, "gyro": (0, 0, 0)}, gait.FRAME_S)
        return walk.off_side

    over = pytest.approx(gait._clip(gait.SPIN.side_level * lean, gait.SIDE_MAX), abs=0.2)
    assert after(1, up) == over
    assert after(20, up) == over  # it does not add up: what looks like a lean may be a sensor that sits crooked
    assert after(10, (-1, 0, 0)) == pytest.approx(0, abs=0.2)


def test_the_ankles_forget_a_slope_that_he_has_turned_away_from():
    """Before the first step he stood on a slope. A quarter of a turn later it no longer tips him forward."""
    walk = gait.Walk(turn=15)

    def after(seconds, forward_deg):
        up = (-math.cos(math.radians(forward_deg)), 0.0, math.sin(math.radians(forward_deg)))
        for _ in range(round(seconds / gait.FRAME_S)):
            walk.step({"up": up, "gyro": (0, 0, 0)}, gait.FRAME_S)
        return walk.off_level

    assert after(gait.STILL_S + gait.FRAME_S, -3) == pytest.approx(-3 - gait.SPIN.level, abs=0.5)
    assert after(4, gait.SPIN.level_at + 4) > -1  # he leans further forward than he does in a turn


def test_a_turn_to_the_left_is_the_mirror_image_of_one_to_the_right():
    """He begins with the foot on the side he turns to. Begun with the other one, turning carried him back."""
    def turning(heading):
        walk, state = gait.Walk(heading=heading), {"up": (-1, 0, 0), "gyro": (0, 0, 0), "heading": 0.0}
        return [walk.start(state)] + [walk.step(state, gait.FRAME_S) for _ in range(round(15 / gait.FRAME_S))]

    def mirrored(pose):
        other = {"left": "right", "right": "left"}
        return {f"{other[side]}_{joint}": deg if joint.endswith("pitch") or joint == "knee" else -deg
                for name, deg in pose.items() for side, joint in [name.split("_", 1)]}

    to_the_left, to_the_right = turning(30), turning(-30)
    assert min(p["left_hip_pitch"] for p in to_the_left) < to_the_left[0]["left_hip_pitch"] - 10  # he does step
    for left, right in zip(to_the_left, to_the_right, strict=True):  # corrections at the end included
        assert mirrored(left) == pytest.approx(right)


def turn(walk, faces, seconds=30):
    """The walk, told that he faces `faces(time)`, until it is done."""
    while not walk.done and walk.time < seconds:
        walk.step({"heading": faces(walk.time)}, gait.FRAME_S)
    return walk


def test_a_turn_that_does_not_get_on_ends_soon():
    """On a slippery floor he once turned for 27 s and only slid downhill."""
    stuck = turn(gait.Walk(heading=60), lambda t: 0.0)
    assert stuck.done and gait.STUCK_S < stuck.time < gait.STUCK_S + 3
    swings = turn(gait.Walk(heading=60), lambda t: 6 * np.sin(8 * t))  # his feet twist in the pile and spring back
    assert swings.done and swings.time < gait.STUCK_S + 5
    slow = turn(gait.Walk(heading=60), lambda t: 3 * t)  # a slow carpet: he gets on, so he goes on
    assert slow.done and slow.turned == pytest.approx(60, abs=gait.TURN_AGAIN)


def test_a_new_heading_gives_him_new_time():
    walk = gait.Walk(heading=20)
    turn(walk, lambda t: 0.0, seconds=gait.STUCK_S - 0.5)
    walk.steer(heading=-90)
    turn(walk, lambda t: 0.0, seconds=2 * gait.STUCK_S - 1)
    assert not walk.ending
    assert turn(walk, lambda t: 0.0).done


@pytest.mark.parametrize("off, again", [(gait.TURN_AGAIN - 1, False), (gait.TURN_AGAIN + 1, True)])
def test_he_corrects_only_what_is_worth_it(off, again):
    """He gets there, and while he puts his feet together the pile turns him back by `off` degrees."""
    walk = gait.Walk(heading=45)
    turn(walk, lambda t: min(45.0, 12 * t) - off * walk.ending)
    assert walk.done and walk._arrived and (walk._tries < gait.TURN_TRIES) == again


def test_heading_wraps_around():
    walk = gait.Walk(heading=20)
    for heading in (175, -178, -170):  # 15 degrees to the left through 180
        walk.step({"heading": heading}, gait.FRAME_S)
    assert walk.turned == pytest.approx(15)


def test_steering_and_time():
    walk = gait.Walk(forward=500, seconds=1.0)
    assert walk.want[0] == gait.WALK.max_forward
    walk.steer(turn=-10)
    assert walk.heading is None and walk.want == [gait.WALK.max_forward, 0, -10]
    for _ in range(90):  # a second of steps, one more to end, and swaying before and after them
        walk.step(None, gait.FRAME_S)
    assert walk.done


# ---- moves ----------------------------------------------------------------------------------------------------------


def test_every_walk_has_its_file():
    assert {m["gait"] for m in FILES.values() if "gait" in m} == set(gait.MOVES)
    assert all(p.stem == m.get("gait", m.get("name")) and m["description"] for p, m in FILES.items())


@pytest.mark.parametrize("name", ["get_up_front", "get_up_back"])
def test_he_can_get_up_with_his_arms_anywhere(name):
    """He may fall while he waves: the first step then waits until every joint can be there."""
    from tonypi.lab import calibration, moves

    move, cal = next(m for p, m in FILES.items() if p.stem == name), calibration.Calibration()
    up = gait.stand() | {"left_shoulder_pitch": -158, "right_shoulder_pitch": -158,
                         "left_elbow": 100, "right_elbow": -100}
    slow, usual = (moves.compile_move(move, cal, dict(zip(range(1, 17), (pose[n] for n in NAMES))))
                   for pose in (up, gait.stand()))
    assert not slow["errors"] and not usual["errors"]
    first, second = (sum(f["ms"] for f in c["frames_deg"]) for c in (slow, usual))
    assert 100 < first - second < 900 and usual["frames_deg"][0]["ms"] <= move["keyframes"][0]["ms"]


def moved(keyframe, move):
    """The joints a keyframe sets."""
    names = list(keyframe["pose"])
    return names + [n.replace("left_", "right_") for n in names] if move.get("symmetric") else names


@pytest.mark.parametrize("path", STANDING, ids=lambda p: p.stem)
def test_shipped_moves_are_safe(path):
    from tonypi.lab import calibration, moves

    move = FILES[path]
    start = dict(zip(range(1, 17), (gait.stand()[n] for n in NAMES)))
    compiled = moves.compile_move(move, calibration.Calibration(), start)
    assert not compiled["errors"]
    if path.stem != "rest":  # whatever follows starts straight: a lean must not grow from move to move
        end = dict(zip(NAMES, (compiled["frames_deg"][-1]["pose"][s] for s in range(1, 17))))
        assert end == pytest.approx(gait.stand(), abs=0.1)
        assert {n for n in NAMES if "hip" in n or "knee" in n or "ankle" in n} <= set(moved(move["keyframes"][0], move))
    if PATH is None:
        return
    body = Body(gait.stand())
    alone, balanced = moves.steering(compiled)
    for frame in compiled["frames_deg"][:alone]:
        body.move(dict(zip(NAMES, (frame["pose"][s] for s in range(1, 17)))), frame["ms"] / 1000)
    if balanced:
        body.walk(balanced, 60)
    assert body.max_tilt < compiled["move"]["limits"]["max_tilt_deg"] and body.tilt() < 8
    assert np.hypot(*(body.where() - body.start)[:2]) < 15
