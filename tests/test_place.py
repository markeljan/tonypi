"""He sees where he stands (tonyd/place.py): drawn carpets through his own lens."""

import itertools
import math
import time

import numpy as np
import pytest
from conftest import until

from tonypi.core import bus
from tonypi.core.feed import EyeWriter, Frame
from tonypi.tonyd import place
from tonypi.tonyd.leash import At, Leash, Step
from tonypi.tonyd.place import MISSES, SURE, Exposure, Places, between, floor, seen_from

cv2 = pytest.importorskip("cv2")
HERE = At()
STRAIGHT = dict(place.gait.stand(), **{f"{side}_{j}": a for side in ("left", "right")  # a stance somebody has shown him
                                       for j, a in (("hip_pitch", 3.0), ("knee", 12.0), ("ankle_pitch", -10.0))})


class Carpet:
    """A floor without end, 4 mm to a pixel, as he sees it from where he stands."""

    def __init__(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        rough = sum(cv2.GaussianBlur(rng.normal(size=(1024, 1024)).astype(np.float32), (0, 0), s) * s for s in (0.7, 2, 6))
        self.wool = np.clip(130 + 25 * rough / rough.std(), 0, 255).astype(np.uint8)
        pixels = np.stack(np.meshgrid(np.arange(640.0), np.arange(480.0)), -1).reshape(-1, 2)
        self.rays, self.rng = place.neck.Lens.load().rays(pixels), rng

    def seen(self, at: At, lean: float = 0.0, light: float = 1.0, head=(0.0, 0.0), joints=None,
             noise: float = 4.0) -> tuple[np.ndarray, tuple]:
        """The picture, and what his balance sensor says when he leans forward so many degrees."""
        up = (-math.cos(math.radians(lean)), 0.0, math.sin(math.radians(lean)))  # as the board has its axes
        rays, lens = self.rays @ (place.neck.attitude(up) @ place.neck.axes(*head)).T, seen_from(up, *head, joints)
        far = np.where(rays[:, 2] < -0.02, -lens[2] / np.minimum(rays[:, 2], -0.02), 0.0)
        ahead, left = far * rays[:, 0] + lens[0], far * rays[:, 1] + lens[1]
        c, s = math.cos(math.radians(at.turned)), math.sin(math.radians(at.turned))
        x, y = at.x + c * ahead - s * left, at.y + s * ahead + c * left
        u, v = ((k / 0.004 % 1023).astype(np.float32).reshape(480, 640) for k in (x, y))
        grey = np.where(far.reshape(480, 640) > 0, cv2.remap(self.wool, u, v, cv2.INTER_LINEAR), 220)
        noisy = light * cv2.GaussianBlur(grey.astype(np.float32), (0, 0), 0.8) + self.rng.normal(0, noise, grey.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)[..., None].repeat(3, 2), up


@pytest.fixture(scope="module")
def carpet():
    return Carpet(1)


def near(a: At, b: At, cm: float = 2.0, deg: float = 1.0) -> bool:
    return 100 * math.dist(a[:2], b[:2]) < cm and abs(a.turned - b.turned) < deg


def test_a_way_there_and_back():
    a, way = At(0.1, -0.2, 90.0), At(0.05, 0.02, -30.0)
    assert np.allclose(a.then(way), (0.08, -0.15, 60.0)) and np.allclose(a.then(way).since(a), way)


@pytest.mark.parametrize("there", [At(0.0, 0.0, 0.0), At(-0.12, 0.05, 12.0), At(0.2, -0.1, -35.0), At(0.0, 0.03, 45.0)])
def test_he_sees_how_far_he_has_come(carpet, there):
    head = -8.0, 5.0
    before, now = floor(*carpet.seen(HERE)), floor(*carpet.seen(there, lean=2.0, light=0.8, head=head), *head)
    got, points = between(before, now, there.turned + 3)  # the gyro is a little off
    assert near(got, there) and points > 60


def test_with_straight_knees_he_sees_the_same_carpet_from_higher_up(carpet):
    there = At(-0.05, 0.03, 20.0)
    before, (picture, up) = floor(*carpet.seen(HERE)), carpet.seen(there, lean=-5.0, joints=STRAIGHT)
    got, points = between(before, floor(picture, up, joints=STRAIGHT), 20.0)
    assert near(got, there, cm=1.0) and points > 60
    # in the stand his hips are as far back as with straight knees, only 12 mm lower
    assert seen_from(up, joints=STRAIGHT) - seen_from((-1, 0, 0)) == pytest.approx((0.0, 0.0, 0.012), abs=0.003)


def test_where_his_lens_is_fits_the_model():
    """The same legs in MuJoCo: from the middle between his soles to the axis his head nods about."""
    mujoco = pytest.importorskip("mujoco")
    from tonypi.lab.joints import JOINTS
    from tonypi.lab.model import repository
    from tonypi.motion import body_model

    if not (path := repository() / "model" / "scene.xml").exists():
        pytest.skip("the model is not here")
    m = body_model.load_model(path)
    for joints in (place.gait.stand(), STRAIGHT):
        d = mujoco.MjData(m)
        for j in JOINTS.values():
            d.joint(j.sim).qpos[:] = math.radians(joints[j.name])
        mujoco.mj_kinematics(m, d)
        x, y, z = d.joint("head_tilt").xanchor - (d.site("l_ankle_roll_site").xpos + d.site("r_ankle_roll_site").xpos) / 2
        assert seen_from((-1, 0, 0), joints=joints) == pytest.approx((-y + 0.028, x, z + 0.013), abs=0.003)


def test_a_full_circle_is_a_full_circle(carpet):
    before, now = floor(*carpet.seen(HERE)), floor(*carpet.seen(At(0.03, 0.0, 5.0)))
    for turned in (-355.0, 5.0, 365.0):
        assert near(between(before, now, turned)[0], At(0.03, 0.0, turned))


def test_he_does_not_take_another_carpet_for_his(carpet):
    his, other = floor(*carpet.seen(HERE)), floor(*Carpet(2).seen(HERE))
    assert between(his, other, 0.0) is None and between(his, his, 40.0) is None  # nor his own where the gyro says no


def test_in_the_dark_and_on_a_floor_without_a_pattern_he_sees_nothing(carpet):
    dark, up = carpet.seen(HERE, light=0.03)
    assert floor(dark, up) is None and floor(np.full_like(dark, 128), up) is None


@pytest.fixture
def leash(tmp_path):
    return Leash(tmp_path / "tether.json", tmp_path / "leash.json")


def test_what_he_sees_puts_his_reckoning_right(carpet, leash):
    places, really = Places(leash), HERE
    assert places.due and places.look(*carpet.seen(really)) is None and not places.due  # the first place he knows
    for k in range(8):  # each turn carries him 5 cm further back than he reckons
        way = 1 if k % 4 in (0, 3) else -1
        leash.moved(Step(turn_deg=12.0 * way), 3, 6.0, True, 36.0 * way)
        really = really.then(At(0.0, 0.0, 36.0 * way)).then(At(-0.05 if k < 4 else 0.05, 0.01, 0.0))
        assert places.due
        got = places.look(*carpet.seen(really, lean=k % 3))
        assert got["off_cm"] > 3 and near(leash.at, really) and leash.walked <= 3 and not places.due
    assert 2 < len(places.known) < 9


def test_set_down_by_hand_he_begins_anew(carpet, leash):
    places = Places(leash)
    places.look(*carpet.seen(HERE))
    leash.moved(Step(0.05), 4, 4.0, True, 0.0)
    leash.reset()
    assert places.due and places.look(*carpet.seen(At(1.0, 1.0, 120.0))) is None
    assert leash.at == HERE and len(places.known) == 1
    leash.moved(Step(0.05), 2, 2.0, True, 0.0)
    places.look(*carpet.seen(At(1.0, 1.0, 120.0).then(At(0.13, 0.0, 0.0))))
    assert near(leash.at, At(0.13, 0.0, 0.0))


def test_when_he_has_not_moved_himself_he_is_where_the_carpet_says(carpet, leash):
    """Somebody has pushed him: that may be far, but another carpet, or somebody in front of him, is not enough for it."""
    places, there = Places(leash), At(-0.45, 0.1, 5.0)
    places.look(*carpet.seen(HERE))
    known = places.known[:]
    assert places.look(*Carpet(3).seen(there), pushed=True) is None and leash.at == HERE
    leash.turned = 4.0  # that much his gyro has felt
    places.known = known[:]
    assert places.look(*carpet.seen(there)) is None and near(leash.at, At(0.0, 0.0, 4.0))  # after a step so much is a mistake
    places.known = known
    assert places.look(*carpet.seen(there), pushed=True)["off_cm"] == pytest.approx(46, abs=2) and near(leash.at, there)


def test_what_lies_in_front_of_him_now_does_not_carry_him_off(carpet, leash):
    """Somebody has put another carpet there. He goes by his steps, and knows the old place no more after a while."""
    places, other = Places(leash), Carpet(3)
    places.look(*carpet.seen(HERE))
    old = places.known[0]
    for _ in range(MISSES):
        leash.moved(Step(turn_deg=12.0), 1, 2.0, True, 4.0)
        places.look(*other.seen(leash.at))
    assert near(leash.at, At(0.0, 0.0, 4.0 * MISSES)) and old.missed and len(places.known) > 1
    leash.moved(Step(0.05), 1, 2.0, True, 0.0)
    assert places.look(*other.seen(At(0.08, 0.0, 16.0)))["points"] > 60  # now he knows that one
    assert leash.at.x == pytest.approx(0.08, abs=0.02)


def test_in_the_dark_he_looks_longer(carpet, leash, tmp_path):
    """One picture is mostly noise then. So he lays up to twelve on top of each other, as long as he and his head stay still."""
    places, long, frames, there = Places(leash), Exposure(), itertools.count(1), At(-0.06, 0.04, 0.0)

    def looks(at: At, light: float, lean: float = 0.0, head: float = 0.0):
        i = next(frames)
        picture, up = carpet.seen(at, lean, light, (0.0, head), noise=8)
        return long.add(Frame(picture, 0.0, i * 0.17, i, "head", {"head_deg": {"pan": 0.0, "tilt": head}}), up), up

    assert looks(HERE, 1.0)[0] is not None  # by day one is enough
    seen = [looks(HERE, 0.12) for _ in range(12)]
    assert [grey is None for grey, _ in seen] == [True] * 11 + [False]
    places.look(*seen[-1])
    for bad in ({"lean": 1.0}, {"head": -4.0}):  # he sways, or looks elsewhere: from the beginning
        assert all(looks(there, 0.12)[0] is None for _ in range(8)) and looks(there, 0.12, **bad)[0] is None
        next(frames)
    seen = [looks(there, 0.12) for _ in range(12)]
    assert [grey is None for grey, _ in seen] == [True] * 11 + [False]
    assert places.look(*seen[-1])["points"] > SURE and near(leash.at, there)
    one = Places(Leash(tmp_path / "other.json", tmp_path / "another.json"))
    one.look(*carpet.seen(HERE, light=0.12, noise=8))
    assert one.look(*carpet.seen(there, light=0.12, noise=8)) is None


def test_he_looks_once_he_stands_still_after_a_step(tony, carpet):
    placed = bus.subscribe("placed")
    eye, d = EyeWriter("head", 640, 480), tony.d
    tony.c.call("tether", reset=True)
    until(lambda: not tony.c.state()["tether"]["looking"])  # no picture yet: he doesn't wait for one
    picture = carpet.seen(HERE)[0]

    def look():
        eye.write(picture, meta={"head_deg": {"pan": 0.0, "tilt": 0.0}})
        return d.places.known and not d.places.due

    until(look, 5, 0.05)  # but looks when it comes
    assert len(d.places.known) == 1 and placed.get(timeout=0.1) is None  # that is the place he knows
    tony.c.run("walk_forward", 2)
    assert tony.c.state()["tether"]["looking"] and tony.c.state()["tether"]["ahead_cm"] == 10
    picture = carpet.seen(At(0.06, 0.01, 0.0))[0]
    until(look, 5, 0.05)
    told, now = placed.get(timeout=1).data, tony.c.state()["tether"]
    assert told["job"] and told["points"] > 60 and told["off_cm"] == pytest.approx(4.1, abs=1.5)
    assert now["ahead_cm"] == pytest.approx(6, abs=1.5) and now["walked"] <= 1 and not now["looking"]
    eye.close()


def test_he_notices_that_somebody_has_pushed_him_over_the_carpet(tony, carpet, monkeypatch):
    monkeypatch.setattr("tonypi.tonyd.server.LOOK_SHAKEN_S", 0.3)
    felt, placed = bus.subscribe("felt"), bus.subscribe("placed")
    eye, d, senses = EyeWriter("head", 640, 480), tony.d, tony.d.body.senses

    def looks(there: At, hands: bool = True):
        picture, last = carpet.seen(there)[0], d.looked
        if hands:  # too soft for Touch
            senses.still_since = time.monotonic()
        until(lambda: eye.write(picture, meta={"head_deg": {"pan": 0.0, "tilt": 0.0}}) and d.looked != last, 5, 0.05)

    looks(HERE)
    looks(At(0.02, 0.01, 0.0))  # so far he sways
    assert felt.get(timeout=0.1) is None
    looks(At(-0.13, 0.03, 0.0))
    told = felt.get(timeout=1)
    assert told.topic == "felt.slid" and told.data["text"].startswith("Someone moved me 1") and told.data["text"].endswith(" cm back.")
    assert near(d.leash.at, At(-0.13, 0.03, 0.0))
    time.sleep(0.2)  # that picture is old now
    tony.c.run("walk_forward", 1)
    looks(At(-0.05, 0.03, 0.0), hands=False)  # his own step
    assert felt.get(timeout=0.1) is None and placed.get(timeout=1)
    eye.close()


def test_hands_that_turn_him_wind_his_cables_too(tony):
    until(lambda: tony.d.leash.heading is not None)
    was = tony.d.leash.turned
    tony.d.body.senses.heading += 70.0
    until(lambda: tony.d.leash.turned == pytest.approx(was + 70, abs=3))
    time.sleep(0.3)
    assert tony.d.leash.turned == pytest.approx(was + 70, abs=3)  # counted once


def test_when_looking_fails_his_motors_still_go_off(tony, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("no such picture")

    monkeypatch.setattr(tony.d.places, "look", broken)
    eye = EyeWriter("head", 64, 48)
    tony.c.run("walk_forward", 1)
    until(lambda: eye.write(np.zeros((48, 64, 3), np.uint8)) and not tony.d.places.due, 5, 0.05)
    until(lambda: not any(tony.puppet.servos.on.values()), 5)
    eye.close()
