"""He looks around with his whole body (motion/around.py): where he sees things, the wide picture, and who ends it."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from tonypi.core.client import BodyError
from tonypi.motion import around
from tonypi.motion.around import View, look_around, pixels, wide

cv2 = pytest.importorskip("cv2")
BLANK = np.zeros((480, 640, 3), np.uint8)


def turned(axis, deg):
    """A rotation matrix, counterclockwise about x, y or z."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def body(heading, forward, left):
    """How his torso stands in the room (x to his left, y behind him, z up), and which way is up for his sensor board
    (x down, y right, z backward)."""
    torso = turned("z", heading) @ turned("x", forward) @ turned("y", left)
    x, y, z = torso.T @ (0, 0, 1)
    return torso, (-z, -x, y)


def camera(tilt):
    """The camera's axes in his torso, as rows: right, down, ahead."""
    return (turned("x", -tilt) @ np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]]).T).T


STANDS = [(0, 0, 0, 0), (40, 0, 0, 0), (0, 8, 0, 0), (0, 0, 8, 0), (0, 0, 0, 15), (-35, 5, -6, -20)]


@pytest.mark.parametrize("heading, forward, left, tilt", STANDS)
def test_he_knows_where_in_his_picture_a_direction_is(heading, forward, left, tilt):
    torso, up = body(heading, forward, left)
    assert (up[2] > 0) == (forward > 0) and (up[1] > 0) == (left > 0)  # as his sensor says it (motion/balance.felt)
    view = View(BLANK, heading, up, tilt)
    for to_left, above in ((heading, 0), (heading + 25, 10), (heading - 20, -8)):
        a, e = math.radians(to_left), math.radians(above)
        there = np.array([math.cos(e) * math.sin(a), -math.cos(e) * math.cos(a), math.sin(e)])  # he began facing -y
        x, y, z = camera(tilt) @ torso.T @ there
        lens, bent = around._lens()
        (want,), _ = cv2.projectPoints(np.array([[x, y, z]]), np.zeros(3), np.zeros(3), lens, bent)
        u, v, seen = pixels(view, np.array(float(to_left)), np.array(float(above)))
        assert seen and (float(u), float(v)) == pytest.approx(tuple(want.ravel()), abs=0.5)


def picture(heading, forward, left, tilt=0.0):
    """What he sees in a dark room with a red post straight ahead of where he began, a green one 50 degrees to the left
    and a blue one 50 to the right, and a white line on the horizon."""
    torso, up = body(heading, forward, left)
    u, v = np.meshgrid(np.arange(640, dtype=np.float32), np.arange(480, dtype=np.float32))
    flat = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2), *around._lens()).reshape(480, 640, 2)
    there = np.dstack([flat, np.ones((480, 640))]) @ camera(tilt) @ torso.T
    a = np.degrees(np.arctan2(there[..., 0], -there[..., 1]))
    e = np.degrees(np.arctan2(there[..., 2], np.hypot(there[..., 0], there[..., 1])))
    bgr = BLANK.copy()
    bgr[np.abs(e) < 0.6] = 255
    for deg, color in ((0, (0, 0, 255)), (50, (0, 255, 0)), (-50, (255, 0, 0))):
        bgr[np.abs(a - deg) < 1.5] = color
    return View(bgr, heading, up, tilt)


def test_the_wide_picture_is_straight_and_its_scale_is_right():
    out = wide([picture(2, 3, 0), picture(42, 1, 5), picture(-37, 6, -4, 5.0)])
    column = lambda deg: round((42 + around.SIDE_DEG - deg) * around.PX_PER_DEG)  # noqa: E731
    room = out[around.SCALE_PX:]
    lines = np.flatnonzero((room[:, column(25)] > 200).all(-1))  # the horizon, halfway between two posts
    assert 3 <= len(lines) <= 10
    for deg, channel in ((0, 2), (50, 1), (-50, 0)):
        for row in (lines[0] - 60, lines[-1] + 60):
            post = np.flatnonzero(room[row, :, channel] > 150)
            assert len(post) and abs(post.mean() - column(deg)) < 4
    assert (out[:around.SCALE_PX] > 200).mean() > 0.8  # the scale


class Body:
    """Turns, but never quite as far as it should."""

    def __init__(self, per_count=11.0, refuse=(), stop_at=None):
        self.heading, self.per_count, self.refuse, self.stop_at, self.did = 100.0, per_count, refuse, stop_at, []

    def now(self):
        return SimpleNamespace(heading=self.heading, up=(-1.0, 0.0, 0.0))

    def act(self, move, count, wait):
        if move == "stand":
            return {"state": "done"}
        if move in self.refuse:
            raise BodyError("the cable is too short")
        self.did.append((move, count))
        if len(self.did) == self.stop_at:
            return {"state": "cancelled"}
        self.heading += self.per_count * count * (1 if move == "turn_left" else -1)
        return {"state": "done"}


@pytest.fixture
def views(monkeypatch):
    monkeypatch.setattr(around, "_view", lambda body, turned: View(BLANK, turned()))


@pytest.mark.parametrize("per_count", [7.0, 11.0, 15.0])
def test_he_sees_every_side_and_ends_where_he_began(views, per_count):
    body = Body(per_count)
    got = look_around(body)
    assert got.why is None
    assert [v.heading for v in got.views] == pytest.approx(around.STOPS, abs=around.NEAR_DEG)
    assert abs(got.heading) < around.NEAR_DEG and abs(body.heading - 100) < around.NEAR_DEG
    assert len(body.did) <= 10


def test_a_picture_belongs_to_where_he_looks_when_it_is_taken(monkeypatch):
    body = Body()

    class Eye:
        def __init__(self, name):
            pass

        def latest(self):
            body.heading += 1.5  # he goes on turning a little while he settles
            return SimpleNamespace(mono=math.inf, meta={}, bgr=BLANK)

    monkeypatch.setattr(around, "Eye", Eye)
    monkeypatch.setattr(around, "QUIET_S", 0.0)
    assert around._view(body, lambda: body.heading - 100).heading == 1.5


def test_a_stop_ends_it_at_once(views):
    body = Body(stop_at=2)
    got = look_around(body)
    assert len(body.did) == 2 and "cancelled" in got.why
    assert len(got.views) == 2 and got.wide is not None  # ahead and to the left; on the way to the right he was stopped


def test_without_room_on_one_side_he_shows_what_he_saw_and_turns_back(views):
    body = Body(refuse=("turn_right",))
    got = look_around(body, stops=(0, -40))
    assert "cable" in got.why and len(got.views) == 1 and not body.did
    body = Body()

    def nobody_sees_me():
        if len(body.did) == 1:
            raise BodyError("the desk camera does not see me")

    got = look_around(body, may_turn=nobody_sees_me)
    assert "desk camera" in got.why and len(body.did) == 1
