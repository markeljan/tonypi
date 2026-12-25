"""He looks around with his head or his whole body (motion/around.py): where he sees things, the wide picture, and who
ends it."""

import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import until

from tonypi.core import bus
from tonypi.core.client import BodyClient, BodyError
from tonypi.motion import around, neck
from tonypi.motion.around import GLANCES, NEAR_DEG, STOPS, View, bearing, face, look_around, pixels, turn_by, wide

cv2 = pytest.importorskip("cv2")
from test_camera_head import heads, watching  # noqa: E402, F401  (a fixture)
from test_neck import ROOM  # noqa: E402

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


def camera(tilt, pan=0.0):
    """The camera's axes in his torso, as rows: right, down, ahead."""
    return (turned("z", pan) @ turned("x", -tilt) @ np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]]).T).T


STANDS = [(0, 0, 0, 0, 0), (40, 0, 0, 0, 0), (0, 8, 0, 0, 0), (0, 0, 8, 0, 0), (0, 0, 0, 15, 0), (0, 0, 0, 0, 16),
          (-35, 5, -6, -20, 0), (12, 6, -4, 5, -16)]


@pytest.mark.parametrize("heading, forward, left, tilt, pan", STANDS)
def test_he_knows_where_in_his_picture_a_direction_is(heading, forward, left, tilt, pan):
    torso, up = body(heading, forward, left)
    assert (up[2] > 0) == (forward > 0) and (up[1] > 0) == (left > 0)  # as his sensor says it (motion/balance.felt)
    heading += pan
    view = View(BLANK, heading, up, tilt, pan)
    for to_left, above in ((heading, 0), (heading + 25, 10), (heading - 20, -8)):
        a, e = math.radians(to_left), math.radians(above)
        there = np.array([math.cos(e) * math.sin(a), -math.cos(e) * math.cos(a), math.sin(e)])  # he began facing -y
        x, y, z = camera(tilt, pan) @ torso.T @ there
        lens, bent = around._lens()
        (want,), _ = cv2.projectPoints(np.array([[x, y, z]]), np.zeros(3), np.zeros(3), lens, bent)
        u, v, seen = pixels(view, np.array(float(to_left)), np.array(float(above)))
        assert seen and (float(u), float(v)) == pytest.approx(tuple(want.ravel()), abs=0.5)
        assert heading + bearing(float(u) / 640, view, float(v) / 480) == pytest.approx(to_left, abs=0.2)


def picture(heading, forward, left, tilt=0.0, pan=0.0):
    """What he sees in a dark room with a red post straight ahead of where he began, a green one 50 degrees to the left
    and a blue one 50 to the right, and a white line on the horizon."""
    torso, up = body(heading, forward, left)
    u, v = np.meshgrid(np.arange(640, dtype=np.float32), np.arange(480, dtype=np.float32))
    flat = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2), *around._lens()).reshape(480, 640, 2)
    there = np.dstack([flat, np.ones((480, 640))]) @ camera(tilt, pan) @ torso.T
    a = np.degrees(np.arctan2(there[..., 0], -there[..., 1]))
    e = np.degrees(np.arctan2(there[..., 2], np.hypot(there[..., 0], there[..., 1])))
    bgr = BLANK.copy()
    bgr[np.abs(e) < 0.6] = 255
    for deg, color in ((0, (0, 0, 255)), (50, (0, 255, 0)), (-50, (255, 0, 0))):
        bgr[np.abs(a - deg) < 1.5] = color
    return View(bgr, heading + pan, up, tilt, pan)


BY_BODY = [(2, 3, 0), (42, 1, 5), (-37, 6, -4, 5.0)]
BY_HEAD = [(1, 5, 2, 4.0), (1, 4, 2, 4.0, 16.0), (0, 5, 1, 4.0, -16.0)]


@pytest.mark.parametrize("stands, left", [(BY_BODY, 42), (BY_HEAD, 17)])
def test_the_wide_picture_is_straight_and_its_scale_is_right(stands, left):
    out = wide([picture(*how) for how in stands])
    column = lambda deg: round((left + around.SIDE_DEG - deg) * around.PX_PER_DEG)  # noqa: E731
    room = out[around.SCALE_PX:]
    lines = np.flatnonzero((room[:, column(25)] > 200).all(-1))  # the horizon, halfway between two posts
    assert 3 <= len(lines) <= 10
    for deg, channel in ((0, 2), (50, 1), (-50, 0)):
        for row in (lines[0] - 60, lines[-1] + 60):
            post = np.flatnonzero(room[row, :, channel] > 150)
            assert len(post) and abs(post.mean() - column(deg)) < 4
    assert (out[:around.SCALE_PX] > 200).mean() > 0.8  # the scale


class Body:
    """Turns, but never quite as far as it should. Its neck is switched off."""

    def __init__(self, per_count=11.0, refuse=(), stop_at=None, tilt=1.0):
        self.heading, self.per_count, self.refuse, self.stop_at, self.did = 100.0, per_count, refuse, stop_at, []
        self.tilt, self.jobs, self.tonyd = tilt, 6, self

    def now(self):
        return SimpleNamespace(heading=self.heading, up=(-1.0, 0.0, 0.0), tilt=self.tilt, head=(0.0, 0.0), job=0)

    def state(self):
        return {"head": {"locked": {"pan": "switched off"}}}

    def act(self, move, count, wait, hold_s):
        if move in self.refuse:
            raise BodyError("the cable is too short")
        self.jobs += 1
        if move in ("stand", "ready"):
            self.tilt = 1.0
            return {"id": self.jobs, "state": "done"}
        self.did.append((move, count))
        if len(self.did) == self.stop_at:
            return {"id": self.jobs, "state": "cancelled"}
        self.heading += self.per_count * count * (1 if move == "turn_left" else -1)
        return {"id": self.jobs, "state": "done"}


class Nodding(Body):
    """Its neck may turn. why: what the neck says when it is asked to look to the right."""

    def __init__(self, why="", pan=0.0, **how):
        super().__init__(**how)
        self.why, self.pan, self.looks, self.goal, self.busy = why, pan, [], pan, False

    def now(self):
        return SimpleNamespace(**vars(super().now()) | {"head": (self.pan, 0.0), "busy": self.busy})

    def state(self):
        return {"head": {"locked": {}, "goal_deg": {"pan": self.goal, "tilt": 0.0}}}

    def look(self, pan):
        self.looks.append(pan)
        self.goal = pan
        self.pan, why = (self.pan, self.why) if self.why and pan < 0 else (pan, "")
        bus.publish("looked", {"ok": not why, "pan": self.pan, "tilt": 0.0, "why": why})
        return {"pan": float(pan), "tilt": 0.0}


@pytest.fixture
def views(monkeypatch):
    monkeypatch.setattr(around, "QUIET_S", 0.0)
    monkeypatch.setattr(around.Turning, "_seen", lambda self: View(BLANK, self.heading + self.pan, pan=self.pan))


def test_his_head_alone_looks_around_and_no_foot_moves(views):
    body = Nodding()
    got = look_around(body)
    assert got.why is None and body.looks == [*GLANCES, 0.0] and not body.did and body.jobs == 6
    assert [v.heading for v in got.views] == [v.pan for v in got.views] == list(GLANCES)
    body = Nodding(tilt=88.0)
    assert look_around(body).why is None and body.jobs == 7 and not body.did  # lying he gets up first
    body = Nodding()
    assert look_around(body, STOPS).why is None and body.did and not body.looks  # with all of him when asked for it


def test_he_shows_what_he_saw_when_his_neck_gives_up(views):
    body = Nodding(neck.RESTLESS)
    got = look_around(body)
    assert got.why == neck.RESTLESS and [v.pan for v in got.views] == [0, 16] and body.looks == [*GLANCES, 0.0]
    body = Nodding("stopped")
    got = look_around(body)
    assert "told to stop" in got.why and len(got.views) == 2 and body.looks == list(GLANCES)  # and he stays like that


def test_he_faces_somebody_with_his_body_and_looks_ahead_again(views):
    body = Nodding(pan=16.0)  # he was asked to look to the left, and sees them in the middle of his picture
    got = face(body, lambda jpeg: 1 / 0, x=0.5)
    assert got.found and abs(body.heading - 116) < NEAR_DEG and body.did and body.looks == [0.0]


@pytest.fixture
def in_a_room(watching, monkeypatch):  # noqa: F811
    """The real daemon and the real neck; the camera sees a painted room."""
    for name, quicker in (("STEP_MS", 60), ("SETTLE_S", 0.12), ("REST_S", 0.2)):
        monkeypatch.setattr(neck, name, quicker)
    client = BodyClient(str(watching.d.run_dir / "tonyd.sock"))
    until(client.now)
    yield watching, client
    client.close()


def test_the_picture_he_makes_with_his_neck_is_the_room(in_a_room):
    tony, client = in_a_room
    got = look_around(client)
    assert got.why is None and [v.pan for v in got.views] == pytest.approx(GLANCES, abs=1.2)
    pans = [(us[2] - neck.CENTRE_US["pan"]) / neck.US_PER_DEG for us in heads(tony) if 2 in us]
    assert max(map(abs, pans)) < 17 and max(map(abs, np.diff([0, *pans]))) < neck.STEP_DEG + 0.1 and abs(pans[-1]) < 1.2
    assert not tony.moves()
    room = cv2.cvtColor(got.wide, cv2.COLOR_BGR2GRAY)[around.SCALE_PX:]
    first = max(v.heading for v in got.views) + around.SIDE_DEG
    left = np.tile(first - np.arange(room.shape[1]) / around.PX_PER_DEG, (room.shape[0], 1)).astype(np.float32)
    off = []
    for top in np.arange(around.UP_DEG, 0, -1 / around.PX_PER_DEG):  # it begins where most of the width is seen
        up = np.tile(top - np.arange(room.shape[0])[:, None] / around.PX_PER_DEG, (1, room.shape[1])).astype(np.float32)
        real = cv2.remap(ROOM, 1800 - 10 * left, 900 - 10 * up, cv2.INTER_LINEAR)
        off.append(np.abs(real - room.astype(float)).mean())
    assert min(off) < 12 < 30 < np.median(off)


def test_another_wish_for_his_head_ends_it_and_so_does_a_stop(in_a_room):
    tony, client = in_a_room

    def meanwhile(do):
        until(lambda: client.now().head[0] > 9, 20)  # on his way to the left
        do()

    for do, why in ((lambda: client.look(tilt=10), "look somewhere else"), (lambda: client.stop(latch=True), "stop")):
        client.look(0, 0)
        until(lambda: abs(client.now().head[0]) < 1, 20)
        other = threading.Thread(target=meanwhile, args=(do,))
        other.start()
        got = look_around(client)
        other.join()
        assert why in got.why and len(got.views) <= 2 and not tony.moves()  # 2 when that was his last step to the left
    assert client.now().head[0] > 5  # a stop is a stop: he does not look ahead again first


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
    assert around.Turning(body).view().heading == 1.5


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


@pytest.mark.parametrize("deg", [25, 90, -100, 230])
@pytest.mark.parametrize("per_count", [7.0, 15.0])
def test_he_turns_as_far_as_he_is_told(deg, per_count):
    body = Body(per_count)
    turned, why = turn_by(body, deg)
    assert why is None and abs(turned - deg) < NEAR_DEG and body.heading == pytest.approx(100 + turned, abs=0.1)
    assert max(count for _, count in body.did) <= around.MOST  # in between somebody else has a say
    assert turn_by(body, 5) == (0, None)  # closer than he can turn


def test_he_says_why_he_did_not_turn_all_the_way():
    assert turn_by(Body(refuse=("turn_left",)), 60) == (0, "the cable is too short")
    turned, why = turn_by(Body(stop_at=2), 90)
    assert turned == 44 and "cancelled" in why
    slides = Body(per_count=2.0)  # his feet slide back, and he would turn for ever
    assert turn_by(slides, 90) == (8.0 * around.TRIES, "my feet slip on this floor, and I don't get round")
    assert turn_by(downhill := Body(per_count=-9.0), 90)[0] == -36 and len(downhill.did) == 1  # the wrong way


class Room:
    """People at these degrees from where he began. He sees 40 to each side."""

    def __init__(self, body, **people):
        self.body, self.looks = body, 0
        self.people = {float(deg[1:]) * (1 if deg[0] == "l" else -1): what for deg, what in people.items()}

    def __call__(self, jpeg):
        self.looks += 1
        assert jpeg.startswith(b"\xff\xd8")
        off = {deg - (self.body.heading - 100): what for deg, what in self.people.items()}
        x = lambda deg: float(pixels(View(BLANK, 0.0), np.array(deg), np.array(0.0))[0]) / 640  # noqa: E731
        return SimpleNamespace(people=[what | {"x": x(deg)} for deg, what in off.items() if abs(deg) < 40])


@pytest.mark.parametrize("where, looks", [("l0", 1), ("l33", 1), ("r38", 1), ("l70", 2), ("r90", 3)])
def test_he_turns_to_whoever_is_there(views, where, looks):
    body = Body()
    room = Room(body, **{where: {"facing": False, "distance_m": 2.0}})
    got = face(body, room)
    assert got.found and got.why is None and got.person["distance_m"] == 2.0 and room.looks == looks
    assert abs(body.heading - 100 - next(iter(room.people))) < NEAR_DEG
    assert got.turned_deg == pytest.approx(body.heading - 100, abs=0.1)


def test_he_prefers_who_looks_at_him_and_then_who_is_near(views):
    body = Body()
    away, near, far = {"facing": False, "distance_m": 0.5}, {"facing": True, "distance_m": 1.0}, {"facing": True}
    assert face(body, Room(body, l30=away, r30=near, l5=far)).person["distance_m"] == 1.0
    assert abs(body.heading - 70) < NEAR_DEG


def test_nobody_there_and_he_turns_back(views):
    body = Body()
    got = face(body, Room(body))
    assert not got.found and got.why is None and abs(got.turned_deg) < NEAR_DEG
    body = Body(refuse=("turn_left",))  # the cable: he looks to the other side all the same
    got = face(body, Room(body, r60={}))
    assert got.found and got.why is None and abs(got.turned_deg + 60) < NEAR_DEG


def test_he_need_not_look_when_somebody_knows_where(views):
    body = Body()
    got = face(body, lambda jpeg: 1 / 0, x=0.05)
    assert got.found and abs(got.turned_deg - bearing(0.05)) < NEAR_DEG and got.turned_deg > 25


def test_lying_he_gets_up_before_he_looks(views):
    body = Body(tilt=88.0)
    face(body, lambda jpeg: SimpleNamespace(people=[{"x": 0.5}] if body.tilt < 20 else []))
    assert body.jobs == 7 and not body.did


def test_what_he_did_just_before_is_nothing_else_to_do(views):
    """tonyd answers whoever waits for a move first, and tells everybody else that it is over a moment later."""
    body = Body()

    def look(jpeg):
        bus.publish("moved", {"move": "wave", "job": 6, "t_start": time.time() - 5})
        return SimpleNamespace(people=[{"x": 0.0}])

    got = face(body, look)
    assert got.found and got.why is None and body.did


def test_something_else_to_do_meanwhile_ends_it(views):
    """While somebody with eyes thinks about the picture, he is asked to wave: no turn may take over from that."""
    body = Body()

    def look(jpeg):
        body.jobs += 1
        bus.publish("moved", {"move": "wave", "job": body.jobs})
        return SimpleNamespace(people=[{"x": 0.0}])

    got = face(body, look)
    assert got.found and got.turned_deg == 0 and not body.did and "something else" in got.why
    body = Body(stop_at=1)
    room = Room(body, l70={})
    got = face(body, room)
    assert not got.found and "cancelled" in got.why and len(body.did) == 1 and room.looks == 1
