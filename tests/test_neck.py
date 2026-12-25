"""The careful neck, against a fake head in a painted room: exact pictures for any angle, and servos that misbehave."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from tonypi.motion import neck  # noqa: E402

LENS = neck.Lens.load()
W, H = 640, 480


def room(seed=0, blobs=900):
    """Everything around Tony as an equirectangular picture, 10 pixels a degree."""
    rng = np.random.default_rng(seed)
    img = np.full((1800, 3600), 120, np.uint8)
    for _ in range(blobs):
        x, y, w, h = rng.integers(0, 3600), rng.integers(300, 1500), rng.integers(8, 90), rng.integers(8, 90)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), int(rng.integers(20, 235)), -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


ROOM = room()
RAYS = LENS.rays(np.stack(np.meshgrid(np.arange(W), np.arange(H)), -1).reshape(-1, 2))


def view(pan, tilt, world=ROOM):
    d = RAYS @ neck.axes(pan, tilt).T
    u = (1800 - np.degrees(np.arctan2(d[:, 1], d[:, 0])) * 10) % 3600
    v = 900 - np.degrees(np.arcsin(np.clip(d[:, 2], -1, 1))) * 10
    return cv2.remap(world, u.reshape(H, W).astype(np.float32), v.reshape(H, W).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_WRAP)


class Head:
    """PWM servos: go where they are told, unless `fault` says otherwise. The body under them may turn too."""

    def __init__(self, fault=None, gain=1.0, world=ROOM, end=90.0, play=0.0):
        self.pan = self.tilt = self.body = 0.0
        self.fault, self.gain, self.world, self.end, self.play = fault, gain, world, end, play / 2
        self.told, self.sent, self.t = {"pan": 0.0, "tilt": 0.0}, [], 0.0

    def send(self, ms, pulses):
        for axis, channel in neck.CHANNEL.items():
            if channel in pulses:
                self.told[axis] = (pulses[channel] - neck.CENTRE_US[axis]) / neck.US_PER_DEG
        self.sent.append((self.told["pan"], self.told["tilt"], ms, tuple(pulses)))
        if self.fault == "runaway" and abs(self.told["pan"]) > 6 or self.fault == "gone" and self.pan == 70:
            self.pan = 70.0
        elif not (self.fault == "stuck" and abs(self.told["pan"]) > 6):
            self.pan = max(-self.end, min(self.end, self.told["pan"] * self.gain))
        self.tilt = min(self.told["tilt"] + self.play, max(self.told["tilt"] - self.play, self.tilt))  # the gears

    def eye(self):
        return SimpleNamespace(bgr=view(self.pan + self.body, self.tilt, self.world), mono=self.t)

    def clock(self):
        return self.t

    def sleep(self, s):
        self.t += s


def make(head, tmp_path=None, pan=True, **kw):
    return neck.Neck(head.send, head.eye, pan, state_file=tmp_path and tmp_path / "neck.json", lens=LENS,
                     clock=head.clock, sleep=head.sleep, **kw)


def dim(head, light):
    """In so little light his camera's pictures are grainy, darker at the rim, and the chip has a pattern of its own."""
    y, x = np.mgrid[0:H, 0:W]
    rim, chip, dice = 1 - 0.35 * np.hypot(x - 320, y - 240) ** 2 / 400**2, np.random.default_rng(5), np.random.default_rng(1)
    pattern, real = chip.normal(0, 1, (1, W)) + chip.normal(0, 1, (H, 1)) + chip.normal(0, 1.5, (H, W)), head.eye

    def eye():
        frame = real()
        frame.bgr = np.clip(light * rim * frame.bgr + pattern + dice.normal(0, 4, (H, W)), 0, 255).astype(np.uint8)
        return frame

    head.eye = eye
    return head


@pytest.mark.parametrize("pan,tilt", [(4, 0), (-4, 0), (0, 4), (0, -4), (3, -2), (12, 0)])
def test_the_camera_measures_a_turn(pan, tilt):
    turn = neck.turned(view(10, -10), view(10 + pan, -10 + tilt), LENS)
    assert turn.applied(10, -10) == pytest.approx((10 + pan, -10 + tilt), abs=0.25)


def test_someone_walking_by_does_not_count():
    a, b = view(0, 0), view(4, 0)
    cv2.rectangle(a, (60, 40), (230, 470), 200, -1)
    cv2.rectangle(b, (200, 40), (370, 470), 200, -1)
    assert neck.turned(a, b, LENS).applied(0, 0) == pytest.approx((4, 0), abs=0.4)


def test_landmarks_find_the_head_again():
    n = make(Head())
    n.straight(view(0, 0))
    assert n.where(view(-14, 9)) == pytest.approx((-14, 9), abs=0.8)
    assert n.where(view(0, 0, room(5))) is None  # another room: no answer instead of a wrong one


def test_a_look_is_many_small_steps():
    head = Head()
    got = make(head).aim(17, -10)
    assert got.ok and got.seen and (got.pan, got.tilt) == pytest.approx((17, -10), abs=1.2)
    path = np.array([(0, 0), *[s[:2] for s in head.sent]])
    assert (np.abs(np.diff(path, axis=0)).max(0) <= (neck.STEP_DEG + 0.1, neck.NOD_DEG + 0.1)).all()  # whole microseconds
    assert (np.abs(np.diff(path, axis=0)) > 1e-9).sum(1).max() == 1  # one axis at a time


def test_the_estimate_follows_the_camera_not_the_command():
    head = Head(gain=0.7)
    got = make(head).aim(12, 0)
    assert got.ok and head.pan == pytest.approx(12, abs=1.3) and got.pan == pytest.approx(head.pan, abs=0.5)


def test_a_runaway_is_locked_and_the_lock_survives_a_restart(tmp_path):
    head = Head("runaway")
    n = make(head, tmp_path)
    got = n.aim(20, 0)
    assert not got.ok and "ran away" in got.why and head.sent[-1][0] < 6 and n.state()["stuck"] == "pan"
    sent = len(head.sent)
    again = make(head, tmp_path)
    got = again.aim(20, -8)
    assert "locked" in got.why and got.turn_body_deg == pytest.approx(20)
    assert all(neck.CHANNEL["pan"] not in s[3] for s in head.sent[sent:])
    assert got.tilt == pytest.approx(-8, abs=1.2)  # tilt still works


def test_only_his_human_frees_a_neck_that_did_not_follow(tmp_path):
    """Told that it is free he tries it in small steps. What still does not follow is locked again, and while he sees nothing
    he leaves it as it is."""
    head = Head(end=0.0)  # its pan servo holds fast
    n = make(head, tmp_path)
    assert "stuck" in n.aim(12, 0).why and "stuck" in n.free().why and "pan" in n.locked
    head.end, head.world = 90.0, np.zeros_like(ROOM)  # nothing is caught any more, but it is dark
    sent = len(head.sent)
    got = n.free()
    assert not got.ok and got.why == neck.TOO_LITTLE and "pan" in make(head, tmp_path).locked and len(head.sent) == sent
    head.world = ROOM
    got = n.free()
    assert got.ok and got.seen and max(abs(s[0]) for s in head.sent[sent:]) == pytest.approx(neck.STEP_DEG, abs=0.1)
    assert not make(head, tmp_path).locked and n.aim(12, 0).ok


def test_someone_stepping_in_front_is_not_a_runaway(tmp_path):
    head, other = Head(), room(9)
    n = make(head, tmp_path)
    real, seen = head.eye, []

    def eye():
        seen.append(head.t)
        return SimpleNamespace(bgr=view(0, 0, other), mono=head.t) if 4 <= len(seen) <= 6 else real()

    n._eye = eye
    got = n.aim(16, 0)
    assert got.ok and not n.locked and head.pan == pytest.approx(16, abs=1.3)


@pytest.mark.parametrize("light", [0.1, 0.03])
def test_in_the_dark_he_sees_from_the_whole_picture_what_his_head_does(light):
    """There hardly a point stands out of the grain, and the grain itself never moves."""
    head = dim(Head(), light)
    n = make(head)
    assert light > 0.05 or neck.turned(head.eye().bgr, head.eye().bgr, LENS) is None
    got = n.aim(8, -18)
    assert got.ok and got.seen and (got.pan, got.tilt) == pytest.approx((head.pan, head.tilt), abs=1.0)
    assert (head.pan, head.tilt) == pytest.approx((8, -18), abs=1.5)
    assert "stuck" in make(dim(Head(end=0.0), light)).aim(8, 0).why  # and what holds fast he still notices


@pytest.mark.parametrize("fault", [None, "stuck", "runaway"])
@pytest.mark.parametrize("world", [room(3, 0), room(3, 40)])
def test_where_he_sees_too_little_he_locks_nothing(world, fault):
    """A plain wall, or a room that is as good as dark: what stays the same there is the grain and the rim of the lens."""
    head = dim(Head(fault, world=world), 0.5 if world.min() == world.max() else 0.02)
    n = make(head)
    for pan, tilt in ((0, -30), (15, 0), (-15, 0)):
        got = n.aim(pan, tilt)
        assert not got.ok and got.why == neck.UNSURE and len(got.steps) == neck.BLIND_STEPS + 1
    assert not n.locked


def test_being_carried_somewhere_else_is_not_a_runaway(tmp_path):
    head = Head()
    n = make(head, tmp_path)
    send = head.send

    def sending(ms, pulses):
        send(ms, pulses)
        if len(head.sent) == 4:  # in the middle of a step somebody puts him down in another room
            head.world = room(9)

    n._send = sending
    got = n.aim(16, 0)
    assert got.ok and not n.locked and head.pan == pytest.approx(16, abs=1.3)
    assert got.pan == pytest.approx(head.pan, abs=1)
    assert [s["note"] for s in got.steps if "note" in s] == ["moved"]


def test_he_keeps_his_head_still_while_the_view_does_not(tmp_path):
    head, rooms = Head(), [room(k) for k in range(20, 24)]
    n = make(head, tmp_path)
    n._eye = lambda: SimpleNamespace(bgr=view(head.pan, head.tilt, rooms[int(head.t * 10) % 4]), mono=head.t)
    got = n.aim(16, 0)
    assert not got.ok and got.why == neck.RESTLESS and not n.locked and got.turn_body_deg == pytest.approx(16)
    assert max(abs(s[0]) for s in head.sent) < 0.1


def test_a_head_that_shot_off_and_stays_there_is_locked(tmp_path):
    head = Head("runaway")
    n = make(head, tmp_path)
    send = head.send

    def sending(ms, pulses):
        send(ms, pulses)
        head.fault = "gone" if head.pan == 70 else head.fault

    n._send = sending
    got = n.aim(20, 0)
    assert not got.ok and "ran away" in got.why and n.locked
    assert [s["note"] for s in got.steps if "note" in s] == ["runaway"]
    assert max(abs(s[0]) for s in head.sent) < 4 * neck.STEP_DEG


def test_a_head_that_hung_down_without_power_is_not_a_runaway(tmp_path):
    head = Head()
    head.tilt = -9.0  # the servo gets its first pulse with the first look
    n = make(head, tmp_path)
    got = n.aim(0, 4)
    assert got.ok and not n.locked and got.tilt == pytest.approx(4, abs=0.5) and head.tilt == pytest.approx(4, abs=0.5)


def test_a_push_during_a_nod_does_not_count_as_the_neck():
    head = Head()
    n = make(head)
    n.aim(0, -10)
    sleep = head.sleep
    n._sleep = lambda s: (sleep(s), setattr(head, "body", head.body + 8 * s))  # pushed round, and he has no IMU here
    assert n.swing("tilt").ok and n.angle["pan"] == pytest.approx(0, abs=0.5)


def test_a_stuck_servo_is_not_pushed_harder():
    head = Head("stuck")
    got = make(head).aim(30, 0)
    assert not got.ok and "stuck" in got.why
    assert max(abs(s[0]) for s in head.sent) <= 6.1 + neck.STEP_DEG


def test_a_small_step_back_that_gets_lost_in_the_gears_is_no_broken_servo(tmp_path):
    head = Head(play=2.0)
    n = make(head, tmp_path)
    assert n.aim(0, -20).ok
    got = n.aim(0, n.angle["tilt"] + 1.8)  # so it was on 2026-12-24 at the end of a look, and he locked his neck
    assert got.ok and got.seen and got.tilt == pytest.approx(head.tilt, abs=0.5) and not n.locked
    assert n.aim(0, 0).ok and head.tilt == pytest.approx(0, abs=1.3)


def test_down_to_the_floor_and_up_again_he_looks_without_a_rest():
    head = Head()
    n = make(head)
    for tilt in (-35, 0):
        began = head.t
        got = n.aim(0, tilt)
        assert got.ok and got.seen and head.tilt == pytest.approx(tilt, abs=1.2) and head.t - began < 3.5


def test_the_head_rests_after_travelling_one_way():
    head = Head()
    n = make(head)
    n.aim(-17, 0)
    assert n.aim(20, 0).ok
    moving = len(head.sent) * (neck.STEP_MS / 1000 + neck.SETTLE_S)
    assert head.t >= moving + neck.REST_S - 0.5
    assert n.rest() is None
    head.t += neck.FAR_HOLD_S + 1
    assert abs(n.rest().pan) < 1.2


def test_asked_to_look_there_he_looks_longer_than_at_a_glance():
    """And then his neck goes back only as far as it may stay for as long as somebody likes."""
    head = Head()
    n = make(head)
    assert n.aim(30, 0, stays=True).ok
    head.t += neck.FAR_HOLD_S + 1
    assert n.rest() is None
    head.t += neck.ASKED_HOLD_S / 2
    n.aim(30, 5, stays=True)  # "keep looking left"
    head.t += neck.ASKED_HOLD_S - 5
    assert n.rest() is None
    head.t += 10
    assert abs(n.rest().pan - neck.EASY_DEG) < 1.2
    head.t += 1000
    assert n.rest() is None
    n.aim(-30, 0, stays=True)
    assert n.aim(16, 0).ok  # a glance at somebody else
    head.t += neck.FAR_HOLD_S + 1
    assert abs(n.rest().pan) < 1.2


def test_a_glance_to_the_other_side_counts_anew():
    """Looking around he glances left and then right: his neck has not been on one side all the while."""
    head = Head()
    n = make(head)
    n.aim(16, 0)
    head.t += neck.FAR_HOLD_S - 2
    n.aim(-16, 0)
    head.t += neck.FAR_HOLD_S - 2
    assert n.rest() is None
    head.t += 3
    assert abs(n.rest().pan) < 1.2


def test_no_picture_means_few_steps():
    head = Head(world=np.full_like(ROOM, 100))
    got = make(head).aim(30, 0)
    assert not got.ok and not got.seen and "camera" in got.why
    assert max(abs(s[0]) for s in head.sent) <= neck.STEP_DEG * (neck.BLIND_STEPS + 1) + 0.1


def test_stop_ends_a_look():
    head = Head()
    assert make(head).aim(30, 0, cancelled=lambda: len(head.sent) >= 2).why == "stopped" and len(head.sent) == 2


def test_range_is_kept():
    head = Head()
    got = make(head).aim(80, 60)
    assert got.pan <= neck.RANGE["pan"][1] + 1.2 and got.tilt <= neck.RANGE["tilt"][1] + 1.2
    assert got.turn_body_deg == pytest.approx(80 - got.pan)


def test_he_finds_out_how_far_his_head_goes(tmp_path):
    """Mark, 2026-12-23: it goes further than 20 degrees, he may try, but not too far."""
    head = Head(end=31.0)
    n = make(head, tmp_path)
    got = n.reach(1)
    assert got.ok and got.pan == pytest.approx(27, abs=1.2) and n.state()["range_deg"]["pan"] == [-20, round(got.pan)]
    told = [s[0] for s in head.sent]
    assert max(told) < 31 + neck.TRY_DEG + 0.5 and sum(t > 31 for t in told) == 1  # leans on the end once, and not hard
    assert head.pan == pytest.approx(0, abs=1.2)
    again = make(head, tmp_path)  # after a restart, and in any other program
    assert again.range["pan"] == neck.limits(tmp_path / "neck.json")["pan"] == n.range["pan"]
    look = again.aim(35, 0)
    assert look.ok and head.pan == pytest.approx(27, abs=1.2) and look.turn_body_deg == pytest.approx(8, abs=1.5)
    assert again.aim(-35, 0).ok and head.pan == pytest.approx(-20, abs=1.2)


def test_he_does_not_try_further_than_he_should(tmp_path):
    head = Head()
    n = make(head, tmp_path)
    assert n.reach(-1).ok and n.range["pan"][0] == pytest.approx(-38, abs=2.5) and n.range["pan"][1] == 20
    assert min(s[0] for s in head.sent) > -neck.FURTHEST_DEG - 1


@pytest.mark.parametrize("trouble", ["stop", "dark", "dark before", "pushed"])
def test_what_he_did_not_see_he_does_not_know(tmp_path, trouble):
    head = Head()
    n = make(head, tmp_path)
    eye = head.eye
    if trouble.startswith("dark"):
        still_light = 19 if "before" in trouble else 25
        n._eye = lambda: eye() if head.pan < still_light else SimpleNamespace(bgr=np.zeros((H, W), np.uint8), mono=head.t)
    elif trouble == "pushed":
        n._eye = lambda: SimpleNamespace(bgr=view(head.pan + 200 * head.t, 0), mono=head.t) if head.pan > 25 else eye()
    got = n.reach(1, cancelled=lambda: trouble == "stop" and head.pan > 25)
    assert not got.ok and n.range == neck.RANGE and neck.limits(tmp_path / "neck.json") == neck.RANGE
    assert max(s[0] for s in head.sent) < (20.1 if "before" in trouble else 31)


def test_a_dead_pan_servo_never_gets_a_pulse():
    head = Head()
    n = make(head, pan=False)
    got = n.aim(20, -8)
    assert got.tilt == pytest.approx(-8, abs=1.2) and got.turn_body_deg == pytest.approx(20) and "pan" in got.why
    assert not n.swing("pan").ok and all(neck.CHANNEL["pan"] not in s[3] for s in head.sent)
    assert n.state()["stuck"] is None and "pan" in n.state()["locked"]  # known, so nothing to warn about


def test_a_nod_is_small_and_ends_where_it_began():
    head = Head()
    n = make(head)
    n.aim(0, -10)
    first = len(head.sent)
    assert n.swing("tilt", times=2).ok and head.tilt == pytest.approx(-10, abs=1.2)
    assert max(abs(s[1] + 10) for s in head.sent[first:]) <= 10


def test_a_turning_body_is_not_the_neck():
    head = Head()
    imu = lambda t: neck.attitude((-1, 0, 0), head.body)  # noqa: E731
    n = make(head, body=imu)
    sleep = head.sleep

    def swaying(s):
        sleep(s)
        head.body += 2.0 * s  # he turns left slowly while the head looks right

    n._sleep = swaying
    got = n.aim(-12, 0)
    assert got.ok and not n.locked and head.pan == pytest.approx(-12, abs=1.3)
    assert got.pan == pytest.approx(head.pan, abs=0.6)
    n._sleep = lambda s: (sleep(s), setattr(head, "body", head.body + 60 * s))  # carried around: no verdict, no lock
    assert not n.aim(12, 0).ok and not n.locked


def test_attitude_follows_the_imu_axes():
    assert neck.attitude((-1, 0, 0)) == pytest.approx(np.eye(3))
    back = neck.attitude((0, 0, -1))  # on the back: forward points up
    assert back[:, 0] == pytest.approx((0, 0, 1))
    left = neck.attitude((-1, 0, 0), 90) @ np.array([1, 0, 0])
    assert left == pytest.approx((0, 1, 0))


def test_own_hand_gives_the_absolute_angle():
    eye = lambda pan, tilt: np.array([0.0, 0.0, 0.05]) + neck.axes(pan, tilt) @ np.array([0, -0.01, 0.03])  # noqa: E731
    hand = np.array([0.2, 0.08, 0.0])
    ray = hand - eye(11, -7)
    spot = neck.axes(11, -7).T @ (ray / np.linalg.norm(ray))
    assert neck.from_hand(spot, hand, eye) == pytest.approx((11, -7), abs=0.1)


def test_the_moving_hand_is_found():
    a, b = view(0, 0), view(0, 0)
    cv2.circle(a, (420, 330), 30, 240, -1)
    cv2.circle(b, (432, 330), 30, 240, -1)
    spot = neck.moving_spot(a, b, LENS)
    want = LENS.rays(np.array([[426.0, 330.0]]))[0]
    assert math.degrees(math.acos(min(1, float(spot @ want)))) < 2
    assert neck.moving_spot(a, a, LENS) is None
