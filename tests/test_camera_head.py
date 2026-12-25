"""Looking and stopping never wait for each other. The board is simulated and the camera is a fake that keeps time."""

import struct
import threading
import time

import cv2
import numpy as np
import pytest
from conftest import until
from test_neck import view

from tonypi.core import bus
from tonypi.core.client import BodyClient, BodyError
from tonypi.hal.emulator import Emulator, Puppet
from tonypi.motion.neck import CENTRE_US, US_PER_DEG
from tonypi.tonyd import camera as camera_module
from tonypi.tonyd import look as look_module
from tonypi.tonyd.body import Body
from tonypi.tonyd.camera import Camera
from tonypi.tonyd.client import TonydError
from tonypi.tonyd.head import Head, HeadBusy
from tonypi.tonyd.look import Look


class FakeCamera(Camera):
    """What the head of the simulated board would see of a painted room."""

    def __init__(self, board, fps=30):
        super().__init__(fps=fps)
        self.board, self.held_up = board, 0.0  # held_up: seconds that the next frame comes late

    def _open(self):
        cam, seen = self, {}

        class Capture:
            def read(self):
                late, cam.held_up = cam.held_up, 0.0
                time.sleep(1 / cam.fps + late)
                at = tuple((cam.board.head.get(ch, CENTRE_US[a]) - CENTRE_US[a]) / US_PER_DEG for a, ch in (("pan", 2), ("tilt", 1)))
                if at not in seen:
                    seen[at] = cv2.cvtColor(view(*at), cv2.COLOR_GRAY2BGR)
                return True, seen[at]

            def release(self):
                pass

        return Capture()


@pytest.fixture
def watching(tony, monkeypatch):
    """The daemon with a camera and a neck that may turn."""
    d = tony.d
    cam = FakeCamera(tony.board)
    cam.head_state = d.head.state
    d.camera = d.look.camera = cam
    d.head.neck._eye = cam.newest
    d.head.pan_ok = True
    d.head.neck.off.clear()
    cam.start()
    until(lambda: cam.newest() is not None)
    yield tony
    cam.stop()


def test_somebody_may_ask_him_how_far_his_head_goes(watching):
    """The room's end stop is a stop of the simulated servo at 30 degrees. In between somebody says stop."""
    d, body, seen = watching.d, BodyClient(), []
    move = d.body.board.head
    end = CENTRE_US["pan"] + round(30 * US_PER_DEG)
    d.head.board = type("Board", (), {"head": lambda self, ms, pulses: move(ms, {c: min(end, p) for c, p in pulses.items()})})()
    sub = bus.subscribe("looked", on_event=lambda ev: seen.append(ev.data))
    body.explore_neck("left")
    until(lambda: d.head.neck.angle["pan"] > 21, 10)
    d.stop()
    until(lambda: seen, 3)
    assert not seen[0]["ok"] and d.head.state()["range_deg"]["pan"] == [-20, 20]
    body.explore_neck("left")
    until(lambda: len(seen) > 1, 30)
    sub.close()
    assert seen[1]["ok"] and seen[1]["explored"] == "left" and seen[1]["range_deg"]["pan"] == [-20, 26]
    assert body.look(pan=35)["pan"] == pytest.approx(26, abs=0.6)
    with pytest.raises(BodyError, match="left or right"):
        body.explore_neck("up")


def test_his_human_frees_his_neck_with_a_word(watching):
    d, body = watching.d, BodyClient()
    d.head.neck.lock("tilt", "stuck: asked for -1 degrees twice, the camera saw +0.0")
    with bus.subscribe("looked", "warn") as heard:
        body.look(tilt=-10)
        told = [heard.get(5), heard.get(5)]
        assert ["tilt is locked" in e.data["why"] if e.topic == "looked" else "tell me that it is free" in e.data["text"]
                for e in told] == [True, True]
        assert body.free_neck() == ["tilt"]
        end = heard.get(10).data
    assert end["ok"] and end["freed"] == ["tilt"] and abs(end["tilt"]) < 1.5 and not d.head.state()["locked"]
    assert body.look(tilt=-10)["tilt"] == -10


def heads(tony):
    """Pulses that reached the head servos: {channel: us}."""
    return [v for _, kind, v in list(tony.board.log) if kind == "head"]


@pytest.mark.parametrize("operation", ["burst", "scan", "snapshot"])
@pytest.mark.parametrize("command", ["head", "stop"])
def test_camera_request_does_not_queue_head_or_stop_on_same_socket(tony, command, operation):
    d, c = tony.d, tony.c
    entered, release = threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return {"frames": []}

    setattr(d.look, operation, slow)
    result = []
    thread = threading.Thread(target=lambda: result.append(c.call(operation)))
    thread.start()
    try:
        assert entered.wait(1)
        started = time.monotonic()
        if command == "head":
            assert c.call("head", timeout=0.5, tilt_deg=5)["head_deg"]["tilt"] == 5
        else:
            assert c.call("stop", timeout=0.5, latch=True)["latched"]
        assert time.monotonic() - started < 0.5
        assert not d.state()["busy"] and not d.recent
    finally:
        release.set()
        thread.join(2)
    assert result == [{"frames": []}]


def test_freshness_filter_never_waits_or_returns_old_frame(tmp_path):
    cam = FakeCamera(Emulator(Puppet()))
    cam.start()
    until(lambda: cam.newest() is not None)
    started = time.monotonic()
    assert cam.snapshot(tmp_path / "x.jpg", newer_than=started + 10) is None
    assert time.monotonic() - started < 0.1
    cam.stop()


def test_head_obeys_stop_latch(tony):
    tony.c.stop(latch=True)
    with pytest.raises(TonydError, match="stop latch"):
        tony.c.head(0, 5)
    time.sleep(0.05)
    assert not heads(tony)
    tony.c.unlatch()
    assert tony.c.head(0, 5)["tilt"] == 5
    until(lambda: heads(tony))


def test_whoever_waits_for_a_look_always_hears_how_it_ended(tony):
    ends = []
    for k in range(4):  # each overrules the one before, most of them before they began
        tony.d.head.gesture("nod", done=lambda look, k=k: ends.append((k, look.ok, look.why)))
    until(lambda: len(ends) == 3)
    assert all(not ok and why for _, ok, why in ends) and {k for k, *_ in ends} == {0, 1, 2}
    tony.c.stop()
    until(lambda: len(ends) == 4)
    assert ends[3][:2] == (3, False)
    waiting = threading.Timer(0.3, tony.c.stop)
    waiting.start()
    t = time.monotonic()
    job = tony.c.call("act", move="nod", wait=True)["job"]
    assert job["state"] == "failed" and time.monotonic() - t < 1


def test_the_neck_turns_only_when_it_is_switched_on(tony):
    with pytest.raises(TonydError, match="pan servo"):
        tony.c.head(5, 0)
    job = tony.c.run("look_left")
    assert job["state"] == "failed" and "pan servo" in job["error"]
    tony.c.head(0, -20)
    until(lambda: heads(tony))
    time.sleep(0.6)
    assert all(set(ch) == {1} for ch in heads(tony))  # channel 2 never got a pulse


def test_the_camera_knows_which_mains_the_lamps_hang_on(tmp_path, monkeypatch):
    device = tmp_path / "video0"
    device.touch()
    assert not camera_module.no_stripes(str(device), 60)  # one that cannot do it goes on without
    assert not camera_module.no_stripes(str(tmp_path / "gone"), 60)
    asked = []
    monkeypatch.setattr(camera_module.fcntl, "ioctl", lambda fd, what, value: asked.append((what, *struct.unpack("Ii", value))))
    assert camera_module.no_stripes(str(device), 60) and asked == [(0xC008561C, 0x980918, 2)]


def test_exposure_never_blocks_head_and_a_picture_keeps_its_pose(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    board = Emulator(Puppet())
    body = Body(board.device)
    cam = Camera()
    head = Head(body.board, cam.newest, pan=True)
    cam.head_state = head.state
    looking = Look(head, cam, tmp_path)

    class Capture:
        def read(self):
            entered.set()
            assert release.wait(2)
            cam.stop()
            return True, np.zeros((48, 64, 3), np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cam, "_open", lambda: Capture())
    cam.start()
    try:
        assert entered.wait(1)
        t = time.monotonic()
        head.aim(0, -2, ms=100)  # succeeds while the camera is exposing
        assert time.monotonic() - t < 0.05
        until(lambda: head.revision)
    finally:
        release.set()
    until(lambda: cam.newest() is not None)
    first = looking.snapshot()
    assert first["head_revision"] == 1 and first["captured_monotonic_s"] >= first["capture_started_monotonic_s"]
    assert abs(first["captured_epoch_s"] - time.time()) < 1 and first["head_pose_known"]
    encode = cv2.imencode

    def encode_during_turn(*args):
        head.aim(0, 2, ms=100)
        until(lambda: head.revision > 1)
        return encode(*args)

    monkeypatch.setattr(cv2, "imencode", encode_during_turn)
    later = looking.snapshot()
    for k in ("head_deg", "head_revision", "captured_monotonic_s", "captured_epoch_s"):
        assert later[k] == first[k]
    head.close(), body.close(), board.close()


def test_camera_capacity_is_bounded_but_head_and_stop_still_work(tony):
    d, c = tony.d, tony.c
    entered, release = threading.Semaphore(0), threading.Event()

    def burst(*args, **kwargs):
        entered.release()
        release.wait(3)
        return {"frames": []}

    d.look.burst = burst
    threads = [threading.Thread(target=c.burst) for _ in range(2)]
    for thread in threads:
        thread.start()
    try:
        assert entered.acquire(timeout=1) and entered.acquire(timeout=1)
        with pytest.raises(TonydError, match="capacity"):
            c.snapshot()
        assert c.head(0, 1)["tilt"] == 1
        c.stop(latch=True)
    finally:
        release.set()
        for thread in threads:
            thread.join(2)


def test_scan_looks_around_and_comes_back(watching):
    before = watching.d.head.neck.angle["pan"]
    got = watching.c.scan([10, 0, -10], 0)
    assert [v["pan_deg"] for v in got["views"]] == pytest.approx([10, 0, -10], abs=1)
    assert all(not v["head_moving"] for v in got["views"]) and got["heading_deg"] is not None
    assert watching.d.head.neck.angle["pan"] == pytest.approx(before, abs=1)


@pytest.mark.parametrize("command", ["head", "stop"])
def test_scan_is_cancelled_without_restoring_over_stop_or_new_head(watching, command):
    d, c = watching.d, watching.c
    errors = []

    def scan():
        try:
            c.scan([10, -10])
        except TonydError as exc:
            errors.append(str(exc))

    thread = threading.Thread(target=scan)
    thread.start()
    until(lambda: heads(watching))
    if command == "head":
        c.head(3, 0)
    else:
        c.stop(latch=True)
    thread.join(2)
    assert not thread.is_alive() and errors and "cancelled" in errors[0]
    sent = len(heads(watching))
    time.sleep(0.8)
    if command == "stop":
        assert len(heads(watching)) == sent  # nothing moves it any more, not even back
    else:
        assert d.head.neck.angle["pan"] == pytest.approx(3, abs=1)


@pytest.mark.parametrize("command", ["stop", "head"])
def test_delayed_scan_cannot_start_after_newer_stop_or_head(watching, command):
    d, c = watching.d, watching.c
    entered, release = threading.Event(), threading.Event()
    original = d.look.scan

    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(2)
        return original(*args, **kwargs)

    d.look.scan = delayed
    errors = []

    def request():
        try:
            c.scan([5])
        except TonydError as exc:
            errors.append(str(exc))

    thread = threading.Thread(target=request)
    thread.start()
    assert entered.wait(1)
    c.stop(latch=False) if command == "stop" else c.head(0, 1)
    time.sleep(0.1)
    before = len(heads(watching))
    release.set()
    thread.join(2)
    assert errors and "cancelled before start" in errors[0]
    if command == "stop":
        assert len(heads(watching)) == before


def test_a_picture_is_taken_only_after_the_head_settled(watching):
    d, c = watching.d, watching.c
    settled, aim = [], d.head.neck.aim

    def aimed(*args):
        out = aim(*args)
        settled.append(d.head.settled_at)
        return out

    d.head.neck.aim = aimed
    got = c.scan([12, -12])
    for v, t in zip(got["views"], settled):
        assert v["capture_started_monotonic_s"] >= t and not v["head_moving"]


def test_a_scan_waits_for_a_frame_that_is_late(watching):
    """A busy computer delivers its pictures late; that is no reason to give up a scan."""
    d, through = watching.d, watching.d.head.through

    def held_up(stops, shoot, asked_at):
        def late(k):
            d.camera.held_up = 0.5
            shoot(k)

        through(stops, late, asked_at)

    d.head.through = held_up
    got = watching.c.scan([10, -10])
    assert len(got["views"]) == 2 and not any(v["head_moving"] for v in got["views"])


def test_a_stop_ends_a_head_movement_between_its_small_steps(watching):
    d, c = watching.d, watching.c
    c.head(30, 0)
    until(lambda: heads(watching))
    c.stop()
    time.sleep(0.05)
    sent = len(heads(watching))
    time.sleep(0.5)
    assert len(heads(watching)) == sent and d.head.neck.angle["pan"] < 25


def test_only_the_asked_axis_moves_in_small_steps(watching):
    done = []
    watching.d.head.gesture("look_down", done=done.append)
    until(lambda: done, 8)
    assert done[0].ok and done[0].seen and done[0].tilt == pytest.approx(-32, abs=1.5)
    sent = [CENTRE_US["tilt"], *(ch.pop(1) for ch in heads(watching))]
    assert max(abs(np.diff(sent))) <= 4.1 * US_PER_DEG and not any(heads(watching)[-1].keys() - {1})


def test_asked_to_look_further_he_says_where_his_neck_ends(watching):
    """"Turn your head left", "a little more left" (2026-12-23): the second time nothing moved, and he did not know why."""
    ask = lambda: BodyClient().call_tool("act", {"move": "look_left"})  # noqa: E731
    first, neck = ask(), watching.d.head.neck
    assert first["ok"] and "note" not in first
    until(lambda: neck.angle["pan"] > 18.5 and not neck.moving, 8)
    assert "no further" in ask()["note"]
    until(lambda: neck.stays, 2)  # and he goes on looking there
    watching.d.head.neck.range["pan"] = (-36, 36)  # as he found out: then the look ends before his neck does
    assert "note" not in ask()
    until(lambda: watching.d.head.neck.angle["pan"] > 28, 8)
    assert ask()["note"] == "my head is there already, 30 degrees aside"


def test_his_head_came_back_by_itself_and_looking_up_is_straight_up(watching, monkeypatch):
    """The state says where it went, and the next look does not turn it aside again."""
    monkeypatch.setattr("tonypi.motion.neck.FAR_HOLD_S", 0.2)
    head = watching.d.head
    head.aim(20, 0)
    until(lambda: head.neck.angle["pan"] > 18, 8)
    until(lambda: head.state()["goal_deg"]["pan"] == 0, 3)
    until(lambda: abs(head.neck.angle["pan"]) < 1.5 and not head.neck.moving, 8)
    head.gesture("look_up")
    until(lambda: head.neck.angle["tilt"] > 15, 8)
    assert abs(head.neck.angle["pan"]) < 1.5


def test_a_newer_command_overrules_an_older_one(watching):
    head = watching.d.head
    head.aim(20, 0)
    epoch = head.epoch
    head.aim(0, 5)
    with pytest.raises(HeadBusy):
        head.gesture("nod", asked_at=epoch)


def test_latched_stop_survives_daemon_restart_without_accepting_head(tony, tmp_path):
    from tonypi.tonyd.server import Tonyd

    tony.c.stop(latch=True)
    tony.d.close()
    board = Emulator(Puppet())
    again = Tonyd(Body(board.device)).start()
    try:
        assert again.stop_latched
        with pytest.raises(ValueError, match="stop latch"):
            again.head.aim(0, 5)
        time.sleep(0.05)
        assert not [v for _, kind, v in board.log if kind == "head"]
        again.unlatch()
        assert not again.latch_file.exists() and again.head.aim(0, 5)["tilt"] == 5
    finally:
        again.close()
        board.close()


def test_snapshot_files_stay_bounded_when_encoders_finish_out_of_order(tmp_path):
    entered, release = threading.Event(), threading.Event()

    class Cam:
        width, height = 640, 480

        def snapshot(self, path, **kwargs):
            if path.name == "snap-000001.jpg":
                entered.set()
                assert release.wait(3)
            path.write_bytes(b"jpeg")
            return {"frame_age_s": 0.01}

    looking = Look(None, Cam(), tmp_path)
    thread = threading.Thread(target=looking.snapshot)
    thread.start()
    try:
        assert entered.wait(1)
        for _ in range(50):
            looking.snapshot()
    finally:
        release.set()
        thread.join(2)
    assert len(list(tmp_path.glob("snap-*.jpg"))) == look_module.KEEP_SNAPSHOTS
    assert (tmp_path / "snap-000001.jpg").exists()
