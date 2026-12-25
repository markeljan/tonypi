"""core.bus and core.feed: events between processes and the shared-memory body feed / camera frames."""

import multiprocessing
import os
import struct
import time

import numpy as np
import pytest

from tonypi.core import bus, feed, paths
from tonypi.core.feed import BodyFeed, BodyFeedWriter, BodyState, Eye, EyeWriter


@pytest.fixture(autouse=True)
def run_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TONYPI_RUN_DIR", str(tmp_path))
    return tmp_path


# ---- bus ------------------------------------------------------------------------------------------------------------

def test_events_reach_matching_subscribers_only():
    with bus.subscribe("felt", "heard") as sub, bus.subscribe() as everything:
        bus.publish("felt.lifted", {"up_deg": 12}, src="tonyd")
        bus.publish("feltpen", {})
        bus.publish("heard", {"text": "hi"}, src="voice")
        got = [sub.get(1), sub.get(1), sub.get(0.05)]
        assert [e and e.topic for e in got] == ["felt.lifted", "heard", None]
        assert got[0].data == {"up_deg": 12} and got[0].src == "tonyd" and got[0].age() < 1
        assert [everything.get(1).topic for _ in range(3)] == ["felt.lifted", "feltpen", "heard"]


def test_publish_without_anyone_listening_never_raises(run_dir):
    bus.publish("moved", {"move": "wave", "obj": object()})  # not JSON: sent as text, not an error
    bus.publish("moved", {"blob": "x" * (bus.MAX_BYTES + 1)})  # too big: dropped with a warning
    assert [e.data["move"] for e in bus.recent("moved")] == ["wave"]


def test_dead_and_stuck_subscribers_do_not_hurt_others(run_dir, monkeypatch):
    dead = run_dir / "bus" / "999-1-dead"
    with bus.subscribe("x") as sub:
        import socket

        s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        s.bind(str(dead))
        s.close()  # its process died: the file stays, nobody reads
        stuck = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        stuck.bind(str(run_dir / "bus" / "999-2-stuck"))  # never reads
        t = time.monotonic()
        for i in range(0, 2000, 10):  # in bursts that fit into any queue, however busy the computer is
            for k in range(i, i + 10):
                bus.publish("x", {"i": k, "pad": "p" * 200})
            assert [sub.get(5).data["i"] for _ in range(10)] == list(range(i, i + 10))
        assert time.monotonic() - t < 2
        stuck.close()
    assert not dead.exists()


def test_callback_survives_its_own_errors():
    seen = []

    def handler(ev):
        seen.append(ev.data["i"])
        raise RuntimeError("boom")

    sub = bus.subscribe("x", on_event=handler)
    for i in range(3):
        bus.publish("x", {"i": i})
    deadline = time.monotonic() + 2
    while len(seen) < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    sub.close()
    assert seen == [0, 1, 2]


def test_late_joiner_reads_recent_events(monkeypatch):
    monkeypatch.setattr(bus, "HISTORY_BYTES", 2000)
    for i in range(60):
        bus.publish("moved" if i % 2 else "said", {"i": i})
    got = bus.recent("moved", n=5)
    assert [e.data["i"] for e in got] == [51, 53, 55, 57, 59]  # across the rotated file, oldest first
    assert bus.recent("moved", max_age_s=0) == []
    watching = bus.subscribe("dream.scene")
    for i in range(60):  # one every few seconds for hours: to look at now, not to remember
        bus.publish("dream.scene", {"i": i})
    assert watching.get(2) and bus.recent("dream.scene") == [] and bus.recent("moved", n=5) == got


def test_a_look_back_reads_no_further_than_it_has_to(monkeypatch):
    """On 2026-12-24 he went through his whole day three times (0.15 s) before each move that somebody asked for."""
    monkeypatch.setattr(bus, "BLOCK", 100)  # the lines lie across many of them
    for i in range(300):
        bus.publish("said", {"i": i})
    asked = time.monotonic()
    time.sleep(0.01)
    for i in range(3):
        bus.publish("moved", {"i": i})
    read, decode = [], bus._decode
    monkeypatch.setattr(bus, "_decode", lambda line: line and (read.append(line) or decode(line)) or None)
    assert [e.data["i"] for e in bus.recent("moved", max_age_s=time.monotonic() - asked)] == [0, 1, 2] and len(read) == 4
    assert bus.recent("skill_saved", max_age_s=time.monotonic() - asked) == [] and len(read) == 8
    assert [e.data["i"] for e in bus.recent("said", n=300)] == list(range(300))


def _publish_from_child():
    bus.publish("child", {"pid": os.getpid()}, src="child")


def test_events_cross_processes():
    with bus.subscribe("child") as sub:
        p = multiprocessing.get_context("spawn").Process(target=_publish_from_child)
        p.start()
        ev = sub.get(20)
        p.join()
        assert ev.data["pid"] == p.pid != os.getpid()


# ---- body feed ------------------------------------------------------------------------------------------------------

def _state(**kw) -> BodyState:
    return BodyState(t=time.time(), mono=time.monotonic(), **kw)


def test_body_state_round_trip():
    assert BodyFeed().latest() is None
    w, r = BodyFeedWriter(), BodyFeed()
    w.write(_state(tilt=4.5, joints=tuple(range(500, 516)), battery_mv=11_800, mode_id=0, job=7, move="walk_forward",
                   flags=feed.flags(busy=True, held=True), head=(0.0, -12.5), place=(0.25, -0.5, 45.0)))
    s = r.latest()
    assert (s.tilt, s.joints[4], s.battery_mv, s.job, s.move, s.mode) == (4.5, 504, 11_800, 7, "walk_forward", "active")
    assert s.busy and s.held and not (s.latched or s.lying or s.falling or s.limp)
    assert s.head == (0.0, -12.5) and s.place == (0.25, -0.5, 45.0)
    assert s.age() < 1 and s.seq == 1
    d = s.to_dict()
    assert d["joints"][0] == 500 and d["goals"][0] is None and d["held"] is True and d["mode"] == "active"
    w.close()


def test_feed_window_and_overwrite():
    w, r = BodyFeedWriter(seconds=0.2), BodyFeed()  # 20 slots
    for i in range(50):
        w.write(_state(tilt=float(i)))
    a = r.window(10)
    assert len(a) == 19 and a["tilt"][-1] == 49 and a["joints"].shape == (19, 16)
    assert r._ring.read(5) is None  # long overwritten
    w.close()


def test_the_head_may_arrive_before_the_sample():
    """As on the Pi, whose cores see each other's writes in any order."""
    w, r = BodyFeedWriter(), BodyFeed()
    for i in range(3):
        w.write(_state(tilt=float(i)))
    struct.pack_into("<Q", w._ring._map, 16, 4)
    assert (r.latest().seq, r.latest().tilt) == (3, 2.0) and list(r.window(10)["tilt"]) == [0, 1, 2]
    w.close()


def test_readers_follow_a_restarted_writer():
    w = BodyFeedWriter()
    r = BodyFeed()
    w.write(_state(move="first"))
    assert r.latest().move == "first"
    with pytest.raises(RuntimeError, match="already has a writer"):
        BodyFeedWriter()
    w.close()
    w = BodyFeedWriter()  # same shape: goes on counting in the same file
    assert w.write(_state(move="second")) == 2 and r.latest().move == "second"
    w.close()
    w = BodyFeedWriter(seconds=1)  # another shape: a new file
    w.write(_state(move="third"))
    r._ring._look_at = 0
    old = time.monotonic
    try:
        time.monotonic = lambda: old() + 1  # the old file went quiet
        assert r.latest().move == "third"
    finally:
        time.monotonic = old
    w.close()


def test_stream_yields_every_sample_in_order():
    import threading

    w, r = BodyFeedWriter(), BodyFeed()
    w.write(_state(tilt=-1.0))

    def write():
        for i in range(100):
            w.write(_state(tilt=float(i)))
            time.sleep(0.001)

    t = threading.Thread(target=write)
    stream = r.stream(timeout=0.3)
    t.start()
    got = [s.tilt for s in stream]
    t.join()
    assert got == [float(i) for i in range(100)]
    w.close()


def _hammer(seconds):
    w = BodyFeedWriter(seconds=0.16)  # 16 slots: overwritten all the time
    end = time.monotonic() + seconds
    i = 0
    while time.monotonic() < end:
        i += 1
        k = i % 1000
        w.write(BodyState(t=0, mono=time.monotonic(), joints=(k,) * 16, goals=(k,) * 16))


def test_readers_never_see_half_a_sample():
    p = multiprocessing.get_context("spawn").Process(target=_hammer, args=(1.5,))
    p.start()
    r, n = BodyFeed(), 0
    end = time.monotonic() + 20
    while p.is_alive() and time.monotonic() < end:
        s = r.latest()
        if s is not None:
            assert len(set(s.joints + s.goals)) == 1
            n += 1
    p.join()
    assert n > 1000


# ---- eyes -----------------------------------------------------------------------------------------------------------

def test_eye_frames():
    assert Eye("desk").latest() is None and feed.eyes() == []
    w = EyeWriter("desk", 64, 48)
    img = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)
    t = time.time() - 0.5
    w.write(img, t=t, meta={"live": True})
    e = Eye("desk")
    f = e.latest()
    assert (f.bgr == img).all() and f.t == t and 0.4 < f.age() < 2 and f.meta == {"live": True} and f.eye == "desk"
    f.bgr[0, 0] = 0  # the reader's own copy
    assert (e.latest().bgr == img).all()
    assert e.latest(max_age=0.1) is None and e.next(f.seq, timeout=0.02) is None
    w.write(img[:24])  # smaller frames are fine
    assert e.next(f.seq, timeout=1).bgr.shape == (24, 64, 3) and feed.eyes() == ["desk"]
    with pytest.raises(ValueError):
        w.write(np.zeros((480, 640, 3), np.uint8))
    with pytest.raises(ValueError):
        w.write(img.astype(np.float32))
    w.close()


def test_the_real_tony_keeps_his_places_and_a_simulated_one_has_his_own(monkeypatch):
    for name in ("TONYPI_USER_DIR", "TONYPI_ROBOT_LOCK", "TONYPI_RUN_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", "/home/pi")
    for name in ("", "/run/tonypi", "/run/tonypi/"):  # not set, or the real one named by hand: a reboot empties it
        monkeypatch.setenv("TONYPI_RUN_DIR", name)
        assert [str(paths.user_dir()), str(paths.robot_lock())] == ["/home/pi/.local/share/tonypi", "/run/lock/tonypi-robot.lock"]
    monkeypatch.setenv("TONYPI_RUN_DIR", "/tmp/sim")
    assert [str(paths.user_dir()), str(paths.robot_lock())] == ["/tmp/sim/user", "/tmp/sim/robot.lock"]
