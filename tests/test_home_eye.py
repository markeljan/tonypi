"""The shared live view: one session for everyone, opened on demand, reopened when it ends, honest about its picture."""
import json
import time

import pytest

pytest.importorskip("av")
pytest.importorskip("pylibsrtp")
pytest.importorskip("cv2")

from home_fakes import HomeKitCamera, Replay, camera_service, film  # noqa: E402

from tonypi.home import hap  # noqa: E402
from tonypi.home.eye import EyeConfig, LiveEye, NoPicture  # noqa: E402

QUICK = {"linger_s": 0.2, "retry_s": (0.05, 0.1), "blocked_s": 5.0}


class Camera:
    """open_stream for the eye: one film per session, the last one again and again; an exception is raised."""

    def __init__(self, *films, began=1000.0):
        self.films, self.began, self.streams = list(films), began, []

    def __call__(self, on_video, on_audio):
        play = self.films.pop(0) if len(self.films) > 1 else self.films[0]
        if isinstance(play, Exception):
            self.streams.append(play)
            raise play
        self.streams.append(Replay(play, on_video, on_audio, self.began + 100 * len(self.streams)))
        return self.streams[-1]


@pytest.fixture
def make():
    eyes = []

    def make(camera, **kw):
        extra = {k: kw.pop(k) for k in ("on_frame", "on_event", "state_file") if k in kw}
        eyes.append(LiveEye("desk", camera, EyeConfig(**{**QUICK, **kw}), **extra).start())
        return eyes[-1]
    yield make
    for e in eyes:
        e.close()


def until(test, seconds=6.0):
    end = time.time() + seconds
    while not test():
        assert time.time() < end, "did not happen in time"
        time.sleep(0.02)


def test_one_session_for_everyone_that_opens_on_demand_and_closes_by_itself(make):
    frames, events = [], []
    camera = Camera(film(60))
    eye = make(camera, on_frame=lambda f, meta: frames.append((f, meta)),
               on_event=lambda t, d: events.append(d["state"]))
    time.sleep(0.1)
    assert camera.streams == [] and eye.status()["state"] == "off"
    with pytest.raises(NoPicture, match="off"):
        eye.frame()
    eye.watch(5, "a test", "one")
    eye.watch(5, who="two")
    f = eye.frame(5)
    assert f.image.shape == (360, 640, 3) and len(camera.streams) == 1
    assert eye.frame(5, after=f.seq).seq > f.seq
    assert [w["who"] for w in eye.status()["watching"]] == ["one", "two"]
    eye.release("one")
    time.sleep(0.4)
    assert not camera.streams[0].stopped  # two still watches
    eye.release("two")
    until(lambda: camera.streams[0].stopped)
    until(lambda: eye.status()["state"] == "off")
    assert events == ["opening", "live", "off"]
    assert frames[0][1]["live"] and frames[0][1]["lag"] == "assumed" and frames[0][0].t < frames[0][0].arrived


def test_a_move_can_be_cut_out_afterwards_and_measures_the_delay(make):
    eye = make(Camera(film(12, ((4.0, 6.0),))))  # the pictures say 1000 s + film time, and he moves at 4..6
    eye.watch(30)
    until(lambda: eye.session and eye.session.pictures == 120)
    lag = eye.moved(1001.0, 1003.0)  # his body says he moved 3 s earlier
    assert lag["source"] == "measured" and lag["seconds"] == pytest.approx(3.0, abs=0.15)
    clip = eye.clip(1001.0, 1003.0)
    assert clip.t0 == pytest.approx(1001.0, abs=0.25) and clip.t1 == pytest.approx(1003.0, abs=0.25) and clip.mp4
    shots = eye.frames(1001.0, 1003.0, 5)
    assert len(shots) == 5 and [t for t, _ in shots] == sorted(t for t, _ in shots)
    assert shots[0][0] == pytest.approx(1001.0, abs=0.2) and shots[-1][0] == pytest.approx(1003.0, abs=0.2)
    t0, t1 = eye.last(2.0)
    assert t1 - t0 == 2.0 and t1 == pytest.approx(1008.9, abs=0.2)
    with pytest.raises(NoPicture, match="not arrived yet"):
        eye.clip(1020, 1022)
    with pytest.raises(NoPicture, match="gone"):
        eye.clip(900, 902)
    with pytest.raises(NoPicture, match="no sound"):
        eye.sound(1001, 1003)


def test_holes_in_the_picture_are_known(make):
    eye = make(Camera([p for p in film(12, ((4.0, 6.0),)) if not 4.45 < p[0] < 5.55 and not 8.0 < p[0] < 8.35]))
    eye.watch(30)
    until(lambda: eye.session and eye.session.pictures == 106)
    late = eye.lag.lag.seconds
    (a, b), = eye.holes(1003 - late, 1010 - late)
    assert (a + late, b + late) == pytest.approx((1004.4, 1005.6)) and eye.status()["session"]["missed_s"] == 1.2
    assert eye.holes(1005 - late, 1006 - late) == [(1005 - late, b)] and eye.holes(1006 - late, 1008 - late) == []
    assert eye.seen_until(1011 - late, 0) and not eye.seen_until(1013 - late, 0.1)


def test_a_live_view_that_ends_is_opened_again(make):
    camera = Camera(film(25), film(60))  # 25 s live, then Blink ends it
    eye = make(camera)
    eye.watch(30)
    until(lambda: len(camera.streams) == 2)
    assert eye.frame(5).session == 2 and camera.streams[0].stopped
    assert eye.sessions[0].ended.startswith("the live view ended after ") and eye.sessions[0].pictures == 250
    t0, t1 = eye.record(3.0)
    assert 3.0 <= t1 - t0 < 3.5


def test_an_old_still_picture_is_not_taken_for_a_live_view(make):
    placeholder = Camera(film(3, size=(320, 240)))
    eye = make(placeholder, retry_s=(60,))
    eye.watch(30)
    until(lambda: eye.status()["problem"])
    assert "old still picture" in eye.status()["problem"] and eye.status()["state"] == "waiting"
    with pytest.raises(NoPicture, match="old still picture"):
        eye.frame()

    frozen = make(Camera(film(30, frozen=True, moves=())), still_s=3.0, retry_s=(60,))
    frozen.watch(30)
    until(lambda: "old still picture" in frozen.status()["problem"])


def test_what_only_the_owner_can_fix_is_not_tried_again_and_again(make):
    camera = Camera(hap.HapError("refused", "Homebridge refused the PIN"))
    eye = make(camera)
    eye.watch(30)
    until(lambda: eye.status()["problem"] == "Homebridge refused the PIN")
    time.sleep(0.4)
    assert len(camera.streams) == 1 and eye.status()["retry_in_s"] >= 3

    flaky = Camera(hap.HapError("unreachable", "no answer"), hap.HapError("unreachable", "no answer"), film(60))
    eye = make(flaky)
    eye.watch(30)
    assert eye.frame(5) and len(flaky.streams) == 3 and eye.status()["problem"] == ""


def test_the_daily_limit_holds_across_restarts(make, tmp_path):
    state = tmp_path / "eye.json"
    state.write_text(json.dumps({"day": time.strftime("%Y-%m-%d"), "seconds": 600.0, "sessions": 4, "count": 9}))
    camera = Camera(film(60))
    eye = make(camera, state_file=state, daily_minutes=10)
    eye.watch(30)
    until(lambda: eye.status()["state"] == "blocked")
    assert "10 minutes" in eye.status()["problem"] and camera.streams == []
    state.write_text(json.dumps({"day": "2020-01-01", "seconds": 600.0, "sessions": 4, "count": 9}))
    eye = make(camera, state_file=state, daily_minutes=10)
    eye.watch(30)
    assert eye.frame(5).session == 10  # a new day; the numbering goes on
    eye.close()
    assert json.loads(state.read_text())["sessions"] == 1


# ---- with a real HomeKit camera on the other end --------------------------------------------------------------------

def homekit(pictures, maker="Blink"):
    camera = HomeKitCamera(pictures)
    found = hap.cameras([camera_service("Desk", camera.port, maker)])[0]
    return camera, lambda video, audio: hap.LiveStream(found, "111-22-333", video, audio)


def test_a_stream_over_the_network(make):
    camera, open_stream = homekit(film(60, ()))
    eye = make(open_stream, linger_s=0.0)
    eye.watch(30)
    f = eye.frame(5)
    assert f.image.shape == (360, 640, 3) and time.time() - f.arrived < 1
    assert camera.asked == {"width": 320, "height": 240}  # what only the plugin's still picture obeys
    time.sleep(1.0)
    s = eye.status()["session"]
    assert s["lost"] == 0 and s["pictures"] >= 10 and s["offset"] + 0.2 < time.time()
    first = eye.frame(1)
    assert first.arrived - (first.t + eye.lag.lag.seconds) < 0.3  # the time comes from the stream, not from jitter
    eye.release()
    until(lambda: not camera.busy)  # the camera was told that we are done


def test_the_camera_says_nothing_when_it_ends_a_stream(make):
    camera, open_stream = homekit(film(60, ()), maker="Other")
    eye = make(open_stream, retry_s=(60,))
    eye.watch(30)
    eye.frame(5)
    assert camera.asked == {"width": 1280, "height": 720}
    camera.end()
    until(lambda: eye.sessions, 5)
    assert eye.sessions[0].ended.startswith("the live view ended after ")


def test_a_wrong_pin_and_a_busy_camera_say_so():
    camera, open_stream = homekit(film(60, ()))
    found = hap.cameras([camera_service("Desk", camera.port)])[0]
    with pytest.raises(hap.HapError) as e:
        hap.LiveStream(found, "999-99-999", None, None)
    assert e.value.code == "refused"
    camera.busy = True
    with pytest.raises(hap.HapError) as e:
        open_stream(None, None)
    assert e.value.code == "busy"
