"""Homebridge's devices and the service around the desk camera, against stand-ins for both."""
import json
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

av = pytest.importorskip("av")
pytest.importorskip("pylibsrtp")
cv2 = pytest.importorskip("cv2")

from home_fakes import BLINK_SETTINGS, HomeKitCamera, Page, camera_service, film, service  # noqa: E402

from tonypi.core.files import keep  # noqa: E402
from tonypi.core.paths import user_dir  # noqa: E402
from tonypi.home import desk, homebridge, judge, moves, scan, settings  # noqa: E402
from tonypi.home import service as home_service  # noqa: E402
from tonypi.home.film import best  # noqa: E402
from tonypi.home.film import film as make_film  # noqa: E402
from tonypi.home.homebridge import Homebridge, HomebridgeError  # noqa: E402
from tonypi.mind.loop import describe  # noqa: E402

LAMP = service("Desk lamp", "Lightbulb", {"On": ("bool", 0), "Brightness": ("int", 40, {"minValue": 0,
                                                                                       "maxValue": 100})})
LOCK = service("Front door", "LockMechanism", {"LockTargetState": ("uint8", 1, {"validValues": [0, 1]})})


@pytest.fixture
def page():
    return Page([json.loads(json.dumps(s)) for s in (LAMP, LOCK)])


@pytest.fixture
def hb(page):
    return Homebridge(page.url, "tony", "right")


def test_devices_are_read_and_switched_within_their_limits(hb, page):
    lamp, lock = hb.devices()
    assert (lamp.name, lamp.kinds, lamp.state) == ("Desk lamp", ["light"], {"On": 0, "Brightness": 40})
    assert lock.guarded and not lamp.guarded
    assert hb.set("lamp", "on", "on") == {"device": "Desk lamp", "control": "On", "set": True, "now": "true"}
    assert page.asked[-2][2] == {"characteristicType": "On", "value": "true"}
    assert hb.set("desk lamp", "brightness", "55")["set"] == 55
    for args, says in ((("lamp", "brightness", 500), "0 to 100"), (("lamp", "on", "maybe"), "on or off"),
                       (("lamp", "colour", 1), "no single control"), (("fridge", "on", 1), "no device called")):
        with pytest.raises(HomebridgeError, match=says):
            hb.set(*args)


def test_a_lock_is_the_owners_to_open(hb):
    with pytest.raises(HomebridgeError, match="only the owner") as e:
        hb.set("front door", "lock target state", 0)
    assert e.value.code == "refused"
    assert hb.set("front door", "lock target state", 0, allow=["Front door"])["set"] == 0


def test_a_refused_login_is_not_repeated(page):
    hb = Homebridge(page.url, "tony", "wrong")
    for _ in range(3):
        with pytest.raises(HomebridgeError) as e:
            hb.devices()
        assert e.value.code == "setup"
    assert page.logins == 1  # more would lock the account
    page.token = "expired"
    good = Homebridge(page.url, "tony", "right")
    good.devices()
    page.token = "expired again"
    assert len(good.devices()) == 2 and page.logins == 3  # signed out meanwhile: signs in once more


def test_no_homebridge_says_what_to_do(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "CONFIG", tmp_path / "home.json")
    with pytest.raises(HomebridgeError, match="not set up") as e:
        Homebridge.from_settings()
    assert e.value.code == "setup"
    with pytest.raises(HomebridgeError) as e:
        Homebridge("http://127.0.0.1:9", "a", "b").devices()
    assert e.value.code == "unreachable"


SCHEMA = {"pluginAlias": "Blink", "pluginType": "platform", "schema": {"properties": {
    "name": {"type": "string", "default": "Blink"}, "username": {"type": "string", "required": True},
    "password": {"type": "string", "format": "password", "required": True}, "pin": {"type": "string"},
    "enable-audio": {"type": "boolean", "default": False}}}}


def test_a_plugin_is_set_up_without_its_secrets(hb, page):
    page.answers |= {"GET /plugins/config-schema/blink": SCHEMA, "GET /config-editor/plugin/blink": [],
                     "POST /config-editor/plugin/blink": []}
    options = hb.options("blink")
    assert set(options["settings"]) == {"name", "enable-audio"}
    assert options["owner_types"] == ["username", "password", "pin"] and options["required"] == ["username", "password"]
    done = hb.configure("blink", {"enable-audio": True})
    assert done["owner_still_types"] == ["username", "password"] and done["page"]
    sent = page.asked[-1][2][0]
    assert sent["enable-audio"] is True and sent["name"] == "Blink" and sent["_bridge"]["port"] == 5555
    page.answers["GET /config-editor/plugin/blink"] = [{"name": "Blink", "password": "x", "username": "y"}]
    assert hb.configure("blink", {"enable-audio": False})["owner_still_types"] == []
    assert page.asked[-1][2] == [{"name": "Blink", "password": "x", "username": "y", "enable-audio": False}]
    for key in ("password", "pin", "apiKey", "access_token"):
        with pytest.raises(HomebridgeError, match="the owner types these"):
            hb.configure("blink", {key: "secret"})


def test_only_verified_plugins_are_installed(hb, page):
    page.answers["GET /plugins/lookup/evil"] = {"name": "evil", "verifiedPlugin": False}
    with pytest.raises(HomebridgeError, match="not verified"):
        hb.install("evil")


def test_harmless_settings_are_not_secrets():
    assert not any(homebridge.is_secret(k, {}) for k in ("name", "platform", "camera-status-polling-seconds", "mode"))


# ---- the service ----------------------------------------------------------------------------------------------------

@pytest.fixture
def home(monkeypatch, tmp_path):
    """tonypi-home with a desk camera in which Tony waves after 1 s and after 6 s, answering on its own port."""
    camera = HomeKitCamera(film(60, ((1.0, 2.5), (6.0, 7.5))))
    page = Page([camera_service("Desk", camera.port), json.loads(json.dumps(LAMP)), json.loads(json.dumps(LOCK))])
    monkeypatch.setattr(settings, "CONFIG", tmp_path / "home.json")
    monkeypatch.setattr(settings, "DATA", tmp_path / "data")
    settings.CONFIG.write_text(json.dumps({
        "homebridge": {"url": page.url, "username": "tony", "password": "right"}, "auto_watch": True}))
    monkeypatch.setattr(home_service, "_about", lambda move: "raises one arm")
    home = home_service.Home()
    server = ThreadingHTTPServer(("127.0.0.1", 0), type("H", (home_service.Handler,), {"home": home}))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(desk, "EYE_URL", f"http://127.0.0.1:{server.server_port}")
    home.camera, home.page, home.events = camera, page, []
    monkeypatch.setattr(home, "publish", lambda topic, data: home.events.append((topic, data)))
    home.scorer.publish = home.publish
    yield home
    home.close()
    server.shutdown()


def test_nobody_is_filmed_unless_somebody_wants_it(home):
    settings.CONFIG.write_text(json.dumps({"homebridge": settings.load()["homebridge"]}))
    now = time.time()
    for topic, data in (("heard", {"text": "Teddy?"}), ("moving", {"move": "wave_left"}), ("state", {"mode": "active"}),
                        ("moved", {"move": "turn_left", "job": 1, "t_start": now, "t_end": now})):
        home._on_event(SimpleNamespace(topic=topic, src="tonyd", data=data))
    assert home.desk.status()["watching"] == [] and home.desk.session is None and not home._look_now.is_set()


def test_the_service_shows_the_desk(home):
    a = desk.get("picture")
    assert a.data[:2] == b"\xff\xd8" and 0.2 <= float(a.headers["x-age-s"]) < 2
    clip = desk.get("clip", last=1.0)
    assert b"ftyp" in clip.data[:12] and float(clip.headers["x-to"]) - float(clip.headers["x-from"]) >= 0.9
    assert desk.get("sheet", last=1.0, n=4).data[:2] == b"\xff\xd8"
    status = desk.get("status").json()
    assert status["homebridge"]["cameras"][0]["name"] == "Desk" and status["eyes"]["desk"]["state"] == "live"
    assert home.desk.cfg.daily_minutes == home_service.PLUGGED_IN_MINUTES
    assert home.eye("Desk") is home.desk  # by its own name it is the same live view, not a second viewer
    with pytest.raises(desk.HomeError, match="which camera") as e:
        desk.get("picture", camera="garage")
    assert e.value.code == "not_found"
    for bad in ({"last": "soon"}, {"colour": "red"}):
        with pytest.raises(desk.HomeError) as e:
            desk.get("clip", **bad)
        assert e.value.code == "bad_request"
    with pytest.raises(desk.HomeError) as e:
        desk.get("close")  # only get_ and post_ methods can be asked for
    assert e.value.code == "not_found"


def test_a_blink_camera_without_a_sign_in_says_so(home):
    home.page.answers[BLINK_SETTINGS] = [{"platform": "BlinkSecurity"}]
    with pytest.raises(desk.HomeError, match="Blink is not signed in") as e:
        desk.get("picture", wait=2)
    assert e.value.code == "no_picture"
    state = desk.get("status").json()["homebridge"]
    assert not state["ok"] and "tonypi-home blink" in state["problem"] and state["cameras"][0]["name"] == "Desk"


def test_a_finished_move_is_scored_with_its_pictures(home):
    asked = []
    home.scorer.ask = lambda prompt, images, schema: asked.append((prompt, images)) or {
        "visible": True, "did_it": "yes", "score": 90, "fell": False, "seen": "he waves", "fix": "", "whole": True,
        "place": "on", "him": [250, 300, 400, 900], "people": "somebody"}
    move = {"job": 7, "move": "wave", "count": 2, "result": "done", "max_tilt_deg": 4.0, "turn_deg": -1.0,
            "recoveries": 0}
    assert not home.scorer.add({**move, "t_start": 1.0, "t_end": 2.0})  # nobody watches
    with desk.watching("a test"):
        began = home.desk.session.offset
        assert not home.scorer.add({**move, "move": "look_left", "t_start": 1.0, "t_end": 2.0})
        home._on_event(SimpleNamespace(topic="moved", src="tonyd", data={
            **move, "t_start": began + 1.0, "t_end": began + 2.5}))  # this stand-in has no delay
        found = desk.verdict(7, 15, since=began)
    assert found["score"] == 90 and found["missed_s"] == 0
    prompt, (sheet, after) = asked[0]
    assert "His place is the carpet" in prompt and after[:2] == b"\xff\xd8" and found["place"] == "on"
    assert "wave, 2 times (raises one arm)" in prompt and "at most 4 degrees" in prompt and "-1 degrees" in prompt
    assert "never about people" in prompt and sheet[:2] == desk.get("sheet", job=7).data[:2] == b"\xff\xd8"
    photo, h, w = cv2.imread(found["photo"]), 360, 640  # only he with his arm is kept of the room, and no sound
    assert 0.15 * w < photo.shape[1] < 0.35 * w and 0.6 * h < photo.shape[0] < 0.75 * h and "box" not in found
    with av.open(found["clip"]) as clip:
        assert [(s.type, abs(s.width / s.height - photo.shape[1] / photo.shape[0]) < 0.03) for s in clip.streams] == [
            ("video", True)]
        assert 2.4 < len(list(clip.decode(video=0))) / 10 < 4.5
    kept = best(settings.DATA / "moves")
    assert [m["job"] for m in kept] == [7]
    seconds = make_film(kept, str(settings.DATA / "film.mp4"))
    with av.open(str(settings.DATA / "film.mp4")) as f:
        assert [s.type for s in f.streams] == ["video"] and 5 < seconds < 8  # title, move, a little around
        assert abs(float(f.streams[0].duration * f.streams[0].time_base) - seconds) < 0.1
    assert home.scorer.known(home._away) == found["him"]  # the next move is cut out around him
    home._on_event(SimpleNamespace(topic="fell", src="tonyd", data={}))
    assert home.scorer.known(home._away) == found["him"]  # he lies near there
    home._on_event(SimpleNamespace(topic="felt.lifted", src="tonyd", data={}))
    home.scorer.saw([1, 2, 3, 4], 5.0)  # an answer that comes late, about a picture from before that
    assert home.scorer.known(home._away) == []  # after somebody carried him nobody knows where he is
    score, = (d for t, d in home.events if t == "eval.desk")
    assert score["job"] == 7
    assert describe("eval.desk", score).startswith("wave, seen from the desk: it worked, 90 of 100. ")  # his memory
    assert {"auto", "a test"} & {w["why"] for w in home.desk.status()["watching"]} == set()  # released again
    assert any(w["who"] == "auto" for w in home.desk.status()["watching"])  # and Tony's moving keeps it open


def test_what_the_pictures_do_not_show_is_kept_but_has_no_score(home):
    says = {"visible": True, "did_it": "no", "score": 4, "fell": True, "seen": "He falls.", "fix": "",
            "him": [250, 300, 400, 900], "people": "nobody"}
    answers = {"sway": says, "kick": {**says, "visible": False, "score": 0, "seen": "Only a strip of him."},
               "bow": {**says, "did_it": "unclear", "seen": "Somebody stands before him."}}
    home.scorer.ask = lambda prompt, images, schema: next(a for name, a in answers.items() if f"to do: {name}" in prompt)
    with desk.watching("a test"):
        began = home.desk.session.offset
        for job, name in enumerate(answers, 1):
            home.scorer.add({"job": job, "move": name, "t_start": began + 1.0, "t_end": began + 2.0})
        sway, kick, bow = (desk.verdict(job, 15, since=began) for job in range(1, 4))
    assert (sway["did_it"], sway["score"], "no_verdict" in sway) == ("no", 4, False)  # the first one in this view
    assert (kick["score"], kick["did_it"], kick["visible"], bow["score"]) == (None, "unclear", False, None)
    assert kick["no_verdict"].endswith("Only a strip of him.")
    assert [d["text"] != "" for t, d in home.events if t == "eval.desk"] == [True, False, False]
    kept = {f.name.split("-job")[1] for f in (settings.DATA / "moves").iterdir()}  # only the words of the other two
    assert kept == {"1.json", "1.jpg", "1.photo.jpg", "1.mp4", "2.json", "3.json"} and best(settings.DATA / "moves") == []


def test_people_are_not_kept_unless_somebody_asks_for_a_film(home):
    says = {"visible": True, "did_it": "yes", "score": 80, "fell": False, "seen": "He waves.", "fix": "",
            "him": [250, 300, 400, 900]}
    who, wide = {"wave": "undressed", "bow": "a face", "kick": "undressed", "sway": "nobody"}, []
    home.scorer.ask = lambda prompt, images, schema: wide.append(cv2.imdecode(
        np.frombuffer(images[1], np.uint8), cv2.IMREAD_COLOR).shape[1]) or says | {
        "people": next(p for name, p in who.items() if f"to do: {name}" in prompt)}
    clip, with_sound = home.scorer.eye.clip, []
    home.scorer.eye.clip = lambda t0, t1, sound: with_sound.append(sound) or clip(t0, t1, sound)
    with desk.watching("a test"):
        began = home.desk.session.offset

        def moved(job, name):
            home.scorer.add({"job": job, "move": name, "t_start": began + 1.0, "t_end": began + 2.0})
            return desk.verdict(job, 15, since=began)

        wave, bow = moved(1, "wave"), moved(2, "bow")
        desk.post("watch", seconds=60, why="a film")  # as the voice does when somebody asks for a video of him
        kick, sway = moved(3, "kick"), moved(4, "sway")
    for undressed in wave, kick:
        assert undressed["score"] == 80 and not {"sheet", "photo", "clip"} & set(undressed)
    with av.open(bow["clip"]) as his, av.open(sway["clip"]) as whole:
        assert his.streams[0].width < 300 and whole.streams[0].width == 640
    assert with_sound == [False, True] and "box" not in bow and 100 < sway["box"][0] < 250 < 400 < sway["box"][2] < 600
    assert wide[0] == 640 > 400 > wide[1] and wide[2:] == [640, 640]  # known where he is, the judge sees only that ...
    assert 250 < bow["him"][0] < bow["him"][2] < 400  # ... and says where in it he is; of a film he sees all that is kept
    assert [m["job"] for m in best(settings.DATA / "moves")] == [4]  # a film is for others too: nobody's face
    assert 5 < make_film(best(settings.DATA / "moves"), str(settings.DATA / "film.mp4")) < 7
    assert len(list((settings.DATA / "moves").glob("*-job1.*"))) == 1


def test_a_move_that_fell_into_a_hole_is_not_judged_and_a_small_hole_is_told(home):
    home.camera.pictures = [p for p in home.camera.pictures if not 1.65 < p[0] < 2.25 and not 6.2 < p[0] < 7.4]
    asked = []
    home.scorer.ask = lambda prompt, images, schema: asked.append(prompt) or {
        "visible": True, "did_it": "yes", "score": 80, "fell": False, "seen": "he waves", "fix": "", "him": [],
        "people": "nobody"}
    with desk.watching("a test"):
        began = home.desk.session.offset
        for job, t0 in (1, 1.0), (2, 6.0):
            home.scorer.add({"job": job, "move": "wave", "t_start": began + t0, "t_end": began + t0 + 1.5})
        seen, missed = desk.verdict(1, 15, since=began), desk.verdict(2, 15, since=began)
    assert seen["score"] == 80 and seen["missed_s"] == pytest.approx(0.7, abs=0.1) and len(asked) == 1
    assert "sent nothing from +0." in asked[0] and 'answer did_it = "unclear"' in asked[0]
    assert missed["score"] is None and "sent no picture for 1." in missed["no_verdict"]


def test_the_score_comes_from_the_minds_models(monkeypatch):
    monkeypatch.setitem(sys.modules, "tonypi.mind.models", None)
    with pytest.raises(judge.NoVerdict, match="no vision model"):
        judge.ask_model("prompt", [b"jpeg"], moves.VERDICT)
    models = ModuleType("tonypi.mind.models")
    models.NoModel = type("NoModel", (RuntimeError,), {})
    models.ask = lambda prompt, images, schema, job: {"asked": (prompt, images, schema is moves.VERDICT, job)}
    monkeypatch.setitem(sys.modules, "tonypi.mind", ModuleType("tonypi.mind"))
    monkeypatch.setitem(sys.modules, "tonypi.mind.models", models)
    assert judge.ask_model("prompt", [b"jpeg"], moves.VERDICT) == {"asked": ("prompt", [b"jpeg"], True, "judge")}
    assert judge.ask_soon("prompt", [b"jpeg"], moves.VERDICT)["asked"][-1] == "ask"  # he waits for this one
    models.ask = lambda *a, **kw: (_ for _ in ()).throw(models.NoModel("every route is down"))
    with pytest.raises(judge.NoVerdict, match="every route is down"):
        judge.ask_model("prompt", [b"jpeg"], moves.VERDICT)
    for schema in (moves.VERDICT, judge.WHERE, judge.WHERE["properties"]["floor_cm"]):
        assert set(schema["required"]) == set(schema["properties"])  # OpenAI's strict schemas want all


FLOOR = {"near": 12, "near_left": 20, "left": 3, "far_left": 8, "far": 90, "far_right": 75, "right": 45, "near_right": -1}
SEEN = {"visible": True, "whole": True, "feet": True, "box": [400, 500, 600, 800], "pose": "standing", "faces": "near",
        "place": "on", "floor_cm": FLOOR, "cables": "free", "cable_at": [], "somebody": "in the picture",
        "seen": "He stands on the carpet."}


def test_where_he_is_and_whether_he_may_walk(home):
    settings.CONFIG.write_text(json.dumps({**settings.load(), "place": "the blue rug"}))
    asked = []
    home.ask = lambda prompt, images, schema: asked.append((prompt, len(images), schema)) or SEEN
    here = desk.where()
    assert home.scorer.him == SEEN["box"]
    assert here["may_walk"] and here["why_not"] == "" and here["seen"] == SEEN["seen"] and here["taken"] > 1e9
    assert here["room"] == {"forward": "little", "right": "none", "back": "plenty", "left": "plenty"}
    assert here["free_cm"] == {"forward": 12, "right": 3, "back": 90, "left": 45}
    assert here["may_go"] == ["forward", "back", "left", "turn"]
    cable = judge.where(b"", "", lambda *_: {**SEEN, "cable_at": ["right"]})  # on the picture's right: his left
    assert cable["may_walk"] and cable["room"]["left"] == "cable" and cable["may_go"] == ["forward", "back"]
    assert "the blue rug" in asked[0][0] and asked[0][1:] == (1, judge.WHERE)
    for faces, forward, right, back, left in (("far", 90, 45, 12, 3), ("left", 3, 90, 45, 12),
                                              ("near_left", 20, 8, 75, None), ("unclear",) + (None,) * 4):
        found = judge.where(b"", "", lambda *_, faces=faces: {**SEEN, "faces": faces})
        assert found["free_cm"] == ({} if faces == "unclear" else
                                    {"forward": forward, "right": right, "back": back, "left": left})
    slanted = judge.where(b"", "", lambda *_: {**SEEN, "faces": "near_left"})
    assert slanted["room"]["left"] == "unclear" and slanted["may_go"] == ["forward", "right", "back", "turn"]
    assert here["into_view"] == [] and here["aim"] == ""
    for box, faces, ways, aim in (
            ([120, 770, 340, 1000], "near", ["back"], "lower"),
            ([0, 700, 200, 995], "far", ["forward", "right"], "further to its left and lower"),
            ([800, 300, 1000, 900], "near", [], "further to its right"),
            ([800, 300, 1000, 900], "far", [], "further to its right"),
            ([120, 770, 340, 1000], "near_left", ["right", "back"], "lower"),  # both lead away from the camera
            ([0, 0, 200, 200], "unclear", [], "further to its left and higher"),
            ([300, 0, 600, 1000], "unclear", [], "from further away"), ([], "near", [], "")):
        found = judge.where(b"", "", lambda *_, c={"box": box, "faces": faces}: {**SEEN, **c})
        assert (found["into_view"], found["aim"]) == (ways, aim)
    headless = judge.where(b"", "", lambda *_: {**SEEN, "whole": False, "box": [400, 0, 600, 800]})
    assert headless["may_walk"] and headless["room"] == here["room"] and headless["aim"] == "higher"
    blocked = judge.where(b"", "", lambda *_: {**SEEN, "box": [0, 700, 200, 995], "cable_at": ["far"]})
    assert blocked["into_view"] == ["left"] and "back" not in blocked["may_go"]  # out of sight, but not over a cable
    for wrong, why in (({"whole": False, "feet": False}, "his feet are not"), ({"place": "edge"}, "at the edge"),
                       ({"pose": "lying"}, "he is lying"), ({"cables": "tight"}, "cables are tight"),
                       ({"somebody": "within his reach"}, "somebody"),
                       ({"visible": False, "feet": False, "faces": "unclear"}, "he is not in the picture")):
        there = judge.where(b"", "", lambda *_, w=wrong: {**SEEN, **w})
        assert not there["may_walk"] and there["may_go"] == [] and why in there["why_not"]

    def nobody(*_):
        raise judge.NoVerdict("every route is down")
    home.ask = nobody
    with pytest.raises(desk.HomeError, match="every route is down") as e:
        desk.where()
    assert e.value.code == "no_model"


def test_a_look_shows_no_more_of_the_room_than_it_has_to(home):
    look, sizes = dict(SEEN), []

    def ask(prompt, images, schema):
        sizes.append(cv2.imdecode(np.frombuffer(images[0], np.uint8), cv2.IMREAD_COLOR).shape[1::-1])
        return look if sizes[-1] != (640, 360) else SEEN

    def went(cm):
        home._on_event(SimpleNamespace(topic="moved", src="tonyd", data={
            "move": "sway", "job": 1, "t_start": time.time(), "t_end": time.time(), "went_cm": [cm, 0.0]}))
        desk.where()
        return sizes[-2:]

    home.ask, home.scorer.add = ask, lambda *_: None
    whole, near = (640, 360), (512, 226)
    desk.where()  # nobody knows where he is
    assert desk.where()["may_walk"] and sizes == [whole, near]
    assert home.scorer.him == [420, 686, 580, 875]  # in the whole picture again
    home.scorer.him = SEEN["box"]
    assert went(1.0) == [near, near]
    home.scorer.him = SEEN["box"]
    assert went(12.0)[1] == whole  # nobody saw him go there
    look.update(visible=False, feet=False, box=[])  # somebody turned the camera
    assert desk.where()["may_walk"] and sizes[-2:] == [near, whole] and home.scorer.him == SEEN["box"]


def test_he_says_once_that_his_camera_does_not_show_him_any_more(home):
    look, low = {}, {"whole": False, "feet": False, "box": [413, 762, 543, 1000], "pose": "unclear"}
    home.ask = lambda prompt, images, schema: look

    def says(**change):
        look.update(SEEN | change)
        before = len(home.events)
        desk.where()
        return [d["text"] for t, d in home.events[before:] if t == "warn" and d["kind"] == "desk camera"]

    assert says(**low) == []  # it stood like that before he looked for the first time
    assert says() == says(feet=False, pose="held") == []
    assert says(**low) == ["My camera on the desk doesn't show my feet any more, so I'd rather not walk around. "
                           "It would have to look lower."]
    home._missed -= home_service.MISSED_S
    assert says(**low) == []  # somebody wants it like that
    keep(user_dir() / "tether.json", {"on": False})  # without his cables he may walk where nobody sees him
    assert says() == says(**low) == []
    home._on_event(SimpleNamespace(topic="heard", src="voice", data={"text": "Teddy?"}))
    assert not home._look_now.is_set()
    keep(user_dir() / "tether.json", {"on": True})
    assert says() == [] and says(visible=False, feet=False, box=[]) == [
        "My camera on the desk doesn't show me any more, so I'd rather not walk around."]
    assert says() == says(**low) == []  # not again so soon


def test_the_last_look_is_remembered_until_he_goes_somewhere(home):
    def happens(topic, **data):
        home._on_event(SimpleNamespace(topic=topic, src="tonyd", data=data))

    def moves_(name, **more):
        now = time.time()
        happens("moving", move=name)
        happens("moved", move=name, job=1, result="done", t_start=now, t_end=now, **more)
        return now

    def known(age=900):
        try:
            return desk.where(wait_s=0, max_age_s=age)
        except desk.HomeError as e:
            assert e.code == "no_picture"

    def seen_by(seconds=20):
        end = time.time() + seconds
        while not (found := known()) and time.time() < end:
            time.sleep(0.1)
        return found

    asked = []
    home.ask = lambda prompt, images, schema: (asked.append(1), SEEN)[1]
    home.scorer.add = lambda *_: None
    assert known() is None and home.desk.session is None  # it does not even open the camera for that
    happens("heard", text="The weather is nice.", to_me=False)
    assert not home._look_now.is_set() and home._talked == 0
    happens("heard", text="Teddy, are you there?")
    first = seen_by()
    assert first["may_walk"] and first["age_s"] < 5 and len(asked) == 1
    happens("heard", text="How are you?")  # the same conversation
    moves_("wave_left", turn_deg=1.0)
    time.sleep(0.5)
    assert known()["taken"] == first["taken"] and known(age=0) is None and len(asked) == 1
    went = moves_("turn_left", turn_deg=24.0)  # and his body does not say how far that carried him
    assert known() is None
    then = seen_by()
    assert then["taken"] >= went + home_service.STILL_S - 0.2 and len(asked) == 2 and not then["reckoned"]
    home._talked = home._asked = 0.0  # nobody will send him anywhere: he does not look ahead
    moves_("turn_left", turn_deg=88.0, went_cm=[1.0, 0.5])
    moves_("walk_forward", turn_deg=1.0, went_cm=[13.2, 0.0])
    on = known()  # his steps are reckoned with, and nobody had to look again
    assert on["reckoned"] and on["taken"] == then["taken"] and on["faces"] == "right" and len(asked) == 2
    assert on["room"] == {"forward": "little", "right": "unclear", "back": "unclear", "left": "unclear"}
    happens("felt.lifted", text="Somebody lifts you.")
    assert known() is None
    assert desk.where()["taken"] > then["taken"] and len(asked) == 3  # who can wait gets a new one, and so does the next
    assert known() and len(asked) == 3
    happens("felt.slid", text="Someone moved me 12 cm back.", cm=12)
    assert known() is None and home.scorer.known(home._away) == []
    home._talked, home._where = 0.0, {}
    home.desk._today["seconds"] = 0.61 * 60 * home.desk.cfg.daily_minutes
    happens("heard", text="Hello?")
    assert not home._look_now.is_set()  # the rest of the day's minutes is for who asks


def test_a_look_goes_along_with_his_steps():
    look = {**SEEN, "floor_cm": {**dict.fromkeys(judge.SIDES, 100), "near": 40, "far_right": 20}}
    at = judge.carried(look)
    assert (at["free_cm"], at["reckoned"]) == ({"forward": 40, "right": 100, "back": 100, "left": 100}, False)
    walked = judge.carried(look, [(20, 0, 0)])  # 20 cm, and a quarter of that he may have been wrong
    assert walked["free_cm"] == {"forward": 15, "right": None, "back": None, "left": None} and walked["reckoned"]
    assert walked["room"]["forward"] == "little" and walked["may_walk"]
    left = judge.carried(look, [(0, 0, 45), (0, 0, 45)])  # he looked at the camera, now to the right side of the picture
    assert left["faces"] == "right" and left["free_cm"] == {"forward": 93, "right": 33, "back": None, "left": 93}
    between = judge.carried(look, [(0, 0, 112)])  # between right and far_right: the shorter way counts
    assert between["free_cm"]["forward"] == 11
    assert judge.carried(look, [(0, 0, 90), (30, 0, 0)])["free_cm"]["forward"] == 55
    assert judge.carried(look, [(0, 3, 0)])["free_cm"]["forward"] == 39  # a small step aside: still the same lane
    assert judge.carried({**look, "cable_at": ["right"]}, [(0, 0, 90)])["room"]["forward"] == "cable"
    assert judge.carried({**look, "faces": "unclear"}, [(0, 0, 90)])["room"] == {}


def test_the_agents_tools(home):
    import asyncio

    from mcp.server.mcpserver import MCPServer

    from tonypi.home import tools

    server = MCPServer("test")
    assert tools.register(server) == tools.NAMES == tuple(t.name for t in asyncio.run(server.list_tools()))

    def call(tool, /, **args):
        out = asyncio.run(server.call_tool(tool, args))
        return out.content if hasattr(out, "content") else out[0] if isinstance(out, tuple) else out

    text, picture = call("see_myself")
    assert text.text.endswith(" s ago.") and picture.type == "image"
    home.ask = lambda *asked: {**SEEN, "place": "edge"}
    assert '"why_not": "he is at the edge of his place"' in call("see_myself", where=True)[0].text
    assert [c.type for c in call("home_camera", show="video", seconds=1)] == ["text", "image"]
    assert "Desk lamp" in call("home_devices", name="lamp")[0].text
    assert '"now": "true"' in call("home_set", device="lamp", control="on", value="on")[0].text
    for name, args, says in (("home_set", {"device": "front door", "control": "lock", "value": "0"}, "only the owner"),
                             ("home_setup", {"do": "install"}, "needs what"),
                             ("home_setup", {"do": "restart"}, "is live now"),
                             ("see_myself", {"job": 99}, "not seen")):
        with pytest.raises(Exception, match=says):
            call(name, **args)


def test_a_dead_service_says_so(monkeypatch):
    monkeypatch.setattr(desk, "EYE_URL", "http://127.0.0.1:9")
    with pytest.raises(desk.HomeError, match="tonypi-home does not answer") as e:
        desk.get("status")
    assert e.value.code == "down"


def test_the_scan_joins_what_one_device_says(monkeypatch):
    zone = scan._described("_googlezone._tcp.local.", "77a0b1._googlezone._tcp.local.", "10.0.0.7", {})
    cast = scan._described("_googlecast._tcp.local.", "abc._googlecast._tcp.local.", "10.0.0.7",
                           {"fn": "Kitchen", "md": "Nest Mini"})
    hap = scan._described("_hap._tcp.local.", "Bulb 1._hap._tcp.local.", "10.0.0.20", {"md": "LB1", "sf": "1"})
    upnp = scan.Found("10.0.0.7", "", "Google", "", ["ssdp MediaRenderer"])
    monkeypatch.setattr(scan, "_mdns", lambda s: [hap, zone, cast])
    monkeypatch.setattr(scan, "_ssdp", lambda s: [upnp])
    monkeypatch.setattr(scan, "_own_addresses", lambda: {"10.0.0.1"})
    kitchen, bulb = scan.scan(1)
    assert (kitchen.name, kitchen.maker, kitchen.model) == ("Kitchen", "Google", "Nest Mini")
    assert kitchen.speaks == ["googlezone", "googlecast", "ssdp MediaRenderer"]
    assert bulb.name == "Bulb 1" and bulb.speaks == ["hap (HomeKit, not paired yet)"]


def test_a_device_page_is_read_only_from_the_device_itself(monkeypatch):
    from http.server import BaseHTTPRequestHandler

    class Device(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"<root><device><deviceType>urn:x:device:MediaRenderer:1</deviceType><friendlyName> TV "
                             b"</friendlyName><manufacturer>LG</manufacturer></device></root>")

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Device)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    f = scan._read_page("127.0.0.1", f"http://127.0.0.1:{server.server_port}/d.xml")
    assert (f.name, f.maker, f.speaks) == ("TV", "LG", ["ssdp MediaRenderer"])
    server.shutdown()


def test_the_album_shows_what_is_kept_and_nothing_else(monkeypatch, tmp_path):
    TestClient = pytest.importorskip("starlette.testclient").TestClient
    from starlette.applications import Starlette
    from starlette.routing import Mount

    from tonypi.home.album import app

    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setenv("TONYPI_USER_DIR", str(tmp_path / "user"))
    page = TestClient(Starlette(routes=[Mount("/desk", app())]))
    assert "Tony from the desk" in page.get("/desk").text and page.get("/desk/moves").json() == []
    folder = tmp_path / "moves"
    folder.mkdir()
    for n, name in enumerate(("bow", "wave")):
        base = folder / f"20261222-23000{n}-job{n}"
        base.with_suffix(".photo.jpg").write_bytes(b"photo")
        base.with_suffix(".mp4").write_bytes(b"0123456789")
        base.with_suffix(".json").write_text(json.dumps({
            "job": n, "move": name, "t_start": 5.0, "score": 80, "clip": str(base.with_suffix(".mp4")),
            "photo": str(base.with_suffix(".photo.jpg")), "people": "nobody"}))
    (folder / "20261221-230000-job9.json").write_text(json.dumps({  # from when the whole room was kept
        "job": 9, "move": "kick", "t_start": 4.0, "score": 80, "clip": "old.mp4", "photo": "old.photo.jpg"}))
    (folder / "20261222-230002-job2.json").write_text("{ half a file")
    (tmp_path / "secret.jpg").write_bytes(b"no")
    taken = tmp_path / "user/pictures/20261222-230100"  # by the voice, because somebody asked him to
    taken.parent.mkdir(parents=True)
    taken.with_suffix(".jpg").write_bytes(b"you")
    taken.with_suffix(".json").write_text(json.dumps({"t": 9.0, "eye": "head", "seen": "You are laughing."}))
    picture, wave, bow, old = page.get("/desk/moves").json()
    assert old["move"] == "kick" and not {"clip", "photo", "sheet"} & set(old)
    assert picture == {"t_start": 9.0, "eye": "head", "seen": "You are laughing.",
                       "photo": "pictures/20261222-230100.jpg"}
    assert page.get(f"/desk/{picture['photo']}").content == b"you"
    taken.with_suffix(".mp4").write_bytes(b"moving")
    assert page.get(f"/desk/{page.get('/desk/moves').json()[0]['clip']}").content == b"moving"
    assert wave["move"] == "wave" and wave["clip"] == "20261222-230001-job1.mp4" and "sheet" not in wave
    assert str(tmp_path) not in json.dumps([wave, bow])
    assert page.get(f"/desk/{bow['photo']}").content == b"photo"
    part = page.get(f"/desk/{bow['clip']}", headers={"Range": "bytes=2-4"})  # a phone plays nothing without this
    assert (part.status_code, part.content) == (206, b"234")
    for name in ("20261222-230001-job1.json", "..%2Fsecret.jpg", "%2e%2e/secret.jpg", "nothing.jpg",
                 "pictures/20261222-230100.json", "pictures/..%2F..%2Fsecret.jpg"):
        assert page.get(f"/desk/{name}").status_code == 404
