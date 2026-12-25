"""He looks at the floor in front of him before he walks (motion/way.py)."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from tonypi.core.client import BodyError
from tonypi.motion import neck, way
from tonypi.motion.around import View
from tonypi.motion.way import FREE, LINES, TILT, TOES, Free, ahead, drawn, place, spot
from tonypi.tonyd.place import seen_from

cv2 = pytest.importorskip("cv2")
PIXELS = np.stack(np.meshgrid(np.arange(640.0), np.arange(480.0)), -1).reshape(-1, 2)
SAID = {"clear": True, "what": "a black cable.", "free_cm": 42, "somebody": False, "feet_x": -1, "feet_y": 0}


def looks(lean=0.0, tilt=TILT, pan=0.0, light=150):
    """What he sees of an even floor, and where on it every pixel is: metres ahead of his toes and to his left."""
    up = (-math.cos(math.radians(lean)), 0.0, math.sin(math.radians(lean)))
    rays, lens = neck.Lens.load().rays(PIXELS) @ (neck.attitude(up) @ neck.axes(pan, tilt)).T, seen_from(up, pan, tilt)
    far = np.where(rays[:, 2] < -0.02, -lens[2] / np.minimum(rays[:, 2], -0.02), np.nan)
    at = np.stack([far * rays[:, 0] + lens[0] - TOES, far * rays[:, 1] + lens[1]], -1).reshape(480, 640, 2)
    return View(np.full((480, 640, 3), light, np.uint8), 30.0 + pan, up, tilt, pan), at


@pytest.mark.parametrize("how", [{}, {"lean": 4.0}, {"lean": -3.0, "tilt": -38.0}, {"pan": 9.0}])
def test_the_strip_lies_on_the_floor_in_front_of_his_feet(how):
    view, at = looks(**how)
    blue, _, red = np.moveaxis(drawn(view), 2, 0).astype(int)
    x, y = at[red - blue > 120].T  # yellow on grey
    assert abs(y).min() > way.HALF - 0.005  # nothing in the strip is covered
    edge = abs(y) < way.HALF + 0.005
    assert -0.01 < x[edge].min() < 0.2 and x[edge].max() == pytest.approx(LINES[-1] / 100, abs=0.02)
    off = np.abs(x[~edge & (y > 0)][:, None] - np.array(LINES) / 100)  # the marks to his left, where no numbers are
    assert off.min(1).max() < 0.012 and set(off.argmin(1)) == set(range(len(LINES))) and (y < -way.HALF - way.MARK).any()


@pytest.mark.parametrize("how", [{}, {"lean": 4.0}, {"lean": -3.0, "tilt": -38.0}, {"pan": 9.0}])
def test_a_point_in_his_picture_is_a_place_on_the_floor(how):
    view, _ = looks(**how)
    for ahead_m, left_m in ((0.3, 0.0), (0.7, 0.2), (1.3, -0.4), (2.2, 0.3)):
        x, y, seen = (float(k) for k in spot(view, ahead_m, left_m))
        assert seen and place(view, x / 640, y / 480) == pytest.approx(
            (math.hypot(ahead_m, left_m), math.degrees(math.atan2(left_m, ahead_m))), abs=0.02)
    assert place(looks(tilt=0.0)[0], 0.5, 0.4) is None  # the wall


class Him:
    """A Turning whose neck and legs do what they are told."""

    def __init__(self, light=150, noise=0.0, stuck=False):
        self.light, self.noise, self.stuck, self.did, self.dice = light, noise, stuck, [], np.random.default_rng(0)
        self.tilt = 0.0

    def bend(self, hold_s):
        self.did.append("bends")

    def glance(self, tilt):
        if self.stuck:
            raise BodyError("my neck is locked")
        self.did.append(tilt)
        self.tilt = tilt
        return self._seen()

    def view(self):
        self.did.append("looks")
        return self._seen()

    def _seen(self):
        view, _ = looks(light=self.light)
        grain = self.dice.normal(0, self.noise, view.bgr.shape) if self.noise else 0
        return View(np.clip(view.bgr + grain, 0, 255).astype(np.uint8), view.heading, view.up, view.tilt)


def test_he_looks_down_and_says_how_far_the_floor_is_free():
    him, asked = Him(), []

    def ask(prompt, jpeg):
        asked.append((prompt, cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1)))
        return SAID

    assert ahead(him, ask=ask) == Free(42.0, "a black cable") and him.did == ["bends", TILT]
    (prompt, picture), = asked
    assert "on the carpet" in prompt and picture.shape == (480, 640, 3)
    assert np.abs(picture.astype(int) - drawn(looks()[0])).mean() < 3  # the strip is on it
    assert ahead(him, ask=lambda *_: SAID | {"free_cm": 900, "what": ""}) == Free(LINES[-1])  # no further than he has seen
    assert set(SAID) == set(FREE["required"]) == set(FREE["properties"])
    ahead(him, "lie down on his front", 0.36, ask)
    assert "He wants to lie down on his front and" in asked[-1][0]
    wide, narrow = (np.abs(asked[-1][1].astype(int) - drawn(looks()[0], half)).mean() for half in (0.36, 0.1))
    assert wide < 3 < narrow


def test_he_knows_how_far_away_somebodys_feet_are_and_keeps_his_head_down():
    him, (x, y, _) = Him(), spot(looks()[0], 1.2, -0.3)
    said = SAID | {"what": "", "free_cm": 80, "feet_x": round(1000 * float(x) / 640), "feet_y": round(1000 * float(y) / 480)}
    for _ in range(2):
        free = ahead(him, ask=lambda *_: said)
        assert free.cm == 80 and not free.somebody and free.feet == pytest.approx((1.24, -14.0), abs=0.15)
    assert him.did == ["bends", TILT, "bends", "looks"]
    assert ahead(him, ask=lambda *_: said | {"feet_y": 0}).feet is None  # above the horizon


def test_in_the_dark_he_lays_pictures_on_top_of_each_other_or_says_that_it_is_too_dark():
    seen = []
    ahead(Him(light=25, noise=12), ask=lambda prompt, jpeg: seen.append(cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1)) or SAID)
    plain = seen[0][-20:, :100]  # beside the strip
    assert 100 < plain.mean() < 140 and plain.std() < 0.6 * 12 * 120 / 25
    with pytest.raises(BodyError, match="too dark"):
        ahead(Him(light=5), ask=lambda *_: SAID)


def test_he_says_why_he_does_not_know():
    with pytest.raises(BodyError, match="can't make out the floor"):
        ahead(Him(), ask=lambda *_: SAID | {"clear": False})
    with pytest.raises(BodyError, match="locked"):
        ahead(Him(stuck=True), ask=lambda *_: SAID)


def test_without_a_model_he_says_so(monkeypatch):
    from tonypi.mind import models

    def nobody_answers(*args, **kwargs):
        raise models.NoModel("claude: not signed in")

    monkeypatch.setattr(models, "ask", nobody_answers)
    with pytest.raises(BodyError, match="not signed in"):
        ahead(Him())


def test_the_tool_that_tries_it_draws_the_same_floor(monkeypatch):
    monkeypatch.syspath_prepend("tools")
    from way_eval import free

    room = SimpleNamespace(edge=(0.5, 1.0, 1.0), things=[], cables=[])
    assert free(room) == (45, "edge")  # half a metre from the middle of his soles, so 45 cm from his toes
