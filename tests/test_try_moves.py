"""tools/try_moves.py: what the desk camera says decides whether a round goes on."""

import importlib.util
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
spec = importlib.util.spec_from_file_location("try_moves", TOOLS / "try_moves.py")
try_moves = importlib.util.module_from_spec(spec)
spec.loader.exec_module(try_moves)


@pytest.fixture
def camera(monkeypatch):
    """Says what the test puts into it; an exception is raised."""
    says = {}

    def answer(what):
        if isinstance(says[what], Exception):
            raise says[what]
        return says[what]

    monkeypatch.setattr(try_moves.desk, "verdict", lambda job: answer("verdict"))
    monkeypatch.setattr(try_moves.desk, "where", lambda: answer("where"))
    return says


def test_a_verdict_without_a_picture_is_no_reason_to_stop(camera, capsys):
    """The camera's Wi-Fi leaves gaps. The first round on the real body crashed on one (2026-12-22)."""
    camera["verdict"] = {"did_it": "unclear", "score": None, "no_verdict": "the camera sent no picture for 2.6 s"}
    view = try_moves.looked({"id": 3})
    assert "sent no picture for 2.6 s" in capsys.readouterr().out
    assert try_moves.out_of_place("wave_left", view) == (None, None)


def test_after_steps_he_has_to_be_seen_on_his_place(camera):
    good = {"did_it": "yes", "score": 90, "seen": "He steps.", "fix": "", "place": "on"}
    camera["where"] = {"place": "on"}
    assert try_moves.out_of_place("step_left", good) == (None, {"place": "on"})
    for place in "edge", "off", "unclear":
        camera["where"] = {"place": place}
        assert place in try_moves.out_of_place("step_left", good)[0]
    camera["where"] = try_moves.desk.HomeError("no_picture", "nothing came")
    assert "nothing came" in try_moves.out_of_place("walk_backward", good)[0]
    assert try_moves.out_of_place("bow", good) == (None, None)  # not asked: he stayed where he was
    assert "edge" in try_moves.out_of_place("bow", good | {"place": "edge"})[0]


def test_he_only_goes_where_the_camera_sees_a_way(camera):
    """On the picture of 2026-12-22 a cable lay behind his right foot: only his left was free."""
    camera["where"] = {"may_walk": True, "why_not": "", "may_go": ["left"], "place": "on", "room": {"left": "little"},
                       "free_cm": {"left": 15}}
    assert try_moves.may_go("step_left", 4) and not try_moves.may_go("wave_left")  # which nobody had to ask for
    with pytest.raises(ValueError, match="left 15 of 16 cm"):
        try_moves.may_go("step_left", 5)
    for name in "step_right", "walk_backward", "walk_forward", "turn_left":
        with pytest.raises(ValueError, match="he may go left"):
            try_moves.may_go(name)
    camera["where"] |= {"may_walk": False, "why_not": "his cables are tight", "may_go": []}
    with pytest.raises(ValueError, match="cables are tight"):
        try_moves.may_go("step_left")


def test_cut_off_by_the_edge_he_may_only_step_back_into_the_picture(camera):
    """On 2026-12-23 he stood with his back to the camera and too near to it: it did not see his feet."""
    camera["where"] = {"may_walk": False, "why_not": "not all of him is in the picture", "may_go": [],
                       "pose": "standing", "place": "unclear", "cables": "unclear", "somebody": "nobody",
                       "into_view": ["forward"], "room": {"forward": "plenty"}, "free_cm": {"forward": 90}}
    assert try_moves.may_go("walk_forward", 2)
    for name, count in ("walk_forward", 3), ("step_left", 1), ("turn_left", 1), ("kneel", 1):
        with pytest.raises(ValueError, match="not all of him is in the picture"):
            try_moves.may_go(name, count)
    cut_off = dict(camera["where"])
    for what, why in (("somebody", "within his reach"), ("cables", "tight"), ("place", "off"), ("pose", "held")):
        camera["where"] = cut_off | {what: why, "why_not": why}
        with pytest.raises(ValueError, match=f"not now: {why}"):
            try_moves.may_go("walk_forward")
    camera["where"] = cut_off | {"free_cm": {"forward": 6}}
    with pytest.raises(ValueError, match="forward 6 of"):
        try_moves.may_go("walk_forward")


def test_down_to_the_floor_only_where_there_is_enough_of_it(camera):
    """On that picture a box stood 22 cm to his right: his arm would have hit it as he lay down."""
    free, room = {"forward": 50, "back": 45, "left": 55, "right": 22}, {"right": "little"}
    camera["where"] = {"may_walk": True, "why_not": "", "may_go": ["left"], "room": room, "free_cm": free}
    assert try_moves.may_go("kneel")
    for name in ("lie_down", "push_ups", "sit_down"):
        cm = try_moves.FLOOR[name][2]
        with pytest.raises(ValueError, match=f"floor around him: right 22 of {cm} cm$"):
            try_moves.may_go(name)
    free["right"] = 60
    assert try_moves.may_go("push_ups") and try_moves.may_go("lie_down")
    with pytest.raises(ValueError, match="forward 50 of 61 cm"):
        try_moves.may_go("lie_down_front")
    room["back"], free["left"] = "cable", None
    with pytest.raises(ValueError, match="back a cable, left unclear"):
        try_moves.may_go("sit_down")


def test_it_tells_where_he_sees_himself_on_the_carpet():
    placed = {"ahead_cm": -6.7, "left_cm": 4.0, "turned_deg": 38.0, "off_cm": 0.7, "points": 92, "job": 3}
    assert "-6.7 cm ahead, +4.0 to the left, turned +38.0. He was 0.7 cm off" in try_moves.on_the_carpet(placed)
    assert "does not recognize" in try_moves.on_the_carpet(None)


def test_it_knows_which_moves_leave_him_lying():
    assert all(map(try_moves.ends_lying, ("lie_down", "lie_down_front", "push_ups")))
    assert not any(map(try_moves.ends_lying, ("kneel", "sit_down", "wave", "walk_forward", "somebody_elses_move")))
