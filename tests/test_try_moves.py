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
    assert try_moves.out_of_place("wave_left", view) is None


def test_after_steps_he_has_to_be_seen_on_his_place(camera):
    good = {"did_it": "yes", "score": 90, "seen": "He steps.", "fix": "", "place": "on"}
    camera["where"] = {"place": "on"}
    assert try_moves.out_of_place("step_left", good) is None
    for place in "edge", "off", "unclear":
        camera["where"] = {"place": place}
        assert place in try_moves.out_of_place("step_left", good)
    camera["where"] = try_moves.desk.HomeError("no_picture", "nothing came")
    assert "nothing came" in try_moves.out_of_place("walk_backward", good)
    assert try_moves.out_of_place("bow", good) is None  # not asked: he stayed where he was
    assert "edge" in try_moves.out_of_place("bow", good | {"place": "edge"})


def test_he_only_goes_where_the_camera_sees_a_way(camera):
    """On the picture of 2026-12-22 a cable lay behind his right foot: only his left was free."""
    camera["where"] = {"may_walk": True, "why_not": "", "may_go": ["left"], "place": "on"}
    assert try_moves.may_go("step_left") and not try_moves.may_go("wave_left")  # which nobody had to ask for
    for name in "step_right", "walk_backward", "walk_forward", "turn_left":
        with pytest.raises(ValueError, match="he may go left"):
            try_moves.may_go(name)
    camera["where"] |= {"may_walk": False, "why_not": "his cables are tight", "may_go": []}
    with pytest.raises(ValueError, match="cables are tight"):
        try_moves.may_go("step_left")


def test_down_to_the_floor_only_where_there_is_plenty_of_it(camera):
    """On that picture a box stood 22 cm to his right: his arm would have hit it as he lay down."""
    room = {"forward": "plenty", "back": "plenty", "left": "plenty", "right": "little"}
    camera["where"] = {"may_walk": True, "why_not": "", "may_go": ["left"], "place": "on", "room": room}
    try_moves.may_go("kneel")
    try_moves.may_go("lie_down_front")
    for name in "lie_down", "push_ups":
        with pytest.raises(ValueError, match="floor around him: right little"):
            try_moves.may_go(name)
    room |= {"right": "plenty", "back": "cable"}
    try_moves.may_go("push_ups")
    with pytest.raises(ValueError, match="back cable"):
        try_moves.may_go("sit_down")


def test_it_knows_which_moves_leave_him_lying():
    assert all(map(try_moves.ends_lying, ("lie_down", "lie_down_front", "push_ups")))
    assert not any(map(try_moves.ends_lying, ("kneel", "sit_down", "wave", "walk_forward", "somebody_elses_move")))
