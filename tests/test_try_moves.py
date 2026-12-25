"""tools/try_moves.py: what the desk camera says decides whether a round goes on."""

import importlib.util
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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
                       "free_cm": {"left": 14}}
    assert try_moves.may_go("step_left", 4) and not try_moves.may_go("wave_left")  # which nobody had to ask for
    with pytest.raises(ValueError, match="left 14 of 15 cm"):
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


def test_by_feel_he_stays_near_while_nobody_sees_his_feet(camera):
    """Since 2026-12-24 the picture ends above his feet, and the camera stays as it is."""
    camera["where"] = seen = {"visible": True, "feet": False, "pose": "standing", "somebody": "nobody",
                              "cables": "unclear", "place": "unclear", "may_walk": False, "may_go": [], "room": {},
                              "why_not": "his feet are not in the picture", "free_cm": {}}
    at = {"ahead_cm": 0, "left_cm": 0, "turned_deg": 0}
    assert try_moves.may_go("walk_forward", 4, at) and try_moves.may_go("turn_left", 3, at)
    with pytest.raises(ValueError, match="his feet are not in the picture"):
        try_moves.may_go("walk_forward")  # unless somebody asked for it like that
    for name, count, where in (("walk_forward", 8, at), ("walk_forward", 4, at | {"ahead_cm": 20}),
                               ("walk_backward", 4, at | {"ahead_cm": 20, "turned_deg": 170}),
                               ("step_left", 4, at | {"left_cm": 26})):
        with pytest.raises(ValueError, match="cm from where he began"):
            try_moves.may_go(name, count, where)
    assert try_moves.may_go("walk_backward", 4, at | {"ahead_cm": 44})  # the way back is free
    assert try_moves.may_go("kneel", 1, at)  # then `known` decides
    assert try_moves.out_of_place("walk_forward", None, by_feel=True) == (None, seen)
    assert "unclear" in try_moves.out_of_place("walk_forward", None)[0]
    for what in {"somebody": "in the picture"}, {"cables": "tight"}, {"pose": "lying"}, {"visible": False}:
        camera["where"] = seen | what
        with pytest.raises(ValueError, match="not now"):
            try_moves.may_go("step_left", 1, at)
        assert try_moves.out_of_place("step_left", None, by_feel=True)[0]


def test_by_feel_he_looks_at_the_floor_before_steps_ahead(monkeypatch, capsys):
    asked, up = [], []

    def looks(turning, *what):
        asked.append(what)
        return try_moves.way.Free(29.0, "a black cable")

    monkeypatch.setattr(try_moves.way, "ahead", looks)
    monkeypatch.setattr(try_moves, "Turning", lambda body: SimpleNamespace(straighten=lambda: up.append(True)))
    assert try_moves.he_looks("walk_forward", 4) == 29
    assert "he sees 29 cm of free floor in front of him, then a black cable" in capsys.readouterr().out and up
    for name, count, cm in ("walk_forward", 6, 34), ("kneel", 1, 37):
        with pytest.raises(ValueError, match=f"not enough floor in front of him: 29 of {cm} cm"):
            try_moves.he_looks(name, count)
    assert try_moves.he_looks("lie_down", 1) == 29
    assert asked == [(), (), ("kneel down", 0.19), ("lie down on his back", 0.32)]  # so wide has the strip to be

    def looks(turning, *what):
        raise why

    monkeypatch.setattr(try_moves.way, "ahead", looks)
    why = try_moves.BodyError("my camera is not there")
    assert try_moves.he_looks("walk_forward", 6) is None  # then by feel alone
    assert "he cannot look at the floor himself: my camera is not there" in capsys.readouterr().out
    why = try_moves.Ended("I was told to stop")
    with pytest.raises(try_moves.Over, match="told to stop"):  # and nobody goes on after that
        try_moves.he_looks("walk_forward", 6)
    capsys.readouterr()
    assert try_moves.he_looks("walk_backward", 6) is None and not capsys.readouterr().out


def test_by_feel_down_to_the_floor_only_where_it_is_known_to_be_free():
    """On 2026-12-24 he fell on his back four times and on his face twice where nobody sees his feet, and got up."""
    at = {"ahead_cm": 0, "left_cm": 0, "turned_deg": 0}
    try_moves.known("lie_down", at, 40, None)
    try_moves.known("lie_down_front", at, 40, 70)  # he has looked in front of him
    for name, where, free, sees, why in (
            ("kneel", at, 0, 70, "back 0 of 12 cm, left 0 of 19 cm, right 0 of 19 cm"),
            ("lie_down_front", at, 40, None, "forward 40 of 62 cm"),
            ("lie_down", at | {"ahead_cm": -8}, 40, None, "back 32 of 35 cm"),
            ("lie_down", at | {"left_cm": 9}, 40, None, "left 31 of 32 cm"),
            ("lie_down", at | {"left_cm": 9, "turned_deg": -90}, 40, 25, "back 31 of 35 cm")):
        with pytest.raises(ValueError, match=f"known to be free: {why}$"):
            try_moves.known(name, where, free, sees)


def test_by_feel_goes_by_what_his_legs_tell():
    class Robot:
        def call(self, op):
            return {"tether": {"on": True, "ahead_cm": 12, "left_cm": -3, "turned_deg": 40}}

    assert try_moves.felt(Robot()) == {"ahead_cm": 12, "left_cm": -3, "turned_deg": 40}
    assert try_moves.felt(Robot(), {"ahead_cm": 10, "left_cm": 0}) == {"ahead_cm": 2, "left_cm": -3, "turned_deg": 40}


def test_down_to_the_floor_only_where_there_is_enough_of_it(camera):
    """On that picture a box stood 22 cm to his right: his arm would have hit it as he lay down."""
    free, room = {"forward": 50, "back": 50, "left": 55, "right": 22}, {"right": "little"}
    camera["where"] = {"may_walk": True, "why_not": "", "may_go": ["left"], "room": room, "free_cm": free}
    assert try_moves.may_go("kneel")
    for name in ("lie_down", "push_ups", "sit_down"):
        cm = try_moves.FLOOR[name][2]
        with pytest.raises(ValueError, match=f"floor around him: right 22 of {cm} cm$"):
            try_moves.may_go(name)
    free["right"] = 60
    assert try_moves.may_go("push_ups") and try_moves.may_go("lie_down")
    with pytest.raises(ValueError, match=f"forward 50 of {try_moves.FLOOR['lie_down_front'][0]} cm"):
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


def test_a_careful_round_ends_with_his_first_fall_and_asks_why(tmp_path, monkeypatch, capsys):
    """tonyd gets him up and finishes the move, so the job itself says "done"."""
    jobs = []

    class Robot:
        def state(self, fresh):
            return {"temps": {"1": 30}, "stop_latched": False, "battery_mv": 11_800, "lying": False}

        def call(self, op, move="", **_):
            if op == "moves":
                return {"moves": [{"name": n, "ok": True, "source": "basic moves"} for n in ("wave", "turn_left")]}
            if op == "skills":
                return {"details": {}}
            jobs.append(move)
            return {"job": {"id": len(jobs), "state": "done", "lying_after": False, "max_tilt_deg": 9, "yaw_deg": 20}}

    class Tape:
        __enter__ = lambda self: self  # noqa: E731
        __exit__ = lambda self, *_: None  # noqa: E731
        wait = save = lambda self, *_, **__: None  # noqa: E731
        events = property(lambda self: [{"event": "fell"}] if len(jobs) == 3 else [])

    (tmp_path / "recordings").mkdir()
    for n, name in enumerate(("wave", "turn_left", "turn_left-fell"), 1):
        np.savez(tmp_path / "recordings" / f"2026122{n}-{name}.npz", rows=np.zeros(1), about=json.dumps({"job": n}))
    for name, fake in {"TonydClient": Robot, "Tape": Tape, "robot_lock": nullcontext, "USER_DIR": tmp_path}.items():
        monkeypatch.setattr(try_moves, name, fake)
    asked = []
    monkeypatch.setattr(try_moves.subprocess, "run", lambda args, **_: asked.append(args[-1].name))
    monkeypatch.setattr(sys, "argv", ["try_moves.py", "--careful", "wave", "turn_left:2", "turn_left:2", "bow"])
    try_moves.main()
    assert jobs == ["wave", "turn_left", "turn_left"]
    assert asked == ["20261222-turn_left.npz", "20261223-turn_left-fell.npz"]  # every turn, and every fall
    out = capsys.readouterr().out
    assert "FELL" in out and "2 of 3 worked, 1 not tried (he fell)" in out


def test_without_a_recording_nobody_can_say_why(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(try_moves, "USER_DIR", tmp_path)
    monkeypatch.setattr(try_moves, "RECORDED_S", 0)
    assert not try_moves.explained({"id": 5})
    assert "nobody recorded it" in capsys.readouterr().out
