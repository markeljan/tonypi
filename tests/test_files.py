"""His own files, and a Tony who was switched off while he wrote them."""

import json
import os
import stat

from conftest import until

from tonypi.core import files
from tonypi.core.client import BodyClient
from tonypi.lab.calibration import Calibration
from tonypi.lab.dream import moves_he_knows
from tonypi.lab.library import Library
from tonypi.lab.moves import standing
from tonypi.lab.server import lab_token


def test_a_new_file_is_on_the_disk_before_it_has_its_name(tmp_path, monkeypatch):
    path, seen = tmp_path / "lab" / "one.json", []
    monkeypatch.setattr(files.os, "fsync", lambda fd: seen.append((path.exists(), os.fstat(fd).st_size)))
    files.keep(path, {"a": 1}, mode=0o600)
    assert seen == [(False, len(path.read_text()))] and files.kept(path) == {"a": 1}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    files.keep(path, {"a": 2})  # ext4 takes care of one that replaces another, and nobody waits
    files.keep(path.with_name("key"), "as it is")
    assert files.kept(path) == {"a": 2} and len(seen) == 2 and path.with_name("key").read_text() == "as it is"
    assert sorted(p.name for p in path.parent.iterdir()) == ["key", "one.json"]


def test_a_damaged_file_counts_as_none_and_the_log_says_so_once(tmp_path, caplog):
    path = tmp_path / "one.json"
    assert files.kept(path, {}) == {} and not caplog.messages
    for damaged in (b"", b'{"a": [1, 2', bytes(30), b"\xff\xfe"):
        path.write_bytes(damaged)
        assert files.kept(path) is None and files.kept(path, {}) == {}
    assert len(caplog.messages) == 1 and str(path) in caplog.messages[0]


def test_he_starts_and_moves_although_everything_he_kept_is_damaged(tmp_path, request, monkeypatch):
    """Until 2026-12-23 one such file was enough and his body program did not start, or refused every move."""
    user = tmp_path / "user"
    for name in ("calibration.json", "skills.json", "neck.json", "tether.json", "accelerometer.json", "motions/lift.json",
                 "moves/stand.json", "moves/mine.json", "lab/calibration.json", "lab/poses.json", "lab/trials.jsonl",
                 "lab/moves/crouch_2cm.json", "lab/reports/0a1b.json"):
        (user / name).parent.mkdir(parents=True, exist_ok=True)
        (user / name).write_text('{"half of')
    tony = request.getfixturevalue("tony")
    monkeypatch.setattr(tony.body, "check_eeprom", lambda max_age_s=0: None)
    pose = {sid: Calibration().to_pulse(sid, deg) for sid, deg in standing().items()}
    tony.puppet.pos.update(pose)
    until(lambda: tony.body.senses.positions() == pose)
    body = BodyClient()
    assert body.act("stand", wait=True)["state"] == "done"  # the one that every Tony has, not his own damaged one
    rows = {m["name"]: m for m in body.moves()}
    assert rows["stand"]["ok"] and "mine" not in rows and "crouch_2cm" not in rows
    assert tony.c.state()["tether"]["max_steps"] == 10 and "lift" not in {m["name"] for m in tony.c.call("motions")["motions"]}
    body.close()

    library = Library(user / "lab")
    assert library.own() == library.trials() == library.recent_reports() == [] and "stand" in library.poses()
    library.save({"name": "crouch_2cm", "keyframes": [{"ms": 700, "pose": {"left_knee": 60}}]})  # he finds it once more
    assert [r["name"] for r in library.own()] == ["crouch_2cm"] and json.loads((user / "lab/moves/crouch_2cm.json").read_text())
    assert len(moves_he_knows(library, user / "moves")) > 60


def test_a_damaged_key_is_made_anew_and_lets_nobody_in(tmp_path):
    """An empty one meant until 2026-12-23 that his page asked nobody in the house for a key."""
    key = lab_token(tmp_path)
    assert len(key) == 24 and lab_token(tmp_path) == key and stat.S_IMODE((tmp_path / "token").stat().st_mode) == 0o600
    for damaged in ("", key[:9], "\0" * 24):
        (tmp_path / "token").write_text(damaged)
        assert len(new := lab_token(tmp_path)) == 24 and new != key and lab_token(tmp_path) == new
