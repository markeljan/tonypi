"""Owner-supplied imports use synthetic fixtures, never vendor recordings or hardware."""
import importlib.util
import json
from pathlib import Path
import sqlite3

import pytest

from tonypi.motion.library import load

spec = importlib.util.spec_from_file_location("factory_import", Path(__file__).parents[1] / "tools/import_factory_motions.py")
importer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(importer)
FRAMES = [{"ms": 100, "pos": {"1": 510, "2": 490}}]


@pytest.fixture
def source(tmp_path):
    (folder := tmp_path / "source").mkdir()
    return folder


def write(path, frames=FRAMES):
    path.write_text(json.dumps({"frames": frames}))


def test_a_d6a_file_becomes_a_recording_and_again_is_no_change(source, tmp_path):
    with sqlite3.connect(source / "synthetic.d6a") as db:
        db.execute('CREATE TABLE ActionGroup ("Index" INTEGER, Time INTEGER, Servo1 INTEGER, Servo2 INTEGER)')
        db.execute("INSERT INTO ActionGroup VALUES (1, 100, 510, 490)")
    report = importer.import_actions(source, tmp_path / "dest")
    assert report["imported"] == ["synthetic"]
    assert load("synthetic", tmp_path / "dest").frames[0].pos == {1: 510, 2: 490}
    assert importer.import_actions(source, tmp_path / "dest") == report


def test_nothing_is_replaced_and_nothing_odd_is_taken(source, tmp_path):
    dest = tmp_path / "dest"
    with pytest.raises(ValueError, match="no action files"):
        importer.import_actions(source, dest)
    write(source / "mine.json")
    importer.import_actions(source, dest)
    write(source / "mine.json", [{"ms": 100, "pos": {"1": 530}}])
    with pytest.raises(ValueError, match="existing local action differs"):
        importer.import_actions(source, dest)
    (source / "copy").mkdir()
    write(source / "copy/mine.json")
    with pytest.raises(ValueError, match="conflicting source copies"):
        importer.import_actions(source, tmp_path / "other")
    for frames in [], [{"ms": 5, "pos": {"1": 500}}], [{"ms": 100, "pos": {"1": 1500}}]:
        write(source / "copy/mine.json", frames)
        with pytest.raises(ValueError, match="mine.json"):
            importer.import_actions(source / "copy", tmp_path / "other")
    assert not (tmp_path / "other").exists() and load("mine", dest).frames[0].pos == {1: 510, 2: 490}


def test_import_rejects_unignored_repository_destination(source, tmp_path, monkeypatch):
    write(source / "synthetic.json")
    monkeypatch.setattr(importer, "REPO_ROOT", tmp_path)
    with pytest.raises(ValueError, match="repository destinations"):
        importer.import_actions(source, tmp_path / "dest")
    assert importer.import_actions(source, tmp_path / "factory-motions")["imported"] == ["synthetic"]


def test_the_official_moves_ship_and_the_owners_own_come_first(tmp_path):
    from tonypi.motion.library import ORIGINAL_DIR, load, read_factory

    assert len(list(ORIGINAL_DIR.glob("*.json"))) == 116 and "Hiwonder" in (ORIGINAL_DIR / "LICENSE").read_text()
    assert load("go_forward", tmp_path).frames == load("go_forward", ORIGINAL_DIR).frames
    (tmp_path / "go_forward.json").write_text('{"name": "mine", "frames": []}')
    assert read_factory("go_forward", tmp_path)["name"] == "mine"
    with pytest.raises(ValueError, match="missing"):
        load("moonwalk", tmp_path)
