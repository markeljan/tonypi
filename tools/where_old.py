"""Temporary, for a comparison only: the same drawn rooms, judged by judge.py as it is on main (bd1d16d)."""

import subprocess
import sys
import types

from tonypi.home import judge

old = types.ModuleType("old_judge")
source = subprocess.run(["git", "show", "bd1d16d:src/tonypi/home/judge.py"], check=True, capture_output=True, text=True).stdout
exec(compile(source, "old_judge.py", "exec"), old.__dict__)
NAMES = {"camera": "near", "away": "far"}


def where(picture, place):
    got = old.where(picture, place, judge.ask_model)
    return {**got, "faces": NAMES.get(got["faces"], got["faces"]), "free_cm": {}}


judge.where = where

import where_eval  # noqa: E402

sys.exit(where_eval.main())
