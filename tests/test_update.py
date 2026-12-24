"""tools/update.sh with a repository of its own: what becomes of the changes he made to his own code."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

UPDATE = Path(__file__).parents[1] / "tools/update.sh"
STANDINS = {"systemctl": '[ "$1" != is-active ]', "sudo": 'exec "$@"', "uv": "", "sync": ""}


def program(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{text}\n")
    path.chmod(0o755)


class Robot:
    """GitHub, his checkout of it, and a computer on which nothing but git is real."""

    def __init__(self, root: Path) -> None:
        self.root, self.source, self.his = root, root / "source", root / "tonypi"
        for name, text in STANDINS.items():
            program(root / "bin" / name, text)
        self.env = {**os.environ, "HOME": str(root), "PATH": f"{root / 'bin'}:{os.environ['PATH']}", "GIT_CONFIG_NOSYSTEM": "1",
                    "TONYPI_REPO": str(self.his), "TONYPI_UNITS": str(root / "units"), "TONYPI_LIB": str(root / "lib")}
        (root / "units").mkdir()
        (root / ".gitconfig").write_text("[user]\nname = Tony\nemail = tony@example.org\n[init]\ndefaultBranch = main\n")
        self.git(root, "init", "-q", str(self.source))
        (self.source / "provision/systemd").mkdir(parents=True)
        (self.source / "provision/systemd/tonypi-tonyd.service").write_text("[Service]\n")
        (self.source / ".gitignore").write_text(".venv\n")
        self.commit(self.source, "first", walk="slow\n", talk="hello\n")
        self.git(root, "clone", "-q", str(self.source), str(self.his))
        for name in ("python", "tonypi-sim"):
            program(self.his / ".venv/bin" / name, "exit 0")

    def git(self, where: Path, *args: str) -> str:
        got = subprocess.run(["git", "-C", str(where), *args], env=self.env, check=True, capture_output=True, text=True)
        return got.stdout.strip()

    def commit(self, where: Path, message: str, **files: str) -> str:
        for name, text in files.items():
            (where / name).write_text(text)
        self.git(where, "add", "-A")
        self.git(where, "commit", "-q", "-m", message)
        return self.git(where, "rev-parse", "--short", "HEAD")

    def update(self, *args: str) -> tuple[int, str]:
        got = subprocess.run(["bash", str(UPDATE), *args], env=self.env, capture_output=True, text=True, timeout=30)
        return got.returncode, got.stdout + got.stderr

    def has(self, name: str) -> str:
        return (self.his / name).read_text()


@pytest.fixture
def tony(tmp_path):
    if not shutil.which("git"):
        pytest.skip("needs git")
    return Robot(tmp_path)


def test_he_gets_the_new_version_and_the_way_back(tony):
    first, new = tony.git(tony.his, "rev-parse", "--short", "HEAD"), tony.commit(tony.source, "faster", walk="fast\n")
    code, said = tony.update()
    assert code == 0 and tony.has("walk") == "fast\n" and f"{first} -> {new}" in said and "own changes" not in said
    assert tony.update(first)[0] == 0 and tony.has("walk") == "slow\n"
    assert tony.update()[0] == 0 and tony.has("walk") == "fast\n" and tony.git(tony.his, "branch", "--show-current") == "main"


def test_what_he_changed_himself_stays_on_top_of_the_new_version(tony):
    own = tony.commit(tony.his, "live: says good morning", talk="good morning\n")
    tony.commit(tony.source, "faster", walk="fast\n")
    code, said = tony.update()
    assert code == 0 and (tony.has("walk"), tony.has("talk")) == ("fast\n", "good morning\n")
    assert "on top of the new version" in said and f"{own} live: says good morning" in said
    tony.git(tony.source, "pull", "-q", str(tony.his), "main")  # and once it is in everybody's version there is nothing to tell
    assert "own changes" not in tony.update()[1] and not tony.git(tony.his, "log", "origin/main..main")


def test_what_does_not_fit_the_new_version_waits_on_a_branch(tony):
    own = tony.commit(tony.his, "auto: walks slower", walk="very slow\n")
    tony.commit(tony.source, "faster", walk="fast\n")
    code, said = tony.update()
    assert code == 0 and tony.has("walk") == "fast\n" and f"on the branch own/{own}" in said and "auto: walks slower" in said
    assert tony.git(tony.his, "show", f"own/{own}:walk") == "very slow" and not tony.git(tony.his, "status", "--porcelain")
    assert tony.update(own)[0] == 0 and tony.has("walk") == "very slow\n"  # the way back


def test_what_he_changed_while_a_commit_was_checked_out_is_not_left_behind(tony):
    """An update to a commit leaves him on no branch, as on 2026-12-24. The next one goes back to main."""
    old = tony.git(tony.his, "rev-parse", "--short", "HEAD")
    assert tony.update(tony.commit(tony.source, "faster", walk="fast\n"))[0] == 0
    own = tony.commit(tony.his, "live: says good morning", talk="good morning\n")
    tony.commit(tony.source, "faster still", walk="very fast\n")
    code, said = tony.update()
    assert code == 0 and (tony.has("walk"), tony.has("talk")) == ("very fast\n", "good morning\n")
    assert f"{own} live: says good morning" in said and tony.git(tony.his, "branch", "--format=%(refname:short)") == "main"
    tony.git(tony.his, "reset", "-q", "--hard", "origin/main")
    assert tony.update(old)[0] == 0
    own = tony.commit(tony.his, "auto: walks slower", walk="very slow\n")  # on the old version, and main has gone on
    for where in ("main", old):
        code, said = tony.update(where)
        assert code == 0 and tony.git(tony.his, "show", f"own/{own}:walk") == "very slow", said
        assert (f"wait on the branch own/{own}" in said and "auto: walks slower" in said) == (where == "main")


def test_half_done_work_is_never_touched(tony):
    tony.commit(tony.source, "faster", walk="fast\n")
    (tony.his / "talk").write_text("in the middle of a sen")
    code, said = tony.update()
    assert code == 1 and "Commit them on a branch first" in said and tony.has("walk") == "slow\n"
