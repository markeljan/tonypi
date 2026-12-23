"""Where Tony's body for MuJoCo comes from: one pinned revision of pab47/TonyPi (MIT, docs/MOTION_SOURCES.md).

`tonypi-sim install` fetches it. The files stay as they are; motion/body_model.py corrects them each time they are loaded.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

URL = "https://github.com/pab47/TonyPi.git"
REVISION = "97807f5e26049ce1c3d90b1c80d5d2a92606d40f"


def repository() -> Path:
    return Path(os.environ.get("TONYPI_SIM_DIR", Path.home() / ".local/share/tonypi/simulation")) / "PAB47-TonyPi"


def install() -> Path:
    """Clone it if it is not there, and bring it to the pinned revision. A model that somebody changed is left alone."""
    repo = repository()

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()

    if not repo.exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", URL, str(repo)], check=True, capture_output=True, text=True)
    if git("status", "--porcelain", "--", "model"):
        raise ValueError(f"{repo / 'model'} was changed; move {repo} away and run this again")
    if git("rev-parse", "HEAD") != REVISION:
        git("fetch", "--quiet", "origin", REVISION)
        git("checkout", "--quiet", "--detach", REVISION)
    return repo


def main() -> None:
    parser = argparse.ArgumentParser(prog="tonypi-sim", description="Fetch Tony's body for the simulator.")
    parser.add_argument("command", choices=["install"])
    parser.parse_args()
    try:
        print(install())
    except subprocess.CalledProcessError as e:
        parser.exit(1, e.stderr)
    except (OSError, ValueError) as e:
        parser.exit(1, f"{e}\n")
