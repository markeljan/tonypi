"""Share the one ChatGPT (Codex) login made in Hermes with Tony's Codex homes (GPT-Live voice + live brain).

Hermes (profile `tonypi`) is installed only for this: it is the only owner and the only refresher. The Codex homes get
the current access token (valid ~10 days) but NOT the refresh token, so they can't rotate it and log Hermes out. Re-run (the
tonypi-chatgpt-share timer does it hourly) to pick up a token Hermes has refreshed. Hermes only refreshes while it
runs, so with under REFRESH_BEFORE_H left this asks it to (`tonypi auth refresh openai-codex`), and also with `--refused`:
ChatGPT may end a login long before its time (2026-12-24: after two days of ten), and his voice service notices it
(`LiveBrain.watch_login`). If every token has expired anyway, log in again in Hermes:
tonypi auth add openai-codex --type oauth --no-browser
"""

from __future__ import annotations

import base64
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERMES = Path("/home/pi/.hermes/profiles/tonypi/auth.json")
CODEX_HOMES = [Path("/home/pi/.config/tonypi/codex-voice"), Path("/home/pi/.config/tonypi/codex-live")]  # voice, brain
NO_REFRESH = "shared-from-hermes-no-refresh"  # deliberately invalid: only Hermes may refresh
REFRESH_BEFORE_H = 48


def claims(jwt: str) -> dict:
    return json.loads(base64.urlsafe_b64decode(jwt.split(".")[1] + "=="))


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.chmod(tmp, 0o600)
    tmp.replace(path)


def hermes_token() -> dict | None:
    pool = json.loads(HERMES.read_text())["credential_pool"].get("openai-codex") or []
    return pool[0] if pool else None


def shared() -> list[str]:
    """The tokens that the Codex homes have now."""
    return [json.loads(f.read_text())["tokens"]["access_token"] for home in CODEX_HOMES if (f := home / "auth.json").exists()]


def main(refused: bool = False) -> int:
    """refused: ChatGPT does not accept what the Codex homes have. If Hermes has a newer one, that will do."""
    cred = hermes_token()
    if cred and (refused and cred["access_token"] in shared()
                 or (claims(cred["access_token"])["exp"] - time.time()) / 3600 < REFRESH_BEFORE_H):
        r = subprocess.run(["/home/pi/.local/bin/tonypi", "auth", "refresh", "openai-codex"],
                           capture_output=True, text=True, timeout=120)
        said = re.sub(r"eyJ[\w.-]+", "<token>", r.stdout + r.stderr).strip()
        print(f"asked Hermes to refresh (exit {r.returncode}): {said[-300:]}")
    pool = [cred] if (cred := hermes_token()) else []
    if not pool:
        print(f"no openai-codex login in {HERMES}", file=sys.stderr)
        return 1
    access = cred["access_token"]
    c = claims(access)
    exp, account = c["exp"], c["https://api.openai.com/auth"]["chatgpt_account_id"]
    hours = (exp - time.time()) / 3600
    if hours <= 0:
        print("Hermes's token has expired: log in again in Hermes", file=sys.stderr)
        return 1

    for home in CODEX_HOMES:
        write(home / "auth.json", {
            "OPENAI_API_KEY": None,
            "tokens": {"id_token": access, "access_token": access, "refresh_token": NO_REFRESH,
                       "account_id": account},
            "last_refresh": cred.get("last_refresh") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
    print(f"shared Hermes's ChatGPT token with {len(CODEX_HOMES)} Codex home(s); valid {hours:.0f} more hours")
    return 0


if __name__ == "__main__":
    with open(__file__) as one_at_a_time:  # the timer and the voice at once would use up one renewal twice
        fcntl.flock(one_at_a_time, fcntl.LOCK_EX)
        sys.exit(main("--refused" in sys.argv[1:]))
