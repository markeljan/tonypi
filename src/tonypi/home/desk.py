"""Look at Tony from outside, from any process. It asks tonypi-home (service.py) and needs only the standard library.

    from tonypi.home import desk

    with desk.watching("practising wave"):       # opens the desk camera and waits for its live picture
        job = body.act("wave")
        print(desk.verdict(job["job"]))          # {"did_it": "yes", "score": 85, "fell": False, "seen": ..., ...}
    Path("now.jpg").write_bytes(desk.get("picture").data)

Reading pictures at full rate does not go through here: Eye("desk") in tonypi.core.feed has them in shared memory.
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from .settings import EYE_URL

_direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class HomeError(RuntimeError):
    """code: down (tonypi-home does not answer), no_picture, no_model, setup, refused, not_found, bad_request, failed."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class Answer:
    data: bytes
    headers: dict = field(default_factory=dict)

    def json(self):
        return json.loads(self.data)


def _ask(request: urllib.request.Request, timeout: float) -> Answer:
    try:
        with _direct.open(request, timeout=timeout) as r:
            return Answer(r.read(), {k.lower(): v for k, v in r.headers.items()})
    except urllib.error.HTTPError as e:
        try:
            said = json.loads(e.read())
        except ValueError:
            said = {}
        raise HomeError(said.get("code", "failed"), said.get("error", f"HTTP {e.code}")) from e
    except (OSError, http.client.HTTPException) as e:
        raise HomeError("down", f"tonypi-home does not answer at {EYE_URL} ({getattr(e, 'reason', e)}); see "
                                "journalctl -u tonypi-home") from e


def get(what: str, timeout: float = 90, **query) -> Answer:
    """GET /what?query; every request is listed in service.py."""
    words = urllib.parse.urlencode({k: v for k, v in query.items() if v not in (None, "")})
    return _ask(urllib.request.Request(f"{EYE_URL}/{what}?{words}"), timeout)


def post(what: str, timeout: float = 90, **body) -> dict:
    return _ask(urllib.request.Request(f"{EYE_URL}/{what}", json.dumps(body).encode(), method="POST",
                                       headers={"Content-Type": "application/json"}), timeout).json()


@contextmanager
def watching(why: str, seconds: float = 900, wait_s: float = 45) -> Iterator[None]:
    """Keep the desk camera live for this block. Enters once the picture is there; HomeError when there is none."""
    who = f"{why} ({time.time():.0f})"
    try:
        post("watch", seconds=seconds, why=why, who=who)
        get("picture", wait=wait_s, timeout=wait_s + 10)
        yield
    finally:
        try:
            post("release", who=who, timeout=5)
        except HomeError:
            pass


def where(wait_s: float = 45, max_age_s: float = 0) -> dict:
    """Where Tony is now (judge.where): {"may_walk": True, "why_not": "", "may_go": ["left", "turn"], "free_cm": {"forward":
    8, ...}, "room": {"forward": "little", ...}, "place": "on", "age_s": 0.9, ...}. It takes some seconds; ask before and
    after he walks. max_age_s: a look so old will do, if he has not gone anywhere since; with wait_s=0 nothing else, and
    the answer comes at once (HomeError "no_picture" when there is none)."""
    return get("where", wait=wait_s, max_age_s=max_age_s, timeout=wait_s + 120).json()


def verdict(job: int, wait_s: float = 60, since: float | None = None) -> dict:
    """How a finished move looked from the desk (the VERDICT of moves.py, plus the files), as soon as it is scored.
    since: the move ended after this time (default: a minute ago), because job ids start again when tonyd does."""
    deadline, since = time.time() + wait_s, time.time() - 60 if since is None else since
    while True:
        found = [m for m in get("moves", job=job, n=1).json() if m["t_end"] > since]
        if found:
            return found[0]
        if time.time() > deadline:
            raise HomeError("no_picture", f"job {job} was not seen from the desk")
        time.sleep(0.5)
