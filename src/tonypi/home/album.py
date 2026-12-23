"""His moves as the desk camera saw them, as one page for a phone: every clip and picture with what the judge said, and
among them the pictures and videos that he took when somebody asked him to. app() is a small web app that the lab's
dashboard mounts at /desk, behind its token. It only reads: what moves.py keeps, and what the voice puts into his own
folder (<name>.jpg, for a video its first picture and <name>.mp4, and <name>.json: t, eye = "head" or "desk", seen)."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from tonypi.core.files import kept
from tonypi.core.paths import user_dir

from . import settings

PAGE = Path(__file__).with_name("album.html")
TOLD = ("move", "t_start", "t_end", "did_it", "score", "seen", "fix", "no_verdict")


def app() -> Starlette:
    films, pictures = settings.DATA / "moves", user_dir() / "pictures"

    def page(request: Request) -> Response:
        return FileResponse(PAGE)

    def moves(request: Request) -> Response:
        """His moves and what he took, the newest first; files by their address on this page."""
        out = [{k: m.get(k) for k in TOLD} | {k: Path(m[k]).name for k in settings.FILES if k in m}
               for m in settings.scored(films)]
        for f in pictures.glob("*.json"):
            if p := kept(f):
                clip = {"clip": f"pictures/{f.stem}.mp4"} if f.with_suffix(".mp4").is_file() else {}
                out.append({"t_start": p["t"], "eye": p["eye"], "seen": p.get("seen"),
                            "photo": f"pictures/{f.stem}.jpg"} | clip)
        return JSONResponse(sorted(out, key=lambda m: -m["t_start"]))

    return Starlette(routes=[Route("/", page), Route("/moves", moves), Route("/pictures/{name}", _files(pictures)),
                             Route("/{name}", _files(films))])


def _files(folder: Path) -> Callable[[Request], Response]:
    def file(request: Request) -> Response:
        path = folder / request.path_params["name"]
        if not re.fullmatch(r"[\w-]+(\.photo)?\.(jpg|mp4)", path.name) or not path.is_file():
            return Response("not there", 404)
        return FileResponse(path, headers={"Cache-Control": "private, max-age=86400"})

    return file
