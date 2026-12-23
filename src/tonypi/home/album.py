"""His moves as the desk camera saw them, as one page for a phone: every clip and picture with what the judge said. app()
is a small web app that the lab's dashboard mounts at /desk, behind its token. It only reads what moves.py keeps."""

from __future__ import annotations

import json
import re
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from . import settings

PAGE = Path(__file__).with_name("album.html")
FILES = ("photo", "sheet", "clip")
TOLD = ("move", "t_start", "t_end", "did_it", "score", "seen", "fix", "no_verdict", "box")


def app() -> Starlette:
    folder = settings.DATA / "moves"

    def page(request: Request) -> Response:
        return FileResponse(PAGE)

    def moves(request: Request) -> Response:
        """The newest first; files by their name."""
        out = []
        for f in sorted(folder.glob("*.json"), reverse=True):
            try:
                found = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            out.append({k: found.get(k) for k in TOLD} | {k: Path(found[k]).name for k in FILES if k in found})
        return JSONResponse(out)

    def file(request: Request) -> Response:
        path = folder / request.path_params["name"]
        if not re.fullmatch(r"[\w-]+(\.photo)?\.(jpg|mp4)", path.name) or not path.is_file():
            return Response("not there", 404)
        return FileResponse(path, headers={"Cache-Control": "private, max-age=86400"})

    return Starlette(routes=[Route("/", page), Route("/moves", moves), Route("/{name}", file)])
