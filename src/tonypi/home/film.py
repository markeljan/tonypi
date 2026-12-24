"""One film of his moves, to send or to keep: the clips one after the other, each with its name and the verdict beside it.
It has no sound, and no move in it that failed or that shows a person's face.

    tonypi-home film > night.mp4                     the last 12 hours, his 30 best moves in the order he made them
    tonypi-home film hours=3 most=10 > best.mp4
"""

from __future__ import annotations

import itertools
import textwrap
import time
from collections.abc import Iterator
from pathlib import Path

import av
import cv2
import numpy as np

from . import media, settings

W, H, FPS = 1280, 720, 24
TEXT_W = 380  # for the caption, left of him
TITLE_S = 2.0
HOLE_S = 0.5  # where the camera sent nothing the last picture stands, but no longer than this
DID = {"yes": "Did it", "partly": "Partly"}
FONT = cv2.FontFace("sans")


def best(folder: Path, hours: float = 12.0, most: int = 30) -> list[dict]:
    """The best scored moves that have a clip, oldest first."""
    found = [m for m in settings.scored(folder) if m.get("did_it") in DID and m.get("people") in ("nobody", "somebody")
             and m["t_start"] > time.time() - hours * 3600 and Path(m.get("clip", "")).is_file()]
    return sorted(sorted(found, key=lambda m: -m["score"])[:most], key=lambda m: m["t_start"])


def film(moves: list[dict], path: str) -> float:
    """Writes the MP4 and returns its seconds."""
    days = dict.fromkeys(time.strftime("%B %-d, %Y", time.localtime(m["t_start"])) for m in moves)
    title = _text(np.full((H, W, 3), 24, np.uint8), 80, 350, [("Tony from the desk", 72)], [(" and ".join(days), 36)])
    with av.open(path, "w", format="mp4", options={"movflags": "faststart"}) as out:
        video = out.add_stream("libx264", rate=FPS, width=W, height=H, pix_fmt="yuv420p",
                               options={"preset": "veryfast", "crf": "23"})
        pictures = 0
        for images in ([title] * round(TITLE_S * FPS), *map(_clip, moves)):
            for image in images:
                frame = av.VideoFrame.from_ndarray(image, "bgr24")
                frame.pts, pictures = pictures, pictures + 1
                out.mux(video.encode(frame))
        out.mux(video.encode())
    return pictures / FPS


def _clip(move: dict) -> Iterator[np.ndarray]:
    """Him, as large as there is room beside the caption, at a steady rate."""
    name = [(line, 40) for line in textwrap.wrap(str(move["move"]).replace("_", " ").capitalize(), 16)]
    page = _text(np.full((H, W, 3), 24, np.uint8), 40, H // 2, name, [(f"{DID[move['did_it']]}, {move['score']} of 100", 26)])
    with av.open(move["clip"]) as clip:
        n, end = 0, 0.0
        for f, following in itertools.pairwise(itertools.chain(clip.decode(video=0), [None])):
            him = media.cut(f.to_ndarray(format="bgr24"), move.get("box") or media.WHOLE)
            scale = min((W - TEXT_W) / him.shape[1], H / him.shape[0])
            him = cv2.resize(him, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            h, w = him.shape[:2]
            x, y = TEXT_W + (W - TEXT_W - w) // 2, (H - h) // 2
            page[y:y + h, x:x + w] = him
            end += min(HOLE_S, following.time - f.time) if following else 1 / FPS
            while n / FPS < end:
                yield page
                n += 1


def _text(image: np.ndarray, x: int, y: int, large: list[tuple[str, int]], small: list[tuple[str, int]]) -> np.ndarray:
    for lines, color, weight in (large, (255, 255, 255), 600), (small, (190, 190, 190), 400):
        for text, size in lines:
            cv2.putText(image, text, (x, y), color, FONT, size, weight)
            y += round(size * 1.35)
    return image
