"""One film of his moves, to send or to keep: the clips one after the other, each as large as the part of the room
where he moved, with its sound, its name and the verdict.

    tonypi-home film > night.mp4                     the last 12 hours, his 30 best moves in the order he made them
    tonypi-home film hours=3 most=10 > best.mp4
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

W, H, FPS, RATE = 1280, 720, 24, 48_000
TITLE_S = 2.0
DID = {"yes": "Did it", "partly": "Partly", "no": "Not yet"}
FONT = cv2.FontFace("sans")


def best(folder: Path, hours: float = 12.0, most: int = 30) -> list[dict]:
    """The best scored moves that have a clip, oldest first."""
    found = []
    for f in folder.glob("*.json"):
        try:
            found.append(json.loads(f.read_text()))
        except ValueError:
            continue  # being written just now
    found = [m for m in found if m.get("score") is not None and m["t_start"] > time.time() - hours * 3600
             and Path(m.get("clip", "")).is_file()]
    return sorted(sorted(found, key=lambda m: -m["score"])[:most], key=lambda m: m["t_start"])


def film(moves: list[dict], path: str) -> float:
    """Writes the MP4 and returns its seconds."""
    title = np.full((H, W, 3), 24, np.uint8)
    cv2.putText(title, "Tony from the desk", (80, 350), (255, 255, 255), FONT, 72, 600)
    day = time.strftime("%B %-d, %Y", time.localtime(moves[0]["t_start"]))
    cv2.putText(title, day, (80, 420), (170, 170, 170), FONT, 36)
    with av.open(path, "w", format="mp4", options={"movflags": "faststart"}) as out:
        video = out.add_stream("libx264", rate=FPS, width=W, height=H, pix_fmt="yuv420p",
                               options={"preset": "veryfast", "crf": "23"})
        sound = out.add_stream("aac", rate=RATE, layout="mono")
        pictures = samples = 0
        for images, heard in [([title] * round(TITLE_S * FPS), np.zeros(0, np.int16)), *map(_clip, moves)]:
            for image in images:
                frame = av.VideoFrame.from_ndarray(image, "bgr24")
                frame.pts, pictures = pictures, pictures + 1
                out.mux(video.encode(frame))
            need = round(pictures * RATE / FPS) - samples  # as long as its pictures, so that both stay together
            if not need:
                continue
            heard = np.pad(heard[:need], (0, max(0, need - len(heard))))
            frame = av.AudioFrame.from_ndarray(heard[None], format="s16", layout="mono")
            frame.sample_rate, frame.pts, frame.time_base, samples = RATE, samples, Fraction(1, RATE), samples + need
            out.mux(sound.encode(frame))
        out.mux(video.encode())
        out.mux(sound.encode())
    return pictures / FPS


def _clip(move: dict) -> tuple[Iterator[np.ndarray], np.ndarray]:
    """His part of the clip at a steady rate, and its sound."""
    to_mono, heard = av.AudioResampler(format="s16", layout="mono", rate=RATE), []
    with av.open(move["clip"]) as clip:
        if clip.streams.audio:
            for f in clip.decode(audio=0):
                heard += [r.to_ndarray()[0] for r in to_mono.resample(f)]
    return _pictures(move), np.concatenate(heard) if heard else np.zeros(0, np.int16)


def _pictures(move: dict) -> Iterator[np.ndarray]:
    name, did = str(move["move"]).replace("_", " ").capitalize(), DID.get(move["did_it"], "Not judged")
    with av.open(move["clip"]) as clip:
        n = 0
        for f in clip.decode(video=0):
            (x0, x1), (y0, y1) = ([round(v * side / 1000) for v in ends] for side, ends in (
                (f.width, move["box"][0::2]), (f.height, move["box"][1::2])))
            image = cv2.resize(f.to_ndarray(format="bgr24")[y0:y1, x0:x1], (W, H), interpolation=cv2.INTER_CUBIC)
            image[-110:] >>= 1
            cv2.putText(image, name, (40, H - 56), (255, 255, 255), FONT, 40, 600)
            cv2.putText(image, f"{did} ({move['score']} of 100)", (40, H - 20), (210, 210, 210), FONT, 24)
            while n / FPS <= f.time:  # where nothing arrived, the last picture stands
                yield image
                n += 1
