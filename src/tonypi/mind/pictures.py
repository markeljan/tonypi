"""The pictures and videos he takes because somebody asked for one. The dashboard shows them on its page "Pictures and
clips" (home/album.py), and his memory knows what is on them. Asked to forget one, he deletes it too."""

from __future__ import annotations

import io
import os
import time
from collections.abc import Iterable, Sequence
from fractions import Fraction
from pathlib import Path

import numpy as np

from tonypi.core import files
from tonypi.core.client import BodyError
from tonypi.core.feed import Eye
from tonypi.core.paths import user_dir
from tonypi.mind.memory import clean, memory

FPS = 15  # of a video: enough for a dance, and little work for the Pi
MS = Fraction(1, 1000)


def folder() -> Path:
    return user_dir() / "pictures"


def film(seconds: float, heard: Sequence[tuple[float, bytes]], rate: int) -> tuple[bytes, list[bytes]]:
    """What is in front of him from now on, as an MP4 and as three pictures of it. `heard` fills up meanwhile with what
    the microphone gives, piece by piece (mono), and the time.monotonic() at which each piece was over."""
    import av

    eye, buf, stills = Eye("head"), io.BytesIO(), []
    frame = eye.latest() or eye.next()
    if frame is None:
        raise BodyError("the camera in your head gives no picture")
    t0 = due = frame.mono
    with av.open(buf, "w", format="mp4") as out:
        height, width = frame.bgr.shape[:2]
        video = out.add_stream("libx264", rate=FPS, width=width, height=height, pix_fmt="yuv420p", time_base=MS,
                               options={"preset": "veryfast", "crf": "23"})
        sound = out.add_stream("aac", rate=rate, layout="mono")
        while frame is not None and frame.mono < t0 + seconds:
            if frame.mono >= due:
                due = max(due + 1 / FPS, frame.mono)
                image = av.VideoFrame.from_ndarray(frame.bgr, "bgr24")
                image.pts, image.time_base = round((frame.mono - t0) * 1000), MS
                out.mux(video.encode(image))
                if frame.mono >= t0 + seconds * (1 + 2 * len(stills)) / 6:
                    stills.append(frame.jpeg())
            frame = eye.next(frame.seq)
        out.mux(video.encode())
        ends, pieces = zip(*heard) if heard else ((), ())
        track, samples = np.frombuffer(b"".join(pieces), np.int16), round(seconds * rate)
        if pieces:  # each piece comes a little early or late; together they tell when the sound began
            began = np.median(np.array(ends) - np.cumsum([len(b) // 2 for b in pieces]) / rate)
            skip = round((t0 - began) * rate)
            track = np.pad(track, (max(0, -skip), 0))[max(0, skip):][:samples]
        track = np.pad(track, (0, samples - len(track)))
        for i in range(0, samples, 1024):
            piece = av.AudioFrame.from_ndarray(track[None, i:i + 1024], format="s16", layout="mono")
            piece.sample_rate, piece.pts, piece.time_base = rate, i, Fraction(1, rate)
            out.mux(sound.encode(piece))
        out.mux(sound.encode())
    return buf.getvalue(), stills


def keep(jpeg: bytes, eye: str, seen: str, mp4: bytes = b"") -> Path:
    """The picture, or the video and a picture of it, and next to it when it was taken, with which eye, and what he saw."""
    t, seen = int(time.time()), clean(seen, 1000)  # a second of its own: that tells it from others with the same words
    folder().mkdir(parents=True, exist_ok=True)
    while (path := folder() / time.strftime("%Y%m%d-%H%M%S.jpg", time.localtime(t))).exists():
        t += 1
    for part, data in (path, jpeg), (path.with_suffix(".mp4"), mp4):
        if data:
            with open(part, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())  # so that it is there even if he is switched off right now
    files.keep(path.with_suffix(".json"), {"t": t, "eye": eye, "seen": seen})  # the last step: who finds it finds the picture
    memory().event("picture", f"took a {'video' if mp4 else 'picture'} with the {eye} camera: {seen}", weight=2, t=t)
    return path


def forget(gone: Iterable[tuple[str, float, float]]) -> int:
    """Delete the pictures of which these memories tell, just deleted: (text, first time, last time). Returns how many."""
    n = 0
    for about in folder().glob("*.json"):
        was = files.kept(about) or {"seen": "", "t": time.mktime(time.strptime(about.stem, "%Y%m%d-%H%M%S"))}  # damaged
        if any(was["seen"] in text and round(first) <= was["t"] <= round(last) for text, first, last in gone):
            for f in folder().glob(f"{about.stem}.*"):
                f.unlink()
            n += 1
    return n
