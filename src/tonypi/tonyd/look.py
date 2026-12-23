"""Pictures on request: one, one per head angle (scan), or a few in a row (burst). Live frames do not come through
here: any process reads them from `core.feed.Eye("head")`.

A picture is the newest frame there is, and nothing here waits for the camera, except a scan, up to a second, for a
frame that is late. A camera that stopped gives a clear error instead of an old picture. See docs/CAMERA_HEAD.md.
"""

from __future__ import annotations

import collections
import itertools
import math
import threading
import time
from pathlib import Path

KEEP_SNAPSHOTS = 40  # scan + burst can take a dozen at once
LATE_S = 1.0  # so long a scan waits for a frame that is late


class Look:
    def __init__(self, head, camera, folder: Path, heading=lambda: None) -> None:
        self.head, self.camera, self.folder, self.heading = head, camera, folder, heading
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._scanning = threading.Lock()
        self._paths: collections.deque[Path] = collections.deque(sorted(folder.glob("snap-*.jpg")))

    def snapshot(self, newer_than: float | None = None) -> dict:
        if self.camera is None:
            raise RuntimeError("camera disabled")
        path = self.folder / f"snap-{next(self._ids):06d}.jpg"
        meta = self.camera.snapshot(path, newer_than=newer_than)
        if meta is None:
            raise RuntimeError("no fresh camera frame (camera disconnected or not yet settled)")
        with self._lock:  # in completion order: JPEG encoders can finish out of sequence
            if path in self._paths:
                self._paths.remove(path)
            self._paths.append(path)
            while len(self._paths) > KEEP_SNAPSHOTS:
                self._paths.popleft().unlink(missing_ok=True)
        return {"path": str(path), "width": self.camera.width, "height": self.camera.height, **meta}

    def scan(self, pans=(30, 0, -30), tilt_deg: float | None = None, settle_s: float = 0.2, asked_at: int | None = None) -> dict:
        """One picture per pan angle, each taken after the head settled. A stop or a newer head command ends it, and
        then the head is not turned back."""
        if self.camera is None:
            raise RuntimeError("camera disabled")
        if not self._scanning.acquire(blocking=False):
            raise ValueError("scan already running")
        try:
            tilt = self.head.goal["tilt"] if tilt_deg is None else float(tilt_deg)
            stops, settle = [(float(p), tilt) for p in list(pans)[:7]], max(0.1, min(2.0, float(settle_s)))
            if not all(math.isfinite(v) for v in [*(p for p, _ in stops), tilt, settle]):
                raise ValueError("scan angles/settle must be finite")
            views: list[dict] = []

            def shoot(k: int) -> None:
                settled, revision = self.head.settled_at, self.head.revision
                # USB buffering can hold a frame back for up to three frame times, and a busy computer for longer
                time.sleep(max(0.0, settled + settle + 3 / self.camera.fps - time.monotonic()))
                late = time.monotonic() + LATE_S
                while not self._at_rest(settled) and time.monotonic() < late:
                    time.sleep(1 / self.camera.fps)
                shot = self.snapshot(newer_than=settled)
                if shot.get("head_moving") or shot.get("head_revision") != revision:
                    raise ValueError("no settled frame for scan position")
                views.append({**shot, "pan_deg": shot["head_deg"]["pan"], "tilt_deg": shot["head_deg"]["tilt"]})

            self.head.through(stops, shoot, asked_at)
            return {"views": views, "heading_deg": self.heading()}
        finally:
            self._scanning.release()

    def _at_rest(self, settled: float) -> bool:
        """The newest frame shows what the head sees since it settled."""
        frame = self.camera.newest()
        return frame is not None and frame.mono > settled and not frame.meta["head_moving"]

    def burst(self, frames: int = 4, seconds: float = 2.0) -> dict:
        """A short "video": `frames` pictures spread over `seconds` (e.g. while a move started without waiting runs)."""
        frames = max(2, min(12, int(frames)))
        gap = max(0.2, min(10.0, float(seconds))) / (frames - 1)
        shots, t0 = [], time.monotonic()
        for i in range(frames):
            time.sleep(max(0.0, t0 + i * gap - time.monotonic()))
            shots.append({**self.snapshot(), "t_s": round(time.monotonic() - t0, 2)})
        return {"frames": shots}
