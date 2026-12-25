"""What his body really did, kept: every sample of his senses from just before a move until he has stood still after it.

The twin compares a move with the simulator and forgets the course of it. Why he falls can only be seen in that course:
which way he tipped first, which joint gave way, how his weight moved. So the last moves stay as they were felt, and
every fall, in `recordings/` of the user dir:

    rows, about = read(path)     # rows: core.feed.BODY_DTYPE, about 100 a second (up, gyro, joints, goals, temps ...)
                                 # about: {"job", "move", "fell", "told": [the events moving, moved and fell]}

`about["told"]` holds the servo frames he was given (`moving`), so the simulator can play the very same thing.
"""

from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from tonypi.core import bus

from .gate import FALL_DEG

log = logging.getLogger(__name__)
# so much before a move, with a fall also all that is still known from before; and so much after it: for a second he swings on
# the carpet, then he goes into the pose he stands around in, and his motors let go
BEFORE_S, AFTER_S = 0.5, 8.0
READ_S, KNOWN_S = 4.0, 9.0  # tonyd keeps its samples a little longer than that
LONGEST_S = 120.0  # no move takes so long: tonyd went away in the middle of it
LAST, FALLS = 60, 400  # recordings that stay, about 100 KB each


def read(path: Path) -> tuple[np.ndarray, dict]:
    with np.load(path) as kept:
        return kept["rows"], json.loads(str(kept["about"]))


class Recorder:
    """saved(): called whenever there is a new one."""

    def __init__(self, feed, folder: Path, saved: Callable[[], None] = lambda: None) -> None:
        self.feed, self.folder, self.saved = feed, folder, saved
        self._now: dict | None = None  # the recording that runs
        self._sub = bus.subscribe("moving", "moved", "fell")
        threading.Thread(target=self._loop, name="recorder", daemon=True).start()

    def close(self) -> None:
        self._sub.close()

    def _loop(self) -> None:
        while not self._sub.closed:
            now = self._now
            ev = self._sub.get(None if now is None else max(0.0, min(READ_S, now["until"] - time.monotonic())))
            try:
                if ev is not None:
                    self._hears(ev)
                if self._now is not None:
                    self._reads()
                    if time.monotonic() >= self._now["until"]:
                        self._ends()
            except Exception:
                log.exception("this recording is lost")
                self._now = None

    def _hears(self, ev) -> None:
        job = ev.data.get("job")
        if self._now is None or job is not None and job != self._now["job"]:
            if ev.topic == "moved":  # it was over before anybody saw it begin
                return
            self._reads()
            self._ends()
            was = self.feed.latest(max_age=1.0)
            back = KNOWN_S if ev.topic == "fell" or was is not None and was.tilt > FALL_DEG else BEFORE_S
            self._now = {"job": job, "move": ev.data.get("move") or "idle", "told": [], "rows": [], "from": ev.mono - back,
                         "until": ev.mono + LONGEST_S}
        self._now["told"].append({"topic": ev.topic, "mono": ev.mono, "t": ev.t, **ev.data})
        if ev.topic == "moved":  # that knows what he was asked for, `moving` only what this part of it is called
            self._now["move"] = ev.data.get("move") or self._now["move"]
        if ev.topic == "moved" or self._now["job"] is None:
            self._now["until"] = ev.mono + AFTER_S

    def _reads(self) -> None:
        if (now := self._now) is not None:
            rows = self.feed.window(KNOWN_S)
            if len(rows := rows[rows["mono"] > now["from"]]):
                now["rows"].append(rows)
                now["from"] = float(rows["mono"][-1])

    def _ends(self) -> None:
        now, self._now = self._now, None
        if now is None or not now["rows"]:
            return
        fell = any(e["topic"] == "fell" for e in now["told"])
        about = {k: now[k] for k in ("job", "move", "told")} | {"fell": fell}
        name = f"{time.strftime('%Y%m%dT%H%M%S', time.localtime(now['told'][0]['t']))}-{now['move']}{'-fell' * fell}.npz"
        self.folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(data := io.BytesIO(), rows=np.concatenate(now["rows"]), about=json.dumps(about))
        (part := self.folder / f".{name}.{os.getpid()}").write_bytes(data.getvalue())
        part.replace(self.folder / name)
        self.saved()
        kept = sorted(self.folder.glob("*.npz"))
        falls = [p for p in kept if p.stem.endswith("-fell")]
        for old in {*kept[:-LAST]} - {*falls[-FALLS:]}:
            old.unlink(missing_ok=True)
