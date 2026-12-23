"""His body on tape: 100 samples a second, and what tonyd played and the simulator beside him said meanwhile."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from tonypi.core import bus
from tonypi.core.feed import BODY_DTYPE, BodyFeed


class Tape:
    """`with Tape() as tape:` around a move. Then `tape.body` is an array with the fields of core.feed.BodyState, and
    `tape.events` holds the bus events, the servo frames (`moving`) among them. `mono` is the clock of both."""

    def __enter__(self) -> Tape:
        self.body, self.events = np.zeros(0, BODY_DTYPE), []
        self._feed, self._over, self._from = BodyFeed(), threading.Event(), time.monotonic()
        self._sub = bus.subscribe("moving", "compared", "placed", "fell", "recovered", "stopped", "warn",
                                  on_event=self._heard)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._over.set()
        self._thread.join()
        self._read()
        self._sub.close()

    def _heard(self, ev: bus.Event) -> None:
        self.events.append({"event": ev.topic, "mono": ev.mono, **ev.data})

    def _run(self) -> None:
        while not self._over.wait(3):  # the feed keeps ten seconds
            self._read()

    def _read(self) -> None:
        new, last = self._feed.window(8), self.body["mono"][-1] if len(self.body) else self._from
        self.body = np.concatenate([self.body, new[new["mono"] > last]])

    def wait(self, topic: str, seconds: float, **like) -> dict | None:
        """The first such event, such as wait("compared", 2, job=7), or None."""
        end = time.monotonic() + seconds
        while True:
            for e in list(self.events):
                if e["event"] == topic and all(e.get(k) == v for k, v in like.items()):
                    return e
            if time.monotonic() > end:
                return None
            time.sleep(0.02)

    def save(self, path: Path) -> None:
        """np.load(path): `body` as above, `events` as JSON text."""
        np.savez_compressed(path, body=self.body, events=json.dumps(self.events))
