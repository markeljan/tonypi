"""Hearing without a model: an energy voice-activity detector on the always-on mic.

Signal processing only (no wake word, no local model): a slowly adapting noise floor, speech onsets/offsets, the
loudness of each segment, habituation to steady background speech (a TV, people talking among themselves) and a
startle response to a sudden loud voice. What was said comes later, from the cloud voice session's transcript.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

CHUNK_S = 0.02  # the mic delivers 20 ms chunks at 16 kHz


def _db(ratio: float) -> float:
    return 20.0 * math.log10(max(ratio, 1e-6))


@dataclass
class Segment:
    """One stretch of sound above the floor."""
    start: float
    end: float | None = None
    peak_db: float = 0.0  # loudest chunk, dB over the floor at the onset
    held_db: float = 0.0  # ... and the loudest that lasted long enough to startle him or to be a shout
    mean_db: float = 0.0
    n: int = 0

    @property
    def seconds(self) -> float:
        return (self.end or self.start) - self.start


class Hearing:
    """feed() each mic chunk; returns the events it caused: "onset", "offset", "startle", "shout".

    - floor: tracks quiet fast and noise slowly (the mic runs at max gain: its floor is far above digital silence).
    - onset: `onset_db` over the floor for `min_speech_s`; offset after `hangover_s` below it.
    - ambient_db: how loud background speech usually is. Segments the engine judged not meant for Tony raise it
      (habituation); `salient()` asks whether a new segment stands out from that background.
    - startle: a jump of `startle_db` over the floor from quiet, held `startle_s`: somebody begins to talk, or something
      bangs; a servo click is shorter.
    - shout: `shout_db` over the floor for `startle_s`, whatever was before. Talk at a metre is 30 to 40 dB over a quiet
      room, a shout 20 more.
    """

    def __init__(self, onset_db: float = 9.0, min_speech_s: float = 0.16, hangover_s: float = 0.6,
                 startle_db: float = 26.0, shout_db: float = 48.0, startle_s: float = 0.14, clock=time.monotonic) -> None:
        self.onset_db, self.min_speech_s, self.hangover_s = onset_db, min_speech_s, hangover_s
        self.startle_db, self.shout_db = startle_db, shout_db
        self.clock = clock
        self.floor = 300.0  # RMS; settles within seconds
        self.ambient_db: float | None = None  # habituated background speech level (dB over floor)
        self.segment: Segment | None = None
        self.last: Segment | None = None
        self._above = 0  # consecutive chunks above the onset level
        self._below = 0
        self._loud = 0  # consecutive chunks above the startle level
        self._shout = 0  # ... and above that of a shout
        self._quiet_before = 0  # chunks near the floor before the current loud run
        n = max(1, round(startle_s / CHUNK_S))
        self._last = deque([0.0] * n, maxlen=n)  # how loud the last chunks were
        self.speech_t = -1e9  # last chunk of speech

    @staticmethod
    def rms(chunk: bytes | np.ndarray) -> float:
        x = np.frombuffer(chunk, np.int16) if isinstance(chunk, (bytes, bytearray)) else chunk
        x = x.astype(np.float32)
        return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0

    @property
    def speaking(self) -> bool:
        return self.segment is not None

    @property
    def held_db(self) -> float:
        """How loud it has been all through the last `startle_s`."""
        return min(self._last)

    def feed(self, chunk: bytes | np.ndarray, deaf: bool = False) -> list[str]:
        """deaf: Tony talks or plays a tune, and this is what his filters leave of it. That is neither the floor nor speech,
        and no quiet before a startle, but a shout is louder: of 384 answers, while he stood still or was moved, held or
        covered in a simulated room, it was never more than 44 dB. What was being said when he began is over soon after."""
        now = self.clock()
        events: list[str] = []
        level = self.rms(chunk)
        db = _db(level / max(self.floor, 1.0))
        self._last.append(db)
        if deaf:
            self._above = self._loud = self._quiet_before = 0
            self._below += 1
            return self._over(now) + self._shouts(db)
        # floor: fast down, slow up, frozen while someone talks
        if level < self.floor:
            self.floor += (level - self.floor) * 0.05
        elif self.segment is None and db < self.onset_db:
            self.floor += (level - self.floor) * 0.003
        self.floor = max(self.floor, 20.0)
        n_min = max(1, round(self.min_speech_s / CHUNK_S))
        if db >= self.onset_db:
            self._above += 1
            self._below = 0
            self.speech_t = now
        else:
            self._below += 1
            self._above = 0
        if db >= self.startle_db:
            self._loud += 1
        else:
            if self._loud == 0:
                self._quiet_before = self._quiet_before + 1 if db < self.onset_db else 0
            self._loud = 0
        if self.segment is None and self._above >= n_min:
            self.segment = Segment(start=now - n_min * CHUNK_S)
            events.append("onset")
        if self.segment is not None:
            seg = self.segment
            if db >= self.onset_db:
                seg.n += 1
                seg.mean_db += (db - seg.mean_db) / seg.n
                seg.peak_db, seg.held_db = max(seg.peak_db, db), max(seg.held_db, self.held_db)
            events += self._over(now)
        if self._loud == self._last.maxlen and self._quiet_before >= 10:
            events.append("startle")
        return events + self._shouts(db)

    def _shouts(self, db: float) -> list[str]:
        self._shout = self._shout + 1 if db >= self.shout_db else 0
        return ["shout"] if self._shout == self._last.maxlen else []

    def _over(self, now: float) -> list[str]:
        if self.segment is None or self._below * CHUNK_S < self.hangover_s:
            return []
        self.segment.end = now - self.hangover_s
        self.last, self.segment = self.segment, None
        return ["offset"]

    # ---- habituation ----------------------------------------------------------------------------------------

    def habituate(self, seg: Segment | None = None) -> None:
        """This sound wasn't for Tony: learn its loudness as background."""
        seg = seg or self.last
        if seg is None or seg.n == 0:
            return
        level = seg.mean_db
        self.ambient_db = level if self.ambient_db is None else self.ambient_db + (level - self.ambient_db) * 0.3

    def dishabituate(self) -> None:
        """Someone talked to Tony: forget the background level (a new scene)."""
        self.ambient_db = None

    def salient(self, margin_db: float = 6.0) -> bool:
        """Does the current (or last) segment stand out from habituated background speech?"""
        seg = self.segment or self.last
        if self.ambient_db is None:
            return True
        if seg is None:
            return False
        return seg.peak_db >= self.ambient_db + margin_db
