"""The tunes he dances to, made from notes when somebody needs one: `tune("dance_disco")`. To the dances that he makes up
himself (lab/dance.py) the dance is the score: `tune_to(move)`. `Tunes` has them all ready.

Every beat of a tune is a pose of its move (`data/moves/`). He is in the first pose one beat after the move has begun, so
each tune begins with one beat that leads up to it. Whoever has the loudspeaker plays it from where the move is:

    began = ev.mono                        # event `moving` for that move, on the clock of time.monotonic()
    late = time.monotonic() + SPEAKER_S - began
    speaker.play(tune(ev.data["move"])[round(late * RATE):])
"""

from __future__ import annotations

import json
import math
import zlib
from functools import cache
from pathlib import Path

import numpy as np

from tonypi.core.files import kept

RATE = 48_000
LOUDEST = 0.55  # of what fits into 16 bits: he should be heard above it when he talks
BEAT_S = 0.5  # of the disco, 120 beats a minute


def _hz(note: float) -> float:
    return 440.0 * 2 ** ((note - 69) / 12)


class _Song:
    """Sounds laid over each other. Times in beats: beat 1 is the first pose, beat 0 where the move begins. higher: than
    written, in semitones."""

    def __init__(self, beats: float, beat_s: float, higher: int = 0) -> None:
        self.beat_s, self.mix, self.rng = beat_s, np.zeros(round(beats * beat_s * RATE)), np.random.default_rng(3)
        self.higher = higher

    def add(self, beat: float, sound: np.ndarray, loud: float) -> None:
        at = round(beat * self.beat_s * RATE)
        self.mix[at:at + len(sound)] += loud * sound[:max(0, len(self.mix) - at)]

    @staticmethod
    def _t(seconds: float) -> np.ndarray:
        return np.arange(round(seconds * RATE)) / RATE

    def note(self, beat: float, note: float, loud: float, tones: dict[float, float], fades_s: float,
             until: float | None = None) -> None:
        """One note, from overtones {times its pitch: how loud}. It glides to the note `until`."""
        t, hz = self._t(5 * fades_s), _hz(note + self.higher)
        f = np.full(len(t), hz) if until is None else hz * 2 ** ((until - note) / 12 * t / t[-1])
        turns = 2 * np.pi * np.cumsum(f) / RATE
        wave = sum(a * np.sin(n * turns) for n, a in tones.items() if n * hz < RATE / 3)
        self.add(beat, wave * np.exp(-t / fades_s) * np.minimum(1, t / 0.003) * np.minimum(1, (t[-1] - t) / 0.01), loud)

    def bell(self, beat: float, note: float, loud: float = 0.5) -> None:  # of a music box
        self.note(beat, note, loud, {1: 1.0, 2: 0.25, 3: 0.3, 5.4: 0.12}, 0.22)

    def flute(self, beat: float, note: float, loud: float = 0.5) -> None:
        self.note(beat, note, 0.8 * loud, {1: 1.0, 2: 0.12, 3: 0.05}, 0.3)

    def bass(self, beat: float, note: float) -> None:
        self.note(beat, note, 0.42, {n: 1 / n for n in range(1, 8)}, 0.11)

    def stab(self, beat: float, chord: tuple[int, ...]) -> None:
        for note in chord:
            self.note(beat, note, 0.13, {n: 1 / n for n in (1, 2, 3, 4, 5)}, 0.06)

    def noise(self, beat: float, loud: float, fades_s: float, dull: int = 1) -> None:
        """A hi-hat, a clap (duller) or a cymbal (longer)."""
        x = np.diff(self.rng.standard_normal(round(5 * fades_s * RATE) + 1))
        x = np.convolve(x, np.ones(dull) / dull, "same") * dull**0.5
        self.add(beat, x * np.exp(-np.arange(len(x)) / RATE / fades_s), loud)

    def drum(self, beat: float) -> None:
        self.note(beat, 57, 0.75, {1: 1.0, 2: 0.3}, 0.05, until=33)

    def groove(self, bar: int, root: int, chord: tuple[int, ...]) -> None:
        """Four beats of drums and bass."""
        for i in range(4):
            beat = 1 + 4 * bar + i
            self.drum(beat)
            self.bass(beat, root)
            self.bass(beat + 0.5, root + 12)
            self.stab(beat + 0.5, chord)
            self.noise(beat + 0.5, 0.07, 0.02)
            if i % 2:
                self.noise(beat, 0.28, 0.05, dull=6)

    def pcm(self) -> np.ndarray:
        soft = np.tanh(1.2 * self.mix / np.abs(self.mix).max())
        return np.round(32767 * LOUDEST * soft / np.abs(soft).max()).astype(np.int16)


C, AM, F, G = (48, (60, 64, 67)), (45, (57, 60, 64)), (41, (57, 60, 65)), (43, (59, 62, 67))


def _disco() -> np.ndarray:
    s = _Song(39.6, BEAT_S)
    for i in range(4):  # one beat that leads up to it
        s.noise(i / 4, 0.05 + 0.05 * i, 0.03, dull=6)
    for bar, (root, chord) in {0: C, 1: AM, 2: F, 3: G, 6: F, 7: G}.items():
        s.groove(bar, root, chord)
    # from side to side
    for beat, note in ((1, 76), (1.5, 79), (2.5, 76), (3, 72), (4, 74), (4.5, 76),
                       (5, 72), (5.5, 76), (6.5, 72), (7, 69), (8, 71), (8.5, 72)):
        s.bell(beat, note)
    # pointing: up there, down here
    for beat, up, down, then in ((9, 81, 72, 77), (11, 84, 72, 69), (13, 83, 74, 79), (15, 86, 74, 71)):
        for k, note in enumerate((up, up, down, then)):
            s.bell(beat + k / 2, note, 0.3 if k % 2 else 0.6)
    # the robot: every jerk of his arms is one of these, and nothing else plays
    buzz, was = {n: 1 / n for n in (1, 3, 5, 7, 9)}, 60
    s.note(17, 48, 0.5, buzz, 0.2, until=60)
    for beat, note in ((19, 67), (20, 64), (21, 60), (22, 64), (23, 67), (24, 72)):
        s.note(beat - 0.5, was, 0.35, buzz, 0.05, until=note)
        s.note(beat, note, 0.8, buzz, 0.07)
        s.noise(beat, 0.2, 0.02, dull=3)
        was = note
    # wings: down, up
    for i, notes in enumerate(((65, 69, 72, 74, 77), (69, 72, 74, 77, 81), (67, 71, 74, 76, 79), (71, 74, 76, 79, 83))):
        for k, note in enumerate(notes):
            s.bell(25 + 2 * i + k / 4, note, 0.35 if k % 4 else 0.6)
    # up go the arms, and there he is
    for k in range(8):
        s.bell(33 + k / 4, (60, 64, 67, 72, 76, 79, 84, 88)[k], 0.3 + 0.04 * k)
        s.noise(33 + k / 4, 0.03 + 0.025 * k, 0.04, dull=6)
    s.drum(35)
    s.noise(35, 0.2, 0.35)
    s.bass(35, 36)
    for note in (60, 64, 67, 72, 76, 84):
        s.note(35, note, 0.3, {1: 1.0, 2: 0.3, 3: 0.3}, 0.6)
    return s.pcm()


TUNES = {"dance_disco": _disco}
ROUNDS = ((C, AM, F, G), (AM, F, C, G), (C, F, AM, G), (F, G, AM, C))  # what most songs go round in, a bar each
LADDER = (62, 64, 67, 69, 72, 74, 76, 79, 81, 84, 86, 88)  # notes that sound well with every one of these chords


def _rungs(pose: dict[str, float]) -> list[int | None]:
    """How far up the ladder his left and his right hand are. None for one that hangs."""
    up = [-math.cos(math.radians(pose.get(f"{side}_shoulder_pitch", 0)))
          * math.cos(math.radians(pose.get(f"{side}_shoulder_roll", 0))) for side in ("left", "right")]
    return [round((h + 1) / 2 * (len(LADDER) - 1)) if h > -0.8 else None for h in up]


def _nearest(note: int, chord: tuple[int, ...]) -> int:
    """A note of this chord, in any octave."""
    return min((c + 12 * k for c in chord for k in range(-1, 4)), key=lambda n: abs(n - note))


def tune_to(move: dict) -> np.ndarray:
    """The tune to a dance of his own, like `tune`. Drums and bass go through, slower where he does. Each hand plays an
    instrument, the left one a music box and the right one a flute: the higher the hand, the higher the note, and a hand that
    hangs is silent. Which chords, and in which key, is up to the dance too."""
    *danced, down, top = move["keyframes"][:-1]  # the last one is his way back
    dice, beat = zlib.crc32(json.dumps(move["keyframes"]).encode()), down["ms"] // 2
    poses, at = [], 0  # (in which beat he is in it, how many he had for it, how high his hands are)
    for k in danced:
        for n in [k["ms"] // beat] + [1] * (k["hold_ms"] // beat):  # in time he stays in a pose too
            poses.append((at := at + n, n, _rungs(k["pose"])))
    bars, down, top, chords = at // 4, at + 2, at + 4, ROUNDS[dice % 4]
    s = _Song(top + move["keyframes"][-2]["hold_ms"] / beat + 4, beat / 1000, higher=dice // 4 % 7 - 3)
    for i in range(4):  # one beat that leads up to it
        s.noise(i / 4, 0.05 + 0.05 * i, 0.03, dull=6)
    for (at, _, now), (then_at, _, then) in zip(poses, [*poses[1:], (at + 0.5, 1, (None, None))]):
        halves = round(2 * (then_at - at))  # beats, until he is in the next one
        for play, a, b in zip((s.bell, s.flute), now, then):
            if a is not None:
                play(at, _nearest(LADDER[a], chords[(at - 1) // 4 % 4][1]), 0.6)
                for i in range(1, halves if b is not None else max(2, halves - 1)):
                    play(at + i / 2, LADDER[round(a + ((b or 0) - a) * i / halves)], 0.3)
    for bar in range(bars):
        root, chord = chords[bar % 4]
        if any(4 * bar < a <= 4 * bar + 4 and n > 1 for a, n, _ in poses):
            for i in (1, 3):
                s.drum(4 * bar + i)
                s.bass(4 * bar + i, root)
                s.noise(4 * bar + i + 1, 0.2, 0.05, dull=6)
            for note in chord:
                s.note(4 * bar + 1, note, 0.1, {1: 1.0, 2: 0.3, 3: 0.2}, 0.8)
        else:
            s.groove(bar, root, chord)
    # down he goes, up go the arms, and there he is
    for i in range(4):
        s.bell(down - 2 + (i + 1) / 2, LADDER[6 - 2 * i], 0.4)
    s.drum(down)
    s.bass(down, 43)
    for i in range(8):
        s.bell(down + i / 4, LADDER[i + 2], 0.3 + 0.04 * i)
        s.noise(down + i / 4, 0.03 + 0.025 * i, 0.04, dull=6)
    s.drum(top)
    s.noise(top, 0.2, 0.35)
    s.bass(top, 36)
    for note in (60, 64, 67, 72, 76, 84):
        s.note(top, note, 0.3, {1: 1.0, 2: 0.3, 3: 0.3}, 0.6)
    return s.pcm()


@cache
def tune(move: str) -> np.ndarray | None:
    """int16 at 48 kHz, one channel, from the moment the move begins. None for a move without a tune."""
    return TUNES[move]() if move in TUNES else None


class Tunes:
    """The tune to everything he dances, written before he needs it: that takes a second, and by then he would have begun.
    folder: where his own moves are (`user_dir()/lab/moves`), the dances that he has made up among them."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self._written: dict[str, tuple[list, np.ndarray]] = {}  # move: (the keyframes that it is the tune to, the sound)

    def write(self) -> None:
        """Those that are missing. Again after a while: he makes up new dances, and livelier ones under the same name."""
        self._written |= {name: ([], tune(name)) for name in TUNES}
        for name in sorted(p.stem for p in self.folder.glob("dance_*.json")):
            if self.get(name) is None and (move := self._own(name)):
                self._written[name] = move["keyframes"], tune_to(move)

    def get(self, move: str) -> np.ndarray | None:
        """None for a move that has no tune, or none yet."""
        score, sound = self._written.get(move, ([], None))
        return sound if score == self._own(move).get("keyframes", []) else None

    def _own(self, name: str) -> dict:
        """The dance of this name that he has made up."""
        move = (kept(self.folder / f"{name}.json") or {}).get("move", {}) if name.startswith("dance_") else {}
        return move if move.get("author") == "dream" else {}
