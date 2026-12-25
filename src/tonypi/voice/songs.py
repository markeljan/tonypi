"""The music box in the bear: old songs that belong to everybody, on little bells. `song("lullaby")` makes the sound when
somebody asks for it. The tunes of his dances are made elsewhere (motion/tunes.py)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cache

import numpy as np

from tonypi.motion.tunes import LOUDEST, RATE

BELL = {1: 1.0, 2: 0.25, 3: 0.3, 5.4: 0.12}  # overtones of a music box: how high, how loud
RINGS_S = 0.35  # so long until a bell has faded to a third
HIGHER = 12  # the melodies are written an octave lower than he plays them
RUNS_DOWN = 0.03  # over the last two bars it gets slower, like a music box whose spring is at its end
STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
CHORDS = {"C": (60, 64, 67), "F": (60, 65, 69), "G": (59, 62, 67), "D": (62, 66, 69), "a": (60, 64, 69), "d": (62, 65, 69)}


@dataclass(frozen=True)
class Song:
    says: str
    a_minute: int  # beats
    bar: int  # beats to a chord
    chords: str
    melody: str  # each note with its beats, if that is not one
    upbeat: float = 0.0  # beats before the first chord


_MORNING_STAR = "C4 C4 G4 G4 A4 A4 G4/2 F4 F4 E4 E4 D4 D4 C4/2 "
_BELLS = "E4 E4 E4/2 E4 E4 E4/2 E4 G4 C4/1.5 D4/.5 E4/4 F4 F4 F4/1.5 F4/.5 F4 E4 E4 E4/.5 E4/.5 "
_JOY = "E4 E4 F4 G4 G4 F4 E4 D4 C4 C4 D4 E4 "
SONGS = {
    "lullaby": Song("Brahms' lullaby", 80, 3, "C C C C G G G C F C G C F C G C",
                    "E4/.5 E4/.5 G4/1.5 E4/.5 E4 G4/2 E4/.5 G4/.5 C5 B4/1.5 A4/.5 A4 G4 D4/.5 E4/.5 F4 D4 D4/.5 E4/.5 "
                    "F4/2 D4/.5 F4/.5 B4/.5 A4/.5 G4 B4 C5/2 C4/.5 C4/.5 C5/2 A4/.5 F4/.5 G4/2 E4/.5 C4/.5 F4 G4 A4 "
                    "G4/2 C4/.5 C4/.5 C5/2 A4/.5 F4/.5 G4/2 E4/.5 C4/.5 F4 E4 D4 C4/2", 1),
    "twinkle": Song("Twinkle, twinkle, little star", 104, 2, "C C F C F C G C C F C G C F C G C C F C F C G C",
                    _MORNING_STAR + 2 * "G4 G4 F4 F4 E4 E4 D4/2 " + _MORNING_STAR),
    "birthday": Song("Happy birthday", 100, 3, "C G G C C F C C",
                     "G4/.75 G4/.25 A4 G4 C5 B4/2 G4/.75 G4/.25 A4 G4 D5 C5/2 G4/.75 G4/.25 G5 E5 C5 B4 A4 F5/.75 F5/.25 "
                     "E5 C5 D5 C5/2", 1),
    "ode_to_joy": Song("Beethoven's ode to joy", 112, 2,
                       "C C G G C C C G C C G G C C G C G C G C G G C G C C G G C C G C",
                       _JOY + "E4/1.5 D4/.5 D4/2 " + _JOY + "D4/1.5 C4/.5 C4/2 D4 D4 E4 C4 D4 E4/.5 F4/.5 E4 C4 "
                       "D4 E4/.5 F4/.5 E4 D4 C4 D4 G3/2 " + _JOY + "D4/1.5 C4/.5 C4/2"),
    "jingle_bells": Song("Jingle bells", 184, 4, "C C C C F C D G C C C C F C G C",
                         _BELLS + "E4 D4 D4 E4 D4/2 G4/2 " + _BELLS + "G4 G4 F4 D4 C4/4"),
    "silent_night": Song("Silent night", 92, 3, "C C C C G G C C F F C C F F C C G G C C C G C",
                         "G4/1.5 A4/.5 G4 E4/3 G4/1.5 A4/.5 G4 E4/3 D5/2 D5 B4/3 C5/2 C5 G4/3 "
                         + 2 * "A4/2 A4 C5/1.5 B4/.5 A4 G4/1.5 A4/.5 G4 E4/3 " +
                         "D5/2 D5 F5/1.5 D5/.5 B4 C5/3 E5/3 C5 G4 E4 G4/1.5 F4/.5 D4 C4/3"),
    "merry_christmas": Song("We wish you a merry Christmas", 150, 3, "C F D G C a d C",
                            "G4 C5 C5/.5 D5/.5 C5/.5 B4/.5 A4 A4 A4 D5 D5/.5 E5/.5 D5/.5 C5/.5 B4 G4 G4 E5 E5/.5 F5/.5 "
                            "E5/.5 D5/.5 C5 A4 G4/.5 G4/.5 A4 D5 B4 C5/2", 1)}
CHRISTMAS = ("jingle_bells", "silent_night", "merry_christmas")  # nobody wants to hear them in July


def lately() -> list[str]:
    """What he plays when nobody says what, in this order. "Happy birthday" he keeps for whoever asks for it."""
    return [*(CHRISTMAS if time.localtime().tm_mon == 12 else ()), "ode_to_joy", "twinkle", "lullaby"]


def notes(melody: str) -> list[tuple[int, float]]:
    """How high each one is (60 is the C in the middle of a piano) and how many beats long."""
    out = []
    for word in melody.split():
        name, _, beats = word.partition("/")
        out.append((12 * int(name[-1]) + 12 + STEPS[name[0]], float(beats or 1)))
    return out


@cache
def _bell(note: int) -> np.ndarray:
    t, hz = np.arange(round(5 * RINGS_S * RATE)) / RATE, 440.0 * 2 ** ((note - 69) / 12)
    wave = sum(a * np.sin(2 * np.pi * n * hz * t) for n, a in BELL.items())
    return (wave * np.exp(-t / RINGS_S) * np.minimum(1, t / 0.002) * np.minimum(1, (t[-1] - t) / 0.01)).astype(np.float32)


def song(name: str) -> np.ndarray:
    """As the loudspeaker plays it: 48 kHz."""
    s = SONGS[name]
    beats = s.bar * len(s.chords.split())
    slower = beats - 2 * s.bar

    def at(beat: float) -> int:
        return round((beat + RUNS_DOWN * max(0.0, beat - slower) ** 2) * 60 / s.a_minute * RATE)
    mix, beat = np.zeros(at(beats) + round(5 * RINGS_S * RATE), np.float32), 0.0

    def ring(beat: float, note: int, loud: float) -> None:
        sound = _bell(note)
        mix[at(beat):at(beat) + len(sound)] += loud * sound[:len(mix) - at(beat)]
    for note, long in notes(s.melody):
        ring(beat, note + HIGHER, 1.0)
        beat += long
    for i, chord in enumerate(CHORDS[c] for c in s.chords.split()):
        for k in range(s.bar):
            if (b := s.upbeat + s.bar * i + k) < beats:
                ring(b, chord[(0, 1, 2, 1)[k] if s.bar > 2 else 2 * k], 0.22 if k else 0.4)
    soft = np.tanh(1.2 * mix / np.abs(mix).max())
    return np.round(32767 * LOUDEST * soft / np.abs(soft).max()).astype(np.int16)
