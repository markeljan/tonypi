"""Dances of his own, made from what he has dreamed up.

Every beat of a dance is a pose. His legs take theirs from what he found with both feet on the floor (bobbing, crouching,
leaning), his arms from raising, reaching and flapping, and both do them in a rhythm: there and back, left and right, twice
the same. Eight beats of that, from the stand back to the stand, are a figure. He tries many in his head, those that hold up
and move him most become the dance: one figure, another, the first again to the other side, and a big pose to end with.

A dance is a dream like every other (dream.EFFECTS): the liveliest of each length has a place in his library, `dance_14s`.
Every keyframe but the last, his way back, ends on a beat, so its tune can be made from the move (motion/tunes.py).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .joints import JOINTS
from .physics import SIDS
from .reach import mirrored

if TYPE_CHECKING:
    from .dream import Effect, Idea, Mind

BEATS_MS = (480, 540)  # 125 or 111 beats a minute, on the dreamer's time grid
FORMS = tuple((figures, stays) for figures in (2, 3) for stays in (1, 3, 5))  # beats he stays in the pose at the end
TRIES, FURTHER = 48, 10  # figures he has for a dance, and how many of them he tries again
ENDS = 6  # and so many poses to end with
WORLDS = 16  # in all of which they have to hold up: a dance is as safe as all of its figures together
IS_ARM = np.array([JOINTS[s].group == "arm" for s in SIDS])
IS_ELBOW = np.array([JOINTS[s].part == "elbow" for s in SIDS])
IS_LEFT = np.array([JOINTS[s].side == "left" for s in SIDS])
ALMOST = 0.95  # of the speed he allows himself. Rounded, what takes him exactly a beat would take longer than one
SHRINKS = 0.6  # what is too far for its beat becomes smaller, but not smaller than this
# A sign for each pose: a and b are two of them, a capital is the other side of it, "." the stand. Slow ones get two beats.
ARMS_DO = ("a.A.a.A.", "aAaAaAa.", "a.a.A.A.", "a.b.a.b.", "aAbBaAb.", "aaAAaaA.", ".a.A.aA.", "abABabA.")
LEGS_DO = ("a.a.a.a.", "aAaAaAa.", "a.A.a.A.", "aaAAaaA.", "a...A...", "........")
ARMS_SLOWLY, LEGS_SLOWLY = ("a.A.", "aAa.", "a.b.", "abA."), ("a.a.", "a.A.", "aAa.", "....")
Known = list[tuple[str, np.ndarray]]  # a dream and its farthest pose, degrees from the stand


def seconds(form: tuple[int, int], beat_ms: int) -> float:
    figures, stays = form
    return (8 * figures + 4 + stays) * beat_ms / 1000


def compose(mind: Mind, effects: dict[str, Effect]) -> tuple[Idea, float] | None:
    """A dance, and how lively it is. Of a length that he has none of yet, as long as there is one. None: nothing he had for
    it held up this time."""
    rng, arms, legs = mind.rng, *what_he_found(mind, effects)
    if not arms or not legs:
        return None
    ways = [(form, beat) for form in FORMS for beat in BEATS_MS]
    new = [w for w in ways if ("dance", int(seconds(*w))) not in mind.elites]
    (figures, stays), beat = (new or ways)[rng.integers(len(new or ways))]
    ideas = [figure(mind, arms, legs, beat, slowly=k % 4 == 3) for k in range(TRIES)]
    ideas += [the_end(mind, arms, legs, beat, stays) for _ in range(ENDS)]
    ideas = [i for i in ideas if i is not None]
    good = _held_up(mind, ideas, effects["dance"])
    ends, danced = [i for i in good if i.hold[-1]], [i for i in good if not i.hold[-1]]
    quick = [i for i in danced if i.ms[0] == beat]
    if not ends or not quick:
        return None
    first = quick[0]
    others = [i for i in danced if i is not first]
    # another one: with other moves, slow after the quick one, and lively
    fresh = lambda i: len(set(i.origin.split(", ")) - set(first.origin.split(", "))) + (i.ms[0] > beat)  # noqa: E731
    second = max(others, key=lambda i: fresh(i) + lively(mind, i) / 100, default=first)
    parts = [first, second, first.copy(angles=mirrored(first.angles))][:figures] + ends[:1]
    names = dict.fromkeys(name for p in parts for name in p.origin.split(", "))
    whole = first.copy(angles=np.concatenate([p.angles for p in parts]), ms=np.concatenate([p.ms for p in parts]),
                       hold=np.concatenate([p.hold for p in parts]), origin=", ".join(names))
    return whole, lively(mind, whole)


def what_he_found(mind: Mind, effects: dict[str, Effect]) -> tuple[Known, Known]:
    """For his arms and for his legs, with both feet on the floor."""
    arms, legs = [], []
    for (kind, _), e in mind.elites.items():
        if effects[kind].lifts or effects[kind].travels or effects[kind].composed:
            continue
        for_arms = "hand" in kind or kind == "flap"
        part = np.where(IS_ARM == for_arms, e.idea.angles, 0)
        (arms if for_arms else legs).append((kind, part[np.abs(part).max(1).argmax()]))
    return arms, legs


def figure(mind: Mind, arms: Known, legs: Known, beat: int, slowly: bool) -> Idea | None:
    """Eight beats of a dance. None: what he picked for it is too far away for its beats."""
    from .dream import Idea

    rng, n = mind.rng, 4 if slowly else 8
    ms, poses, names = np.full(n, beat * 8 // n), np.zeros((n, 16)), []
    for known, does, size in ((arms, ARMS_SLOWLY if slowly else ARMS_DO, rng.uniform(0.8, 1.4)),
                              (legs, LEGS_SLOWLY if slowly else LEGS_DO, rng.uniform(0.6, 1.1))):
        signs, chosen = str(rng.choice(does)), {}
        for sign in sorted({*signs.lower()} - {"."}):
            name, pose = known[rng.integers(len(known))]
            if known is arms and rng.random() < 0.5:  # his dreams hardly ever bend an elbow
                pose = pose + IS_ELBOW * rng.normal(0, 45, 16)
            chosen |= {sign: size * pose, sign.upper(): size * other_side(pose)}
            names.append(name)
        part = _in_time(mind, np.array([chosen.get(s, np.zeros(16)) for s in signs]), ms)
        if part is None:
            return None
        poses += part
    return Idea(poses, ms, np.zeros(n, int), ", ".join(names))


def other_side(pose: np.ndarray) -> np.ndarray:
    """Its mirror image; the stand for a pose with nothing left or right about it, or he would only keep still."""
    other = mirrored(pose)
    return other if np.abs(other - pose).max() > 10 else np.zeros(16)


def the_end(mind: Mind, arms: Known, legs: Known, beat: int, stays: int) -> Idea | None:
    """Down, and up into a big pose in which he stays: each arm in one of its farthest, every other time in the same."""
    from .dream import Idea

    rng, ms = mind.rng, np.array([2 * beat, 2 * beat])
    down = [k for k in legs if k[0] == "crouch"] or legs
    far = sorted(arms, key=lambda k: -np.abs(k[1]).max())[:max(1, len(arms) // 2)]
    (low, crouch), *picked = down[rng.integers(len(down))], *(far[i] for i in rng.integers(len(far), size=2))
    if rng.random() < 0.5:
        picked[1] = picked[0]
    left, right = (max(pose, mirrored(pose), key=lambda p: np.abs(p[IS_LEFT]).max()) * IS_LEFT for _, pose in picked)
    poses = _in_time(mind, np.array([crouch, (left + mirrored(right)) * rng.uniform(0.9, 1.3)]), ms)
    names = ", ".join([low, *(name for name, _ in picked)])
    return None if poses is None else Idea(poses, ms, np.array([0, stays * beat]), names)


def _in_time(mind: Mind, poses: np.ndarray, ms: np.ndarray) -> np.ndarray | None:
    """The same, as large as his joints can do it in this time."""
    poses = np.clip(poses, mind.lo, mind.hi)
    late = (np.abs(np.diff(poses, axis=0, prepend=0)) / mind.speed / ALMOST * 1000 / ms[:, None]).max()
    return poses / max(1.0, late) if late * SHRINKS <= 1 else None


def lively(mind: Mind, idea: Idea) -> float:
    """How far his hands go in a second, in cm, and his body, which counts more: it is what makes it a dance."""
    at = np.array([mind.reach.ends(mind.stand + pose) for pose in [np.zeros(16), *idea.angles]]) * 100
    hands, body = at[:, :2], at[:, 2:].mean(1)  # his feet stand still, so what he sees them do is what his body does
    way = np.linalg.norm(np.diff(hands, axis=0), axis=-1).sum() + 4 * np.linalg.norm(np.diff(body, axis=0), axis=-1).sum()
    return float(way / idea.seconds)


def _held_up(mind: Mind, ideas: list[Idea], effect: Effect) -> list[Idea]:
    """Those that he can do in all the worlds he may be in. First what moves him most without tilting him."""
    def tried(ideas: list[Idea], n: int) -> list[Idea]:
        worlds = mind.likely(n) if n > 1 else None
        compiled, rows, _ = mind.play([i for i in ideas for _ in range(n)], worlds and worlds * len(ideas))
        good = []
        for k, idea in enumerate(ideas):
            runs = slice(k * n, (k + 1) * n)
            if all(mind._passes(c, r, effect) for c, r in zip(compiled[runs], rows[runs])):
                good.append((lively(mind, idea) - max(r["max_tilt_deg"] for r in rows[runs]), k))
        return [ideas[k] for _, k in sorted(good, reverse=True)]

    some = tried(ideas, 1)
    return tried([i for i in some if i.hold[-1]] + [i for i in some if not i.hold[-1]][:FURTHER], WORLDS)
