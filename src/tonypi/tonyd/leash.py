"""The cables. Plugged in (charger, Ethernet) he may go only so far from where they were laid out, and turn only so far
before they wind around him. The board can't tell whether he is plugged in, so that is a setting (tether.json).

Where he is now is reckoned: a step counts as far as his legs say that it took him (`legs.py`; if he did not feel them all
the time, with what it measured in the simulator), a turn with what the gyro says. Each step makes that less certain, and
so does each turn, which on some floors carries him off by centimetres. When he recognizes the carpet in front of him that
puts it right again (`place.py`). Where he does not, he may after a while not go out again until somebody who sees him says
that all is well (`seen`), or takes him up and puts him on his feet. The way home is always free.

A move is judged before it begins (`check`). Where his feet slide, it takes him further than that, and a long turn on the
spot takes him off as well: so his place counts while he walks and turns, too (`strained`), and there he puts his feet
together and stops.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from tonypi.core.files import keep, kept

log = logging.getLogger("tonypi.tonyd")
DEFAULT = {"on": True, "max_steps": 10}
STEP_M = 0.05  # a step forward: `max_steps` of them are the reach
DOUBT_M = 0.01  # how much less he knows where he is after a step, or one count of a turn
RISES = {"get_up_back": -0.04, "get_up_front": 0.25,  # how far ahead he stands afterwards (64 simulated worlds) ...
         "get_up_kneeling": 0.04, "get_up_sitting": -0.11}  # ... of where he stood before he went down
FELL = {"get_up_back": -0.18, "get_up_front": 0.23}  # ... of where he fell over (44 shoves from every side)
RISE_STEPS = 10  # give or take: as much doubt as after so many steps
TURN_DEG = 120  # the most he may be turned to one side, all turns together
SPARE_M = 0.1  # by so much a turn of 60 degrees on the spot takes him off in one of ten simulated worlds, 5 cm in most


class Step(NamedTuple):
    """What one count of a move does."""

    forward_m: float = 0.0
    left_m: float = 0.0
    turn_deg: float = 0.0
    seconds: float = 1.0
    sways_s: float = 0.0  # before the first one and after the last, together: once in a walk, however many there are

    @property
    def walks(self) -> bool:
        return math.hypot(self.forward_m, self.left_m) > 0.01

    @property
    def turns(self) -> bool:
        return abs(self.turn_deg) > 5

    @property
    def goes(self) -> bool:  # turning and stepping on the spot carry him off a little too, and he does that often
        return any(self[:3])


class At(NamedTuple):
    """Where he stands: metres ahead of where his cables were laid out, to the left of it, degrees turned to the left."""

    x: float = 0.0
    y: float = 0.0
    turned: float = 0.0

    def then(self, way: At) -> At:
        """After going that way from here."""
        c, s = math.cos(math.radians(self.turned)), math.sin(math.radians(self.turned))
        return At(self.x + c * way.x - s * way.y, self.y + s * way.x + c * way.y, self.turned + way.turned)

    def since(self, start: At) -> At:
        """The way from there to here."""
        c, s = math.cos(math.radians(start.turned)), math.sin(math.radians(start.turned))
        x, y = self.x - start.x, self.y - start.y
        return At(c * x + s * y, c * y - s * x, self.turned - start.turned)


# What `verified` does not say: push-ups, where his feet slide back into the plank (with the get-up he then stands 13 cm
# ahead), and the older skills of the learning tools, which nobody has measured.
OLDER = {"push_ups": Step(-0.12, seconds=13),
         "walk_forward": Step(STEP_M), "walk_backward": Step(-STEP_M), "step_left": Step(0, 0.03), "step_right": Step(0, -0.03),
         "turn_left": Step(turn_deg=15), "turn_right": Step(turn_deg=-15)}


def risen(names: Sequence[str], fell: bool) -> float:
    """How far ahead of where he stood before he stands after these get-ups."""
    return sum((FELL if fell else RISES).get(name, 0.0) for name in names)


def older(name: str) -> Step:
    return OLDER.get(name) or Step(STEP_M if "walk" in name else 0)  # user gaits like walk_forward_own


class Leash:
    def __init__(self, settings: Path, reckoning: Path) -> None:
        """reckoning: in the run dir, so that it outlives this process but not a restart of the computer."""
        self.settings, self.reckoning = settings, reckoning
        self.set = DEFAULT | kept(settings, {})
        at = kept(reckoning, {})
        self.x, self.y, self.turned, self.walked = (at.get(k, 0.0) for k in ("x", "y", "turned", "walked"))
        self.laid = 0  # how often he began anew
        self.heading: float | None = None  # what his gyro said when `turned` was last counted

    @property
    def at(self) -> At:
        return At(self.x, self.y, self.turned)

    @property
    def reach(self) -> float:
        return STEP_M * self.set["max_steps"]

    def change(self, on: bool | None = None, max_steps: int | None = None) -> None:
        self.set |= {k: v for k, v in (("on", None if on is None else bool(on)), (
            "max_steps", None if max_steps is None else max(1, min(100, int(max_steps))))) if v is not None}
        keep(self.settings, self.set)
        self.reset()

    def reset(self) -> None:
        """He stands where the cables are laid out."""
        self.x = self.y = self.turned = self.walked = 0.0
        self.laid += 1
        self._keep()

    def placed(self, was: At, at: At, less: float = 0.0) -> None:
        """When he reckoned to be at `was` he saw that he was at `at`, and that takes away the doubt of so many steps. What
        he did since then counts on from there."""
        self.x, self.y, self.turned = at.then(self.at.since(was))
        self.walked = max(0.0, self.walked - less)
        self._keep()

    def since(self, heading: float) -> float:
        """How far he has turned since that was last counted."""
        return 0.0 if self.heading is None else heading - self.heading

    def now(self, heading: float, began: float = 0.0, way: At | None = None,
            rose: Sequence[tuple[float, float]] = ()) -> At:
        """Where he is at this moment, also in the middle of a move, before `moved` counts it. began: his heading when its
        steps began."""
        x, y, _ = self.at.then(At(turned=self.since(began))).then(way) if way else self.at
        for ahead, turned in rose:
            to = math.radians(self.turned + turned)
            x, y = x + ahead * math.cos(to), y + ahead * math.sin(to)
        return At(x, y, self.turned + self.since(heading))

    def facing(self, heading: float) -> None:
        """What his gyro says between two moves: hands that turn him, or a fall, wind his cables too."""
        self.turned += self.since(heading)
        self.heading = heading

    def seen(self) -> None:
        """Somebody sees that he is on his place and his cables are loose, but not how far he has come."""
        self.walked = 0.0
        self._keep()

    def check(self, step: Step, count: int) -> None:
        """ValueError when these steps would lead too far."""
        if not self.set["on"]:
            return
        x, y = self._after(step, count)
        far = math.hypot(x, y)
        doubt = DOUBT_M * (self.walked + count)
        if step.walks and far > math.hypot(self.x, self.y) and far + doubt > self.reach:
            raise ValueError(f"after {self.walked:.0f} steps I'm not sure enough any more where I am. Somebody has to lift me "
                             "and set me down where I may walk" if doubt > far else
                             f"that is about {far * 100:.0f} cm from where my cables were laid out, too far for them. I can "
                             "walk back, or somebody sets me down where I may walk")
        turned = self.turned + step.turn_deg * count
        if step.turns and abs(turned) > max(TURN_DEG, abs(self.turned)):
            raise ValueError(f"I'd have turned {abs(turned):.0f} degrees to the {'left' if turned > 0 else 'right'} in all, "
                             "and my cables would wind around me. I can turn the other way")

    def strained(self, at: At) -> bool:
        """In the middle of a move he has come to where his cables end. From near there he may go SPARE_M further, or he
        could not turn round to walk home."""
        return self.set["on"] and math.hypot(at.x, at.y) > max(self.reach, math.hypot(self.x, self.y) + SPARE_M)

    def moved(self, step: Step, count: int, seconds: float, done: bool, turn_deg: float,
              rose: Sequence[tuple[float, float]] = (), way: At | None = None) -> At:
        """A move is over: it ran for so long, and he turned so far. rose: getting up in between took him so far ahead
        (`risen`), turned so far by then. way: how far his steps took him, as his legs say. Says where he is now, seen from
        where it began."""
        start = self.at
        share = 1.0 if done else min(1.0, max(0.0, seconds - step.sways_s / 2) / (step.seconds * count))
        if step.goes:
            self.x, self.y = self.at.then(way)[:2] if way else self._after(step, count * share, turn_deg / 2)
            self.walked += count * share
        for ahead, turned in rose:
            self.x, self.y = self._after(Step(ahead), 1, turned)
            self.walked += RISE_STEPS
        self.turned += turn_deg
        if step.goes or rose or abs(turn_deg) > 1:
            self._keep()
        return self.at.since(start)

    def _after(self, step: Step, count: float, turn_deg: float = 0.0) -> tuple[float, float]:
        way = math.radians(self.turned + turn_deg)
        ahead, left = step.forward_m * count, step.left_m * count
        return (self.x + ahead * math.cos(way) - left * math.sin(way), self.y + ahead * math.sin(way) + left * math.cos(way))

    def _keep(self) -> None:
        try:
            keep(self.reckoning, {"x": self.x, "y": self.y, "turned": self.turned, "walked": self.walked})
        except OSError as e:
            log.warning("leash: %s", e)

    def public(self) -> dict:
        return {**self.set, "walked": round(self.walked), "away_cm": round(100 * math.hypot(self.x, self.y)),
                "ahead_cm": round(100 * self.x), "left_cm": round(100 * self.y), "turned_deg": round(self.turned)}
