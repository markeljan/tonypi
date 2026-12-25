"""He goes somewhere with his everyday steps: to somebody, or back to his place.

    from tonypi.motion.going import come, go_back
    come(BodyClient(), look)     # "come here": he turns to whoever is there, walks up and stops in front of them
    go_back(BodyClient())        # "go back to your place": where his cables are laid out, looking the way he did there

After every few steps he looks again, or reckons where he is by now: people move, and steps come out a little different
every time. How long they are on this floor his legs tell him, and that is how he counts the next ones. His cable, the stop
and his balance watch over each of them, as always. Whoever sends him somewhere else meanwhile ends it.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from tonypi.core.client import BodyClient, BodyError
from tonypi.motion.around import NEAR_DEG, Ended, Turning, _jpeg, bearing, find, measured

NEAR_M = 0.7  # in front of somebody: they can shake his hand, and he does not step on their feet
SHARE = 0.8  # of the way that is left at once: how far away somebody is, he can only guess
UNKNOWN_M = 1.2  # so far away is who comes without a guess
ASTRAY_DEG = 15.0  # so far off his way he turns before he goes on
MOST = 5  # steps at once, then he looks
LOOKS, ROUNDS = 12, 12
CLOSE_CM = 3.5  # about one step
LOOK_S = 3.5  # so long he waits for his own look at the carpet, which takes 2 s more in the dark
AHEAD, BACK, LEFT, RIGHT = "walk_forward", "walk_backward", "step_left", "step_right"
TURN = "turn_left"  # what `may_go` is asked before a turn, to either side


@dataclass
class Went:
    there: bool = False  # he is where he wanted to be
    walked_cm: float = 0.0
    why: str | None = None  # why he is not
    person: dict | None = None  # what the last look said about them; None = he saw nobody


def come(body: BodyClient, look: Callable[[bytes], object], x: float | None = None,
         may_go: Callable[[str], None] = lambda move: None) -> Went:
    """Walk up to somebody, best to one who looks at him, and stop in front of them. look and x: see `around.face`.
    may_go(move) is asked before every turn and walk and raises BodyError when there is no room."""
    turning = Turning(body, lambda: may_go(TURN))
    faced = find(turning, look, x)
    out = Went(person=faced.person, why=faced.why or (None if faced.found else "I don't see anybody"))
    try:
        for _ in range(0 if out.why else LOOKS):
            if out.person is None:
                view = turning.view()
                if not (people := look(_jpeg(view)).people):
                    raise BodyError("I don't see them any more")
                out.person = min(people, key=lambda p: abs(bearing(p["x"], view)))  # still the same one
                if abs(off := bearing(out.person["x"], view)) > ASTRAY_DEG:
                    turning.to(view.heading + off)
            left = (out.person.get("distance_m") or UNKNOWN_M - out.walked_cm / 100) - NEAR_M
            if left <= 0:
                out.there = True
                return out
            out.walked_cm += _walk(turning, AHEAD, 100 * SHARE * left, may_go)
            out.person = None
        out.why = out.why or "I walked and walked, and they are still not near"
    except (BodyError, Ended) as e:
        out.why = str(e)
    return out


def go_back(body: BodyClient, may_go: Callable[[str], None] = lambda move: None) -> Went:
    """Back to where his cables were laid out or somebody set him down, looking the way he did there. He knows that from
    the carpet he sees (tonyd/place.py), within a step; where he does not recognize it only from the steps and turns he
    made, so about."""
    out, turning = Went(), Turning(body, lambda: may_go(TURN))
    try:
        for _ in range(ROUNDS):
            at = _where(body)
            ahead, left = at["ahead_cm"], at["left_cm"]
            if abs(at["turned_deg"]) >= NEAR_DEG:
                turning.to(turning.heading - at["turned_deg"])
            elif abs(ahead) > CLOSE_CM:
                out.walked_cm += _walk(turning, BACK if ahead > 0 else AHEAD, abs(ahead), may_go)
            elif abs(left) > CLOSE_CM:
                out.walked_cm += _walk(turning, RIGHT if left > 0 else LEFT, abs(left), may_go)
            else:
                out.there = True
                return out
        out.why = "I walked and walked, and I am still not there"
    except (BodyError, Ended) as e:
        out.why = str(e)
    return out


def _where(body: BodyClient) -> dict:
    """What he reckons, once he has looked at the carpet after his last step: that takes him half a second by day."""
    until = time.monotonic() + LOOK_S
    while (at := body.tonyd.state()["tether"]).get("looking") and time.monotonic() < until:
        time.sleep(0.05)
    return at


def _walk(turning: Turning, move: str, cm: float, may_go: Callable[[str], None]) -> float:
    """So far at once, or as far as his cable lets him. Says how far that was, as his legs tell."""
    each = turning.per_count.setdefault(move, 100 * measured(move))
    count = max(1, min(MOST, round(cm / each)))
    may_go(move)
    while True:
        try:
            went = math.hypot(*turning.act(move, count)["went_cm"])
            if went / count > 1:
                turning.per_count[move] = went / count
            return went
        except BodyError:
            if count == 1:
                raise
            count -= 1
