"""Tony looks to the left and to the right and puts what he sees into one wide picture (motion/around.py).

    uv run python tools/look_around.py                  # his head alone, as far as his neck may turn: 10 s
    uv run python tools/look_around.py --body           # all of him, 40 degrees to the left, to the right, back: 33 s
    uv run python tools/look_around.py 0 40 80 -40 -80  # all of him, to these directions, + = left
    uv run python tools/look_around.py --body --watch   # first the desk camera has to see that there is room to turn

He has to be cool and charged, and a stop ends it, as in tools/try_moves.py. The picture goes to his others: the page
"Pictures and clips" of the dashboard, and his memory. It works on the simulated body too (tonyd --sim, same
TONYPI_RUN_DIR), if something there gives his head a picture.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext

import cv2
from try_moves import Over, may_go, ready

from tonypi.core.client import BodyClient, BodyError
from tonypi.home import desk
from tonypi.lab.robot import RobotError, robot_lock
from tonypi.mind.pictures import keep
from tonypi.motion.around import SIDE_DEG, STOPS, look_around


def room_to_turn() -> None:
    """Asks the desk camera, before every turn: his cables and the things around him are elsewhere after each."""
    try:
        may_go("turn_left")
    except (ValueError, desk.HomeError) as e:
        raise BodyError(str(e)) from None


def seen(headings: list[float]) -> str:
    left, right = max(headings) + SIDE_DEG, SIDE_DEG - min(headings)
    return f"I looked around: one wide picture from {left:.0f} degrees to my left to {right:.0f} to my right"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stops", nargs="*", type=float, help="degrees from where he looks now, + = left")
    p.add_argument("--body", action="store_true", help="turn with all of him, also when his neck may turn")
    p.add_argument("--watch", action="store_true", help="the desk camera films it, and says whether he may turn")
    args = p.parse_args()
    body = BodyClient()
    try:
        with robot_lock(), desk.watching("looking around", 600) if args.watch else nullcontext():
            ready(body.tonyd)
            stops = args.stops or (STOPS if args.body else ())
            got = look_around(body, stops, room_to_turn if args.watch else lambda: None)
    except (Over, BodyError, RobotError, desk.HomeError) as e:
        print(f"He did not look around: {e}")
        return 1
    if got.wide is not None:
        jpeg = cv2.imencode(".jpg", got.wide, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        print(keep(jpeg, "head", seen([v.heading for v in got.views])))
    print("saw", ", ".join(f"{v.heading:+.0f}" for v in got.views) or "nothing",
          f"| looks {got.heading:+.0f} degrees from where he began", f"| {got.why}" if got.why else "")
    return 1 if got.why else 0


if __name__ == "__main__":
    sys.exit(main())
