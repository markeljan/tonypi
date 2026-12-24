"""How far does his head go to each side? He finds it out himself, 3 degrees at a time (motion/neck.py `reach`).

    uv run python tools/neck_range.py          # to the left, a rest, to the right: one minute
    uv run python tools/neck_range.py left

It moves nothing but his head, never further than 40 degrees, and only while the camera sees how far it really turned.
A stop ends it. What he finds holds from then on, for every look. One pan servo broke at its end stop (2026-12-09): do
this when somebody wants to know it, not again and again.
"""

from __future__ import annotations

import sys
import time

from tonypi.core import bus
from tonypi.core.client import BodyClient, BodyError
from tonypi.lab.robot import RobotError, robot_lock

REST_S, LONGEST_S = 15, 60


def main() -> int:
    body = BodyClient()
    try:
        with robot_lock(), bus.subscribe("looked") as looked:
            for n, side in enumerate(sys.argv[1:] or ("left", "right")):
                time.sleep(REST_S if n else 0)
                body.explore_neck(side)
                end = time.monotonic() + LONGEST_S
                while (ev := looked.get(max(0.0, end - time.monotonic()))) is not None and "explored" not in ev.data:
                    pass
                if ev is None:
                    raise BodyError("nobody said how it went")
                print(f"{side}: he may look {abs(ev.data['pan']):.0f} degrees that way"
                      + (f", but the test broke off: {ev.data['why']}" if ev.data["why"] else ""))
                steps = [s for s in ev.data["steps"] if s["axis"] == "pan"]
                print("   asked and seen:", *(f"{s['asked']:+.0f}/{s['got']}" for s in steps))
                if ev.data["why"]:
                    return 1
    except (BodyError, RobotError) as e:
        print(f"He did not try it: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
