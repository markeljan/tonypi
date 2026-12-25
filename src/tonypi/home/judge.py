"""What a vision model makes of the desk camera's pictures: how a move looked (moves.py asks that) and where Tony is.

He may walk only where the camera sees him, on his place (`place` in home.json; "the carpet" if nothing is set). A look
takes seconds, so it belongs into the pause between two moves; it never steers a running one.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from . import media

WHOLE = {"type": "boolean",
         "description": "all of him, both feet included, is inside the picture and nothing hides him"}
FEET = {"type": "boolean",
        "description": "both his feet and the floor they stand on are inside the picture, not cut off at its edge or hidden "
                       "behind a thing"}
PLACE = {"type": "string", "enum": ["on", "edge", "off", "unclear"],
         "description": "his feet (or his body, if he lies) and his place: well on it, within a foot's length of its "
                        "edge or of anything he could hit there, off it, or not to be seen"}
BOX = {"type": "array", "items": {"type": "integer"},
       "description": "[left, top, right, bottom] of him, in thousandths of that picture's size, or []"}
# the ways on the floor as the picture shows them (near = towards the camera), clockwise from above
SIDES = ("near", "near_left", "left", "far_left", "far", "far_right", "right", "near_right")
WHERE = {
    "type": "object", "additionalProperties": False,
    "required": ["visible", "whole", "feet", "box", "pose", "faces", "place", "floor_cm", "cables", "cable_at",
                 "somebody", "seen"],
    "properties": {
        "visible": {"type": "boolean", "description": "Tony is in the picture"},
        "whole": WHOLE, "feet": FEET, "box": BOX,
        "pose": {"type": "string", "enum": ["standing", "kneeling", "sitting", "lying", "held", "unclear"],
                 "description": "standing: upright on his feet, with straight or with bent knees"},
        "faces": {"type": "string", "enum": [*SIDES, "unclear"],
                  "description": "which way his chest points on the floor: near is straight to the camera, far straight "
                                 "away from it, left and right are those of the picture"},
        "place": PLACE,
        "floor_cm": {"type": "object", "additionalProperties": False, "required": [*SIDES],
                     "properties": {side: {"type": "integer"} for side in SIDES},
                     "description": "how far the free floor of his place goes on from his feet, each way, in cm along "
                                    "the floor: to the next thing in a lane as wide as he is, to the end of his place "
                                    "or to the edge of the picture. -1 where the picture does not show the floor"},
        "cables": {"type": "string", "enum": ["free", "tight", "under his feet", "unclear"],
                   "description": "the cables that go to him: with slack, tight, or he stands on one"},
        "cable_at": {"type": "array", "items": {"type": "string", "enum": [*SIDES]},
                     "description": "the sides of him where a cable lies on the floor so near his feet that one or two "
                                    "steps that way could land on it. One that touches a foot or disappears behind it "
                                    "closes the side behind that foot too. [] if none"},
        "somebody": {"type": "string", "enum": ["nobody", "in the picture", "within his reach"],
                     "description": "a person or an animal, also when only a part of them can be seen"},
        "seen": {"type": "string", "description": "what matters for his next step, in one plain sentence"}}}
LOOK = """A camera on the desk took this picture of the room. Find Tony in it, a 37 cm tall humanoid robot, and say \
where he is. His place is {place}: he may walk only there, and the cables that go to him must stay connected. To tell \
his front from his back: his face has one eye, a camera, his bent knees point to the front, and the cables leave him at \
his back.

Say only what the picture shows. What is cut off, hidden or too dark is "unclear"; do not guess."""
HIS = ("forward", "right", "back", "left")  # clockwise too, a quarter turn each
STEP_CM, WALK_CM = 5, 35  # one step; the five he takes at most before the next look, and some room to spare
STEP_DOUBT, TURN_DOUBT_CM = 0.25, 0.08  # how much less is known where he is after each cm walked and each degree turned ...
ASIDE_CM = 5  # ... and so far beside a lane that the look measured it still counts
ALONE = 0.12  # of the 45 degrees between two sides: turned further from one than this, the other one counts too
CUT = 15  # thousandths: a box this near to the picture's edge is cut off there ...
AIM = ("further to its left", "higher", "further to its right", "lower")  # ... and so the camera would have to look then
UP = 1.2  # times his size above his feet: more of the room is not shown, and the floor behind him is below that


class NoVerdict(RuntimeError):
    pass


def ask_model(prompt: str, images: list[bytes], schema: dict, job: str = "judge") -> dict:
    try:
        from tonypi.mind.models import NoModel, ask
    except ImportError as e:
        raise NoVerdict("no vision model is wired yet (tonypi.mind.models)") from e
    try:
        return ask(prompt, images=images, schema=schema, job=job)
    except NoModel as e:
        raise NoVerdict(str(e)) from e


def ask_soon(prompt: str, images: list[bytes], schema: dict) -> dict:
    """With less thinking: about the floor that was as right (tools/where_eval.py), and he waits for the answer."""
    return ask_model(prompt, images, schema, job="ask")


def look(image: np.ndarray, him: Sequence[int], place: str,
         ask: Callable[[str, list[bytes], dict], dict] = ask_soon) -> dict:
    """where() on the camera's picture. him: where in it he was seen last, in thousandths. The model sees what is above him
    and far from him only when he is not there any more: people live in that room."""
    for view in ([media.reach(him, image, UP)] if him else []) + [media.WHOLE]:
        found = where(media.jpeg(media.cut(image, view)), place, ask, view)
        if found["visible"]:
            break
    return found


def where(picture: bytes, place: str, ask: Callable[[str, list[bytes], dict], dict] = ask_soon,
          view: Sequence[int] = media.WHOLE) -> dict:
    """WHERE, and for his next step: `may_walk` with `why_not`, and in his own directions `free_cm` (how far the free floor
    goes on, None = unclear), `room` (the same in a word, or a cable), `may_go` (the ways he may take a step, and "turn" if
    he may turn on the spot). When the picture's edge cuts him off, `into_view` are the free ways that bring him back into
    it, and `aim` is how the camera would have to look. view: which part of the camera's picture this one is."""
    found = ask(LOOK.format(place=place), [picture], WHERE)
    return carried({**found, "box": media.back(found["box"], view)})


def carried(found: dict, path: Sequence[tuple[float, float, float]] = ()) -> dict:
    """What a look says for his next step, also when he has gone on since then (`reckoned`): so that he need not wait for
    another look before every few steps. path: the moves he made, each (cm ahead, cm to his left, degrees turned to the
    left). Nothing is known beside the lanes that the look measured, nor of what his cables did behind him."""
    chest = SIDES.index(found["faces"]) if found["faces"] in SIDES else None
    heading, x, y, doubt = 45.0 * (chest or 0), 0.0, 0.0, 0.0  # degrees clockwise from near; cm along near and along left
    for ahead, left, turn in path:
        way = math.radians(heading - turn / 2)
        x, y = x + ahead * math.cos(way) + left * math.sin(way), y + ahead * math.sin(way) - left * math.cos(way)
        heading -= turn
        doubt += STEP_DOUBT * (abs(ahead) + abs(left)) + TURN_DOUBT_CM * abs(turn)

    def floor(side: int) -> int | None:
        way, cm = math.radians(45 * side), found["floor_cm"][SIDES[side]]
        along, aside = x * math.cos(way) + y * math.sin(way), abs(y * math.cos(way) - x * math.sin(way))
        return None if cm < 0 or aside > ASIDE_CM else max(0, round(cm - along - doubt))

    free, room = {}, {}
    for n, his in enumerate(HIS if chest is not None else ()):
        way = heading / 45 + 2 * n  # in between two sides both have to be free
        sides = {math.floor(way + ALONE) % 8, math.ceil(way - ALONE) % 8}
        ways = [None if path and his == "back" else floor(side) for side in sides]
        free[his] = None if None in ways else min(ways)
        room[his] = "cable" if any(SIDES[side] in found["cable_at"] for side in sides) else _word(free[his])
    left, top, right, bottom = found["box"] if len(found["box"]) == 4 and not path else (500, 500, 500, 500)
    cut = left < CUT, top < CUT, right > 1000 - CUT, bottom > 1000 - CUT
    into_view = [his for way, off in (("far", cut[1] or cut[3]), ("right", cut[0]), ("left", cut[2])) if off
                 for n, his in enumerate(HIS) if room.get(his) in ("little", "plenty", "unclear")
                 and (chest + 2 * n - SIDES.index(way) + 1) % 8 <= 2]
    aim = "from further away" if cut[0] and cut[2] or cut[1] and cut[3] else " and ".join(
        look for look, off in zip(AIM, cut, strict=True) if off)
    why = [text for wrong, text in (
        (not found["visible"], "he is not in the picture"),
        (found["visible"] and not found["feet"], "his feet are not in the picture"),
        (found["pose"] != "standing", f"he is {found['pose']}" if found["pose"] != "unclear" else "his pose is unclear"),
        (found["place"] != "on", {"edge": "he is at the edge of his place", "off": "he is off his place"}.get(
            found["place"], "it is unclear where his feet are")),
        (found["cables"] in ("tight", "under his feet"), f"his cables are {found['cables']}"),
        (found["somebody"] == "within his reach", "somebody is within his reach")) if wrong]
    ways = [his for his, word in room.items() if word in ("little", "plenty")] + ["turn"] * (not found["cable_at"])
    return {**found, "faces": "unclear" if chest is None else SIDES[round(heading / 45) % 8], "free_cm": free, "room": room,
            "may_go": [] if why else ways, "may_walk": not why, "into_view": list(dict.fromkeys(into_view)), "aim": aim,
            "why_not": "; ".join(why), "reckoned": bool(path)}


def _word(free_cm: int | None) -> str:
    if free_cm is None:
        return "unclear"
    return "none" if free_cm < STEP_CM else "little" if free_cm < WALK_CM else "plenty"
