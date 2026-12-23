"""What a vision model makes of the desk camera's pictures: how a move looked (moves.py asks that) and where Tony is.

He may walk only where the camera sees him, on his place (`place` in home.json; "the carpet" if nothing is set). A look
takes seconds, so it belongs into the pause between two moves; it never steers a running one.
"""

from __future__ import annotations

from collections.abc import Callable

WHOLE = {"type": "boolean",
         "description": "all of him, both feet included, is inside the picture and nothing hides him"}
PLACE = {"type": "string", "enum": ["on", "edge", "off", "unclear"],
         "description": "his feet (or his body, if he lies) and his place: well on it, within a foot's length of its "
                        "edge or of anything he could hit there, off it, or not to be seen"}
BOX = {"type": "array", "items": {"type": "integer"},
       "description": "[left, top, right, bottom] of him, in thousandths of that picture's size, or []"}
# the ways on the floor as the picture shows them (near = towards the camera), clockwise from above
SIDES = ("near", "near_left", "left", "far_left", "far", "far_right", "right", "near_right")
WHERE = {
    "type": "object", "additionalProperties": False,
    "required": ["visible", "whole", "box", "pose", "faces", "place", "floor_cm", "cables", "cable_at", "somebody",
                 "seen"],
    "properties": {
        "visible": {"type": "boolean", "description": "Tony is in the picture"},
        "whole": WHOLE, "box": BOX,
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
his front from his back: his face has one eye, a camera, and the cables leave him at his back.

Say only what the picture shows. What is cut off, hidden or too dark is "unclear"; do not guess."""
HIS = ("forward", "right", "back", "left")  # clockwise too, a quarter turn each
STEP_CM, WALK_CM = 5, 35  # one step; the five he takes at most before the next look, and some room to spare
CUT = 15  # thousandths: a box this near to the picture's edge is cut off there


class NoVerdict(RuntimeError):
    pass


def ask_model(prompt: str, images: list[bytes], schema: dict) -> dict:
    try:
        from tonypi.mind.models import NoModel, ask
    except ImportError as e:
        raise NoVerdict("no vision model is wired yet (tonypi.mind.models)") from e
    try:
        return ask(prompt, images=images, schema=schema, job="judge")
    except NoModel as e:
        raise NoVerdict(str(e)) from e


def where(picture: bytes, place: str, ask: Callable[[str, list[bytes], dict], dict] = ask_model) -> dict:
    """WHERE, and for his next step: `may_walk` with `why_not`, and in his own directions `free_cm` (how far the free floor
    goes on, None = unclear), `room` (the same in a word, or a cable), `may_go` (the ways he may take a step, and "turn" if
    he may turn on the spot) and `into_view` (the free ways that bring him back into the picture when its edge cuts him
    off)."""
    found = ask(LOOK.format(place=place), [picture], WHERE)
    chest = SIDES.index(found["faces"]) if found["faces"] in SIDES else None
    his = {} if chest is None else {d: (chest + 2 * n) % 8 for n, d in enumerate(HIS)}
    free = {d: None if (cm := found["floor_cm"][SIDES[side]]) < 0 else cm for d, side in his.items()}
    room = {d: "cable" if SIDES[side] in found["cable_at"] else _word(free[d]) for d, side in his.items()}
    left, top, right, bottom = found["box"] if len(found["box"]) == 4 else (500, 500, 500, 500)
    into_view = [d for way, cut in (("far", bottom > 1000 - CUT or top < CUT), ("right", left < CUT),
                                    ("left", right > 1000 - CUT)) if cut
                 for d, side in his.items() if (side - SIDES.index(way) + 1) % 8 <= 2 and room[d] not in ("cable", "none")]
    why = [text for wrong, text in (
        (not found["visible"], "he is not in the picture"),
        (found["visible"] and not found["whole"], "not all of him is in the picture"),
        (found["pose"] != "standing", f"he is {found['pose']}" if found["pose"] != "unclear" else "his pose is unclear"),
        (found["place"] != "on", {"edge": "he is at the edge of his place", "off": "he is off his place"}.get(
            found["place"], "it is unclear where his feet are")),
        (found["cables"] in ("tight", "under his feet"), f"his cables are {found['cables']}"),
        (found["somebody"] == "within his reach", "somebody is within his reach")) if wrong]
    ways = [d for d, floor in room.items() if floor in ("little", "plenty")] + ["turn"] * (not found["cable_at"])
    return {**found, "free_cm": free, "room": room, "may_go": [] if why else ways, "may_walk": not why,
            "into_view": list(dict.fromkeys(into_view)), "why_not": "; ".join(why)}


def _word(free_cm: int | None) -> str:
    if free_cm is None:
        return "unclear"
    return "none" if free_cm < STEP_CM else "little" if free_cm < WALK_CM else "plenty"
