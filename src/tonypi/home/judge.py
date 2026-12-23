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
SPACE = {"type": "string", "enum": ["none", "little", "plenty", "unclear"]}
WHERE = {
    "type": "object", "additionalProperties": False,
    "required": ["visible", "whole", "box", "pose", "faces", "place", "space", "cables", "cable_at", "somebody", "seen"],
    "properties": {
        "visible": {"type": "boolean", "description": "Tony is in the picture"},
        "whole": WHOLE, "box": BOX,
        "pose": {"type": "string", "enum": ["standing", "sitting", "lying", "held", "unclear"],
                 "description": "standing: upright on his feet, with straight or with bent knees"},
        "faces": {"type": "string", "enum": ["camera", "away", "left", "right", "unclear"],
                  "description": "where his chest points; left and right are those of the picture"},
        "place": PLACE,
        "space": {"type": "object", "additionalProperties": False, "required": ["left", "right", "near", "far"],
                  "properties": {k: SPACE for k in ("left", "right", "near", "far")},
                  "description": "free floor on his place beside him, as the picture shows it (near = towards the "
                                 "camera): none, little (one or two of his 5 cm steps) or plenty"},
        "cables": {"type": "string", "enum": ["free", "tight", "under his feet", "unclear"],
                   "description": "the cables that go to him: with slack, tight, or he stands on one"},
        "cable_at": {"type": "array", "items": {"type": "string", "enum": ["left", "right", "near", "far"]},
                     "description": "the sides of him, as the picture shows them, where a cable lies on the floor so "
                                    "near his feet that one or two steps that way could land on it. One that touches a "
                                    "foot or disappears behind it closes the side behind that foot too. [] if none"},
        "somebody": {"type": "string", "enum": ["nobody", "in the picture", "within his reach"],
                     "description": "a person or an animal, also when only a part of them can be seen"},
        "seen": {"type": "string", "description": "what matters for his next step, in one plain sentence"}}}
LOOK = """A camera on the desk took this picture of the room. Find Tony in it, a 37 cm tall humanoid robot, and say \
where he is. His place is {place}: he may walk only there, and the cables that go to him must stay connected.

Say only what the picture shows. What is cut off, hidden or too dark is "unclear"; do not guess."""
# where the picture shows his forward, right, back and left, for each way his chest can point
AROUND = {"camera": ("near", "left", "far", "right"), "away": ("far", "right", "near", "left"),
          "left": ("left", "far", "right", "near"), "right": ("right", "near", "left", "far")}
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
    """WHERE, and for his next step: `may_walk` with `why_not`, and in his own directions `room` (the free floor, or a
    cable), `may_go` (the ways he may take a step, and "turn" if he may turn on the spot) and `into_view` (the free ways
    that bring him back into the picture when its edge cuts him off)."""
    found = ask(LOOK.format(place=place), [picture], WHERE)
    his = dict(zip(AROUND.get(found["faces"], ()), ("forward", "right", "back", "left")))
    left, top, right, bottom = found["box"] if len(found["box"]) == 4 else (500, 500, 500, 500)
    room = {d: "cable" if way in found["cable_at"] else found["space"][way] for way, d in his.items()}
    into_view = [his[way] for way, cut in (("far", bottom > 1000 - CUT or top < CUT), ("right", left < CUT),
                                           ("left", right > 1000 - CUT))
                 if cut and way in his and room[his[way]] not in ("cable", "none")]
    why = [text for wrong, text in (
        (not found["visible"], "he is not in the picture"),
        (found["visible"] and not found["whole"], "not all of him is in the picture"),
        (found["pose"] != "standing", f"he is {found['pose']}" if found["pose"] != "unclear" else "his pose is unclear"),
        (found["place"] != "on", {"edge": "he is at the edge of his place", "off": "he is off his place"}.get(
            found["place"], "it is unclear where his feet are")),
        (found["cables"] in ("tight", "under his feet"), f"his cables are {found['cables']}"),
        (found["somebody"] == "within his reach", "somebody is within his reach")) if wrong]
    ways = [d for d, free in room.items() if free in ("little", "plenty")] + ["turn"] * (not found["cable_at"])
    return {**found, "room": room, "may_go": [] if why else ways, "into_view": into_view, "may_walk": not why,
            "why_not": "; ".join(why)}
