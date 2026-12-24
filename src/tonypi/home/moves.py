"""How Tony's moves look from the desk. Every move he finishes while the desk camera is live is scored by a vision model
and published as `eval.desk`, so what he learns rests on what really happened and not only on what his own sensors felt.

People live in that room, and nobody asks them. So the model sees only Tony and what is right around him, once it is known
where he is. Of a scored move only his part of the picture is kept, without sound, and of a move without a score, or with
somebody undressed in the picture, only the words. A video of him that somebody asked for keeps the whole view and its
sound."""

from __future__ import annotations

import itertools
import logging
import os
import queue
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from tonypi.core.files import keep

from . import media, settings
from .eye import LiveEye, NoPicture
from .judge import BOX, PLACE, WHOLE, NoVerdict, ask_model

log = logging.getLogger("tonypi.home.moves")

BEFORE_S, AFTER_S = 0.5, 1.0  # shown around a move: how he stood, and whether he stays up
LATE_S = 5.0  # so long the pictures of a move may take: with a weak Wi-Fi they stop for seconds and then catch up
PICTURES = 12
TILE = 170_000  # pixels of each on the sheet: twelve make two megapixels, whatever shape he is cut out in
KEEP = 300
ASKED = "a film"  # why the camera is open when somebody asked for a video of him (voice/talk.py)
VERDICT = {
    "type": "object", "additionalProperties": False,
    "required": ["visible", "did_it", "score", "fell", "seen", "fix", "whole", "place", "him", "people"],
    "properties": {
        "visible": {"type": "boolean", "description": "Tony is in the pictures well enough to judge the move"},
        "did_it": {"type": "string", "enum": ["yes", "partly", "no", "unclear"]},
        "score": {"type": "integer", "description": "0 = nothing like the move, 100 = complete, clean and steady"},
        "fell": {"type": "boolean"},
        "seen": {"type": "string", "description": "what Tony does in the pictures, in one or two plain sentences"},
        "fix": {"type": "string", "description": "the one change that would help most, or an empty string"},
        "whole": WHOLE, "place": PLACE, "him": BOX,
        "people": {"type": "string", "enum": ["nobody", "somebody", "a face", "undressed"],
                   "description": "who else is in either picture, also at its edge or far away. a face: one that could be "
                                  "recognized. undressed: somebody not fully dressed, or a moment nobody wants kept"}}}
PROMPT = """The first picture shows {n} moments in reading order, taken by a camera on the desk, of Tony, a 37 cm tall \
humanoid robot. Each is labelled with the seconds since his move began (minus = before it). The second picture shows him \
and what is around him after it; "whole", "place" and "him" are about that one. His place is {place}.

He was asked to do: {move}{about}
It took {seconds:.1f} s. His own sensors say: {felt}.{holes}

Judge only what the pictures show. A part of him that their edge cuts off is the camera's doing, not his: judge the rest. \
If he is hidden, too small or outside the picture, or what matters in this move is cut off, answer visible = false and \
did_it = "unclear" instead of guessing. Write only about Tony, never about people: "people" says enough of them."""
HOLES = """
The camera sent nothing {spans}. If what matters happened then, answer did_it = "unclear"."""
WORKED = {"yes": "it worked", "partly": "it worked only partly", "no": "it did not work"}


def _sentence(found: dict) -> str:
    """What his memory keeps of it: nothing, when the pictures do not show it."""
    if not found["visible"] or found["did_it"] not in WORKED:
        return ""
    better = f" Better next time: {found['fix']}" if found.get("fix") else ""
    return (f"{str(found['move']).replace('_', ' ')}, seen from the desk: {WORKED[found['did_it']]}, "
            f"{found['score']} of 100. {found['seen']}{better}")


Shot = tuple[str, np.ndarray]  # when since the move began, and the camera's whole picture then


class Scorer:
    """add() is called with every `moved` event; publish(topic, data) hands out the scores."""

    def __init__(self, eye: LiveEye, publish: Callable[[str, dict], None], folder: Path,
                 ask: Callable[[str, list[bytes], dict], dict] = ask_model,
                 about: Callable[[str], str] = lambda move: "") -> None:
        self.eye, self.publish, self.folder, self.ask, self.about = eye, publish, folder, ask, about
        self.him: list[int] = []  # where he was seen last, in thousandths of the picture ...
        self._seen_at = 0.0  # ... and when
        self._queue: queue.Queue[tuple[dict, bool, float]] = queue.Queue(20)
        threading.Thread(target=self._run, name="home-moves", daemon=True).start()

    def add(self, move: dict, gone: float = 0.0) -> bool:
        """Whether this move will be looked at: only while the camera is live, and not when he only turned his head.
        gone: when he went or was taken somewhere else for the last time before it."""
        if self.eye.session is None or not move.get("t_end") or str(move.get("move", "")).startswith("look"):
            return False
        try:
            self._queue.put_nowait((move, any(w["why"] == ASKED for w in self.eye.status()["watching"]), gone))
            return True
        except queue.Full:
            log.warning("move %s of job %s is not scored: too many are waiting", move.get("move"), move.get("job"))
            return False

    def _run(self) -> None:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)  # his body and his voice go first
        while True:
            move, *how = self._queue.get()
            try:
                self.score(move, *how)
            except NoPicture as e:
                log.info("job %s (%s) was not seen: %s", move.get("job"), move.get("move"), e)
            except Exception:
                log.exception("scoring job %s", move.get("job"))

    def saw(self, box: list[int], at: float) -> None:
        """Where he was at that time. Anything but a box: nobody knows."""
        if at >= self._seen_at:
            self.him, self._seen_at = _box(box), at

    def known(self, gone: float) -> list[int]:
        """Where he is in the picture, if he was seen since then."""
        return self.him if self._seen_at >= gone else []

    def score(self, move: dict, asked: bool = False, gone: float = 0.0) -> dict:
        t0, t1 = float(move["t_start"]), float(move["t_end"])
        self.eye.seen_until(t1 + AFTER_S, t1 + AFTER_S + LATE_S - time.time())
        shots = [(f"{t - t0:+.1f} s", image) for t, image in
                 self.eye.frames(t0 - BEFORE_S, t1 + AFTER_S, PICTURES, width=1920)]
        holes = self.eye.holes(t0, t1 + AFTER_S)
        missed = sum(min(b, t1) - a for a, b in holes if a < t1)
        found = {"job": move.get("job"), "move": move.get("move"), "t_start": t0, "t_end": t1,
                 "result": move.get("result"), "missed_s": round(missed, 1)}
        before = self.known(gone)
        part, view = _around(shots, before)
        if asked:  # that is kept as it is, so all of it has to be judged
            view = media.WHOLE
        try:
            if missed > (t1 - t0) / 2:
                raise NoVerdict(f"the camera sent no picture for {missed:.1f} of the {t1 - t0:.1f} s")
            found |= self.ask(self._prompt(move, len(shots), holes),
                              [_sheet(shots, part), media.jpeg(media.cut(shots[-1][1], view))], VERDICT)
            found["him"] = media.back(found["him"], view)
            self.saw(found["him"], t1 + AFTER_S)
            if not found["visible"] or found["did_it"] == "unclear":
                raise NoVerdict(f"the pictures do not show enough of him: {found['seen']}")
        except NoVerdict as e:
            found |= {"visible": found.get("visible"), "did_it": "unclear", "score": None, "no_verdict": str(e)}
        his = [b for b in (before, _box(found.get("him") or [])) if b]
        self._keep(found, shots, media.within(_his_part(shots, his), view) if his else None, asked)
        self.publish("eval.desk", found | {"text": _sentence(found)})
        return found

    def _prompt(self, move: dict, n: int, holes: list[tuple[float, float]]) -> str:
        name = str(move.get("move") or "a move")
        about, count = self.about(name), int(move.get("count") or 1)
        felt = [f"the move ended as {move.get('result') or 'done'}"]
        if move.get("max_tilt_deg") is not None:
            felt.append(f"he leaned at most {move['max_tilt_deg']:.0f} degrees")
        if move.get("turn_deg") is not None:
            felt.append(f"he turned {move['turn_deg']:+.0f} degrees (+ = to his left)")
        if move.get("got_up_first"):
            felt.append("he was lying when it began and got up first")
        if move.get("recoveries"):
            felt.append(f"he fell and got up again {move['recoveries']} times")
        spans = " and ".join(f"from {a - move['t_start']:+.1f} s to {b - move['t_start']:+.1f} s" for a, b in holes)
        return PROMPT.format(n=n, place=settings.place(), about=f" ({about})" if about else "",
                             move=name.replace("_", " ") + (f", {count} times" if count > 1 else ""),
                             seconds=move["t_end"] - move["t_start"], felt=", ".join(felt),
                             holes=HOLES.format(spans=spans) if holes else "")

    # ---- the evidence --------------------------------------------------------------------------------------------

    def _keep(self, found: dict, shots: list[Shot], part: list[int] | None, asked: bool) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        base = self.folder / time.strftime(f"%Y%m%d-%H%M%S-job{found['job']}", time.localtime(found["t_start"]))
        if part and found["score"] is not None and found["people"] != "undressed":
            pictures = {"sheet": (".jpg", _sheet(shots, part)), "photo": (".photo.jpg", _photo(shots, part))}
            try:
                clip = self.eye.clip(found["t_start"] - BEFORE_S, found["t_end"] + AFTER_S, sound=asked).mp4
                pictures["clip"] = (".mp4", clip if asked else media.cut_out(clip, part))
            except NoPicture:
                pass
            for what, (suffix, data) in pictures.items():
                base.with_suffix(suffix).write_bytes(data)
                found[what] = str(base.with_suffix(suffix))
            if asked:
                found["box"] = part  # of the whole view, where to look
        keep(base.with_suffix(".json"), found)
        for old in sorted(self.folder.glob("*.json"))[:-KEEP]:
            for f in self.folder.glob(old.stem + ".*"):
                f.unlink(missing_ok=True)

    def found(self, job: int = 0, n: int = 10) -> list[dict]:
        """The last scored moves, newest first; with a job id only that job."""
        return list(itertools.islice(settings.scored(self.folder, job), n))


# ---- his part of the picture, always in thousandths of it: left, top, right, bottom ----------------------------------

def _box(said: list[int]) -> list[int]:
    return said if len(said) == 4 and said[0] < said[2] and said[1] < said[3] else []


def _part(box: media.Box, image: np.ndarray) -> list[int]:
    return [round(1000 * v / side) for v, side in zip(box, image.shape[1::-1] * 2, strict=True)]


def _around(shots: list[Shot], him: list[int]) -> tuple[list[int], Sequence[int]]:
    """What the judge has to see. On the sheet him with all the movement that hangs together with him, as far as he can
    reach; after the move also a foot's length of the floor around that. When nobody knows where he is, whatever moves
    (maybe just his arm, so with much around it) and the whole view."""
    images = [image for _, image in shots]
    if not him:
        return _part(media.framed(media.where_it_moves(images), images[0], 0.35, least=0.3), images[0]), media.WHOLE
    reach = media.reach(him, images[0])
    moving = media.within(_part(media.where_it_moves(images, media.pixels(him, images[0])), images[0]), reach)
    near = media.framed(media.pixels(moving, images[0]), images[0], 0.12, least=0.3)
    (h, w), (x0, y0, x1, y1) = images[0].shape[:2], him
    foot = max((x1 - x0) * w, (y1 - y0) * h) / 3
    view = media.within([round(v + d) for v, d in zip(moving, (-foot / w, -foot / h, foot / w, foot / h), strict=True)],
                        reach)
    return media.within(_part(near, images[0]), view), view


def _his_part(shots: list[Shot], places: list[list[int]]) -> list[int]:
    """What is kept: where he was before and after the move, and what moved within his reach (half his width)."""
    images = [image for _, image in shots]
    x0, y0, x1, y1 = him = media.pixels(
        [f(p[i] for p in places) for i, f in enumerate((min, min, max, max))], images[0])
    a, b, c, d = media.where_it_moves(images, him)
    reach = (x1 - x0) // 2
    near = (max(a, x0 - reach), max(b, y0 - reach), min(c, x1 + reach), min(d, y1 + reach))
    return _part(media.framed(near, images[0], 0.04, least=0.1), images[0])


def _sheet(shots: list[Shot], part: list[int]) -> bytes:
    near = [(label, media.cut(image, part)) for label, image in shots]
    h, w = near[0][1].shape[:2]
    return media.jpeg(media.sheet(near, round((TILE * w / h) ** 0.5), 4))


def _photo(shots: list[Shot], part: list[int]) -> bytes:
    near = [media.cut(image, part) for _, image in shots]
    return media.jpeg(near[media.height_of(near)], 90)
