"""How Tony's moves look from the desk. Every move he finishes while the desk camera is live is cut out of the picture,
kept as evidence, scored by a vision model and published as `eval.desk`, so what he learns rests on what really
happened and not only on what his own sensors felt."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path

from . import media, settings
from .eye import LiveEye, NoPicture
from .judge import PLACE, WHOLE, NoVerdict, ask_model

log = logging.getLogger("tonypi.home.moves")

BEFORE_S, AFTER_S = 0.5, 1.0  # shown around a move: how he stood, and whether he stays up
UNSURE_S = 12.0  # wait this long for the picture while its delay is not measured yet
LATE_S = 5.0  # and this long when it is: with a weak Wi-Fi the picture stops for seconds and then catches up
PICTURES = 12
KEEP = 300
VERDICT = {
    "type": "object", "additionalProperties": False,
    "required": ["visible", "did_it", "score", "fell", "seen", "fix", "whole", "place"],
    "properties": {
        "visible": {"type": "boolean", "description": "Tony is in the pictures well enough to judge the move"},
        "did_it": {"type": "string", "enum": ["yes", "partly", "no", "unclear"]},
        "score": {"type": "integer", "description": "0 = nothing like the move, 100 = complete, clean and steady"},
        "fell": {"type": "boolean"},
        "seen": {"type": "string", "description": "what the pictures show, in one or two plain sentences"},
        "fix": {"type": "string", "description": "the one change that would help most, or an empty string"},
        "whole": WHOLE, "place": PLACE}}
PROMPT = """The first picture shows {n} moments in reading order, taken by a camera on the desk, of Tony, a 37 cm tall \
humanoid robot. Each is labelled with the seconds since his move began (minus = before it). The second picture is the \
whole view after it; "whole" and "place" are about that one. His place is {place}.

He was asked to do: {move}{about}
It took {seconds:.1f} s. His own sensors say: {felt}.{holes}

Judge only what the pictures show. If he is hidden, too small or outside the picture, answer visible = false and \
did_it = "unclear" instead of guessing."""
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


class Scorer:
    """add() is called with every `moved` event; publish(topic, data) hands out the scores."""

    def __init__(self, eye: LiveEye, publish: Callable[[str, dict], None], folder: Path,
                 ask: Callable[[str, list[bytes], dict], dict] = ask_model,
                 about: Callable[[str], str] = lambda move: "") -> None:
        self.eye, self.publish, self.folder, self.ask, self.about = eye, publish, folder, ask, about
        self._queue: queue.Queue[dict] = queue.Queue(20)
        threading.Thread(target=self._run, name="home-moves", daemon=True).start()

    def add(self, move: dict) -> bool:
        """Whether this move will be looked at: only while the camera is live, and not when he only turned his head."""
        if self.eye.session is None or not move.get("t_end") or str(move.get("move", "")).startswith("look"):
            return False
        try:
            self._queue.put_nowait(move)
            return True
        except queue.Full:
            log.warning("move %s of job %s is not scored: too many are waiting", move.get("move"), move.get("job"))
            return False

    def _run(self) -> None:
        while True:
            move = self._queue.get()
            try:
                self.score(move)
            except NoPicture as e:
                log.info("job %s (%s) was not seen: %s", move.get("job"), move.get("move"), e)
            except Exception:
                log.exception("scoring job %s", move.get("job"))

    def score(self, move: dict) -> dict:
        t0, t1, lag = float(move["t_start"]), float(move["t_end"]), self.eye.lag.lag
        if lag.source == "measured":
            self.eye.seen_until(t1 + AFTER_S, t1 + AFTER_S + lag.seconds + LATE_S - time.time())
        else:
            time.sleep(max(0.0, t1 + UNSURE_S - time.time()))
        lag = self.eye.moved(t0, t1)
        shots = self.eye.frames(t0 - BEFORE_S, t1 + AFTER_S, PICTURES, width=1920)
        holes = self.eye.holes(t0, t1 + AFTER_S)
        missed = sum(min(b, t1) - a for a, b in holes if a < t1)
        (h, w), (x0, y0, x1, y1) = shots[0][1].shape[:2], media.where_it_moves([image for _, image in shots])
        near = [(f"{t - t0:+.1f} s", image[y0:y1, x0:x1]) for t, image in shots]
        sheet = media.jpeg(media.sheet(near, 480, 4))
        photo = media.jpeg(near[media.height_of([image for _, image in near])][1], 90)
        found = {"job": move.get("job"), "move": move.get("move"), "t_start": t0, "t_end": t1,
                 "result": move.get("result"), "lag": lag, "missed_s": round(missed, 1),
                 "box": [round(1000 * x) for x in (x0 / w, y0 / h, x1 / w, y1 / h)]}  # what sheet and photo show
        try:
            if missed > (t1 - t0) / 2:
                raise NoVerdict(f"the camera sent no picture for {missed:.1f} of the {t1 - t0:.1f} s")
            if lag["source"] != "measured":  # these pictures may show another moment, and a wrong "no" teaches badly
                raise NoVerdict("no movement in the picture matches his body's: he may be out of view, or barely moved")
            found |= self.ask(self._prompt(move, len(shots), holes), [sheet, media.jpeg(shots[-1][1])], VERDICT)
        except NoVerdict as e:
            found |= {"visible": None, "did_it": "unclear", "score": None, "no_verdict": str(e)}
        self._keep(found, sheet, photo)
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

    def _keep(self, found: dict, sheet: bytes, photo: bytes) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        base = self.folder / time.strftime(f"%Y%m%d-%H%M%S-job{found['job']}", time.localtime(found["t_start"]))
        for what, suffix, data in ("sheet", ".jpg", sheet), ("photo", ".photo.jpg", photo):
            base.with_suffix(suffix).write_bytes(data)
            found[what] = str(base.with_suffix(suffix))
        try:
            clip = self.eye.clip(found["t_start"] - BEFORE_S, found["t_end"] + AFTER_S)
            base.with_suffix(".mp4").write_bytes(clip.mp4)
            found["clip"] = str(base.with_suffix(".mp4"))
        except NoPicture:
            pass
        base.with_suffix(".json").write_text(json.dumps(found, indent=1))
        for old in sorted(self.folder.glob("*.json"))[:-KEEP]:
            for f in self.folder.glob(old.stem + ".*"):
                f.unlink(missing_ok=True)

    def found(self, job: int = 0, n: int = 10) -> list[dict]:
        """The last scored moves, newest first; with a job id only that job."""
        out = []
        for f in sorted(self.folder.glob(f"*-job{job}.json" if job else "*.json"), reverse=True)[:n]:
            try:
                out.append(json.loads(f.read_text()))
            except (OSError, ValueError):
                continue
        return out
