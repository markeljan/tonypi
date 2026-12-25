"""Try moves on the body one after the other and write down what happened.

    uv run python tools/try_moves.py                    # Tony's own moves that passed the simulation
    uv run python tools/try_moves.py --original         # Hiwonder's recordings that end on his feet in simulation
    uv run python tools/try_moves.py --original chest   # just this one of them
    uv run python tools/try_moves.py wave_left bow      # just these; the name of a move, a skill or a recording
    uv run python tools/try_moves.py turn_left:2 bow    # two counts of the first one
    uv run python tools/try_moves.py --watch            # the desk camera looks on (docs/HOME.md)
    uv run python tools/try_moves.py --careful turn_left:2 turn_right:2    # moves that he may fall in

Everything goes through tonyd and its guards, gentlest move first. Before each one Tony has to be on his feet, cool and
charged: after a fall he gets up, above 65 C he rests with his motors off, and the round ends below 11 V, when he
cannot get up, or as soon as someone says stop. It works on the simulated body too (tonyd --sim, same TONYPI_RUN_DIR).

--watch: the desk camera is open all the time and says after each move how it looked. Before a move that takes him
somewhere it has to say that he may go that way and so far, before one that takes him to the floor that there is enough
of it on every side, and the round ends when he is no longer well inside his place. When the edge of its picture cuts
him off, the one thing he may do is a step or two that bring him back into it.

--by-feel: for a desk camera that shows him but not his feet, and that nobody is to turn. Then steps and turns go by
what his own legs tell, no further than 30 cm from where the round began. The desk camera only has to see him standing,
with nobody else in the picture and his cables not tight. Before steps ahead he looks at the floor himself, if he can
(motion/way.py), and goes only as far as it is free.

--free CM: and so far the floor is free on every side of where the round begins, as you know from elsewhere: he has
fallen there and got up again, say. By feel that is what it takes for a move that takes him to the floor, because he
does not see what is behind him and beside him. In front of him his own look counts, where he can look.

--careful: the round ends with his first fall, and tools/why_he_fell.py says at once what explains it. It looks at every
turn too, because a turn shows most about his carpet.

Results in ~/.local/share/tonypi/trials/<time>/: moves.jsonl, one line per move, with what the simulator beside him had
expected (`compared`, while tonypi-lab runs) and how far it took him, as his legs tell (`went_cm`), as he sees it on the
carpet (`placed`) and as the desk camera sees it (`before`, `after`); and the whole course of each move (tools/tape.py).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from tape import Tape

from tonypi.core.client import BodyClient, BodyError
from tonypi.home import desk
from tonypi.lab.calibration import Calibration
from tonypi.lab.check import EVERYDAY
from tonypi.lab.moves import ends, read_file
from tonypi.lab.recorder import read
from tonypi.lab.robot import robot_lock
from tonypi.motion import way
from tonypi.motion.around import Ended, Turning, measured
from tonypi.motion.library import REPO_DATA_DIR, load
from tonypi.tonyd.client import TonydClient, TonydError
from tonypi.tonyd.studio import USER_DIR

REST_C, COOL_C, EMPTY_MV, GUARD_DEG = 65, 58, 11_000, 40
GOES = ("walk_", "step_left", "step_right", "turn_")
WAY = {"walk_forward": "forward", "walk_backward": "back", "step_left": "left", "step_right": "right"}
FLOOR = {"lie_down": (20, 35, 32), "lie_down_front": (62, 10, 36), "push_ups": (47, 15, 32), "kneel": (37, 12, 19),
         "sit_down": (14, 49, 34)}  # cm ahead, behind and to each side until he stands again (docs/MOVES.md)
SPARE_CM = 5  # of floor beyond where his steps take him
INTO_VIEW = 2  # steps at once back into the picture, then another look (docs/HOME.md)
NEAR_CM = 30  # by feel: so far from where the round began
SIDE = {"forward": 0, "left": 90, "back": 180, "right": -90}  # degrees to his left
DOWN = {"lie_down": "lie down on his back", "lie_down_front": "lie down on his front", "push_ups": "do push-ups",
        "kneel": "kneel down", "sit_down": "sit down"}  # what he wants the floor for (motion/way.py)
KEEP = ("id", "state", "error", "seconds", "max_tilt_deg", "end_tilt_deg", "lying_after", "yaw_deg", "hottest_after",
        "battery_mv", "t_start", "t_end", "went_cm")
STANDS = ("place", "may_go", "free_cm", "room", "box", "seen")  # what is kept of a look from the desk
SIMULATED = json.loads((REPO_DATA_DIR / "original_moves.json").read_text())
RECORDED_S = 8  # after a move its recording is there (lab/recorder.py)


class Over(Exception):
    """The round ends here."""


def share(stays_up: str) -> float:
    """In how many worlds he stays up: "23/24"."""
    up, of = map(int, stays_up.split("/"))
    return up / of


def ready(tonyd: TonydClient) -> dict:
    while True:
        s = tonyd.state(fresh=True)
        hottest = max((t for t in s["temps"].values() if t is not None), default=0)
        if s["stop_latched"]:
            raise Over("someone said stop")
        if (s["battery_mv"] or 0) < EMPTY_MV:
            raise Over(f"battery at {s['battery_mv']} mV")
        if hottest >= REST_C:
            print(f"  resting at {hottest} C", flush=True)
            while hottest > COOL_C:
                time.sleep(20)
                hottest = max(t for t in tonyd.state(fresh=True)["temps"].values() if t is not None)
            continue
        if not s["lying"]:
            return s
        job = tonyd.call("act", timeout=65, move="get_up", wait=True, wait_s=60)["job"]
        if tonyd.state(fresh=True)["lying"]:
            raise Over(f"he cannot get up ({job.get('error') or job['state']})")


def play(tonyd: TonydClient, name: str, count: int, own: set[str], saved: set[str]) -> dict:
    if name in own:
        return tonyd.call("act", timeout=125, move=name, count=count, wait=True, wait_s=120, label="try")["job"]
    if name in saved:
        return tonyd.run(name, count, guard_tilt_deg=GUARD_DEG, label="try")
    tonyd.call("act", timeout=35, move="ready", wait=True, wait_s=30, label="try")  # they start from a stand
    frames = [{"ms": f.ms, "pos": f.pos} for f in load(name).frames]
    to_the_floor = SIMULATED.get(name, {}).get("tilt_deg", 0) > GUARD_DEG - 10  # push-ups and the like
    return tonyd.play(frames, guard_tilt_deg=None if to_the_floor else GUARD_DEG, hold_s=0.5, label=f"try {name}")


def expected(compared: dict) -> str:
    e = compared["expected"]
    return f"  (simulator: {e['tilt_deg']} and {e['turn_deg']}, surprise {compared['surprise']})"


def needs(name: str, count: int = 1) -> dict[str, int]:
    """cm of free floor on his sides."""
    if name in WAY:
        return {WAY[name]: round(100 * measured(name) * count) + SPARE_CM}
    ahead, behind, aside = FLOOR.get(name, (0, 0, 0))
    return {side: cm for side, cm in zip(("forward", "back", "left", "right"), (ahead, behind, aside, aside)) if cm}


def may_go(name: str, count: int = 1, feel: dict | None = None) -> dict | None:
    """ValueError when the desk camera sees no room for it. What it saw, or None when it need not be asked. feel: how
    far from the beginning of the round he is by his own reckoning (`felt`), which will do for steps while it does not
    see his feet; for the floor that lying down needs see `known`."""
    if not name.startswith(GOES) and name not in FLOOR:
        return None
    at = desk.where()
    if feel is not None and _only_feet_missing(at):
        far = math.hypot(feel["ahead_cm"], feel["left_cm"])
        if name in WAY and (then := _then(feel, name, count)) > max(NEAR_CM, far):
            raise ValueError(f"that would take him {then:.0f} cm from where he began, and nobody sees his feet")
        return at
    if not _into_view(at, name, count):
        if not at["may_walk"]:
            raise ValueError(f"not now: {at['why_not']}")
        if name.startswith(GOES) and WAY.get(name, "turn") not in at["may_go"]:  # a chair, a cable at his foot
            raise ValueError(f"no steps that way now: he may go {' and '.join(at['may_go']) or 'nowhere'}")
    if short := [f"{side} {why}" for side, cm in needs(name, count).items() if (why := _short(at, side, cm))]:
        raise ValueError(f"not enough floor around him: {', '.join(short)}")
    return at


def _into_view(at: dict, name: str, count: int) -> bool:
    """A step or two back into the picture, and nothing is wrong but that its edge cuts him off."""
    return (WAY.get(name) in at.get("into_view", ()) and count <= INTO_VIEW and at["pose"] == "standing"
            and at["place"] in ("on", "unclear") and at["cables"] in ("free", "unclear")
            and at["somebody"] != "within his reach")


def _only_feet_missing(at: dict) -> bool:
    """He stands there alone, and the picture ends above his feet."""
    return (at["visible"] and not at["feet"] and at["pose"] == "standing" and at["somebody"] == "nobody"
            and at["cables"] in ("free", "unclear"))


def felt(tonyd: TonydClient, began: dict | None = None) -> dict:
    """Where he stands by his own reckoning (tonyd/leash.py), in cm from where he stood when the round began."""
    at = tonyd.call("tether")["tether"]
    return {k: at[k] - (began or {}).get(k, 0) for k in ("ahead_cm", "left_cm")} | {"turned_deg": at["turned_deg"]}


def _then(feel: dict, name: str, count: int) -> float:
    """How far from the beginning these steps would take him, cm."""
    way, cm = math.radians(feel["turned_deg"] + SIDE[WAY[name]]), 100 * measured(name) * count
    return math.hypot(feel["ahead_cm"] + cm * math.cos(way), feel["left_cm"] + cm * math.sin(way))


def he_looks(name: str, count: int) -> float | None:
    """Before steps ahead and before he goes down to the floor he looks at it, and up again: so many cm are free in
    front of him. ValueError when that is not enough. None when he need not look, or cannot."""
    need = needs(name, count)
    if "forward" not in need:
        return None
    turning = Turning(BodyClient())
    try:
        free = way.ahead(turning, DOWN[name], need["left"] / 100) if name in FLOOR else way.ahead(turning)
        turning.straighten()
    except BodyError as e:  # his neck is locked, his camera is gone, it is too dark: then by feel alone
        print(f"  he cannot look at the floor himself: {e}", flush=True)
        return None
    except Ended as e:
        raise Over(str(e)) from e
    then = f", then {free.what}" if free.what else ""
    print(f"  he sees {free.cm:.0f} cm of free floor in front of him{then}", flush=True)
    if free.cm < need["forward"]:
        raise ValueError(f"not enough floor in front of him: {free.cm:.0f} of {need['forward']} cm")
    return free.cm


def known(name: str, feel: dict, free_cm: float, sees_cm: float | None) -> None:
    """By feel down to the floor: ValueError unless there is enough of it on every side. free_cm: around where the round
    began (`--free`); sees_cm: what he sees of it in front of him himself, and that is what counts there."""
    room = {}
    for side, deg in SIDE.items():
        way = math.radians(feel["turned_deg"] + deg)
        room[side] = free_cm - feel["ahead_cm"] * math.cos(way) - feel["left_cm"] * math.sin(way)
    if sees_cm is not None:
        room["forward"] = sees_cm
    if short := [f"{side} {room[side]:.0f} of {cm} cm" for side, cm in needs(name).items() if room[side] < cm]:
        raise ValueError(f"not enough floor around him that is known to be free: {', '.join(short)}")


def _short(at: dict, side: str, cm: int) -> str | None:
    if at["room"].get(side) == "cable":
        return "a cable"
    free = at["free_cm"].get(side)
    return "unclear" if free is None else f"{free} of {cm} cm" if free < cm else None


def ends_lying(name: str) -> bool:
    file = REPO_DATA_DIR / "moves" / f"{name}.json"
    return file.exists() and ends(read_file(file).get("move") or {}) == "lying"


def looked(job: dict) -> dict | None:
    """What the desk camera saw of it. None when it was looking away."""
    try:
        view = desk.verdict(job["id"])
    except desk.HomeError as e:
        print(f"  desk camera: {e}", flush=True)
        return None
    if view.get("no_verdict"):  # the picture froze, or nothing in it moved like he did
        said = f"no opinion, {view['no_verdict']}"
    else:
        said = f"{view['did_it']} {view['score']}, {view['seen']} {view['fix']}"
    print(f"  desk camera: {said.rstrip()}", flush=True)
    return view


def out_of_place(name: str, view: dict | None, by_feel: bool = False) -> tuple[str | None, dict | None]:
    """Why the round ends after this move: he is no longer well inside his place, or he took steps and nobody saw it.
    And where the desk camera sees him after steps."""
    at, place = None, (view or {}).get("place")
    if name.startswith(GOES):
        try:
            at = desk.where()
        except desk.HomeError as e:
            return f"nobody sees where he is after his steps ({e})", None
        if by_feel and _only_feet_missing(at):
            return None, at
        place = at["place"]
    if place in ("edge", "off") or name.startswith(GOES) and place != "on":
        return f"he is not well inside his place ({place})", at
    return None, at


def explained(job: dict) -> bool:
    """tools/why_he_fell.py about this move. False without a recording of it, because the lab does not run."""
    tool, until = Path(__file__).with_name("why_he_fell.py"), time.monotonic() + RECORDED_S
    while True:
        for path in sorted((USER_DIR / "recordings").glob("*.npz"), reverse=True)[:4]:
            if read(path)[1]["job"] == job["id"]:
                subprocess.run([sys.executable, tool, "--short", path], check=False)
                return True
        if time.monotonic() > until:
            print("  nobody recorded it", flush=True)
            return False
        time.sleep(0.5)


def on_the_carpet(at: dict | None) -> str:
    """Where he stands, seen from where his cables were laid out. at: the event `placed`, None if none came."""
    if at is None:
        return "  he does not recognize the carpet"
    return (f"  he sees on the carpet that he stands {at['ahead_cm']:+} cm ahead, {at['left_cm']:+} to the left, "
            f"turned {at['turned_deg']:+}. He was {at['off_cm']} cm off ({at['points']} points say so)")


def kept(at: dict | None) -> dict | None:
    return at and {k: at[k] for k in STANDS if k in at}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*")
    p.add_argument("--original", action="store_true")
    p.add_argument("--watch", action="store_true")
    p.add_argument("--careful", action="store_true")
    p.add_argument("--by-feel", action="store_true")
    p.add_argument("--free", type=float, default=0, metavar="CM")
    args = p.parse_args()
    tonyd = TonydClient()
    own = {m["name"]: m.get("ms", 0) for m in tonyd.call("moves")["moves"] if m["ok"] and m["source"] == "basic moves"}
    saved = {name for name, row in tonyd.call("skills")["details"].items() if row["source"] == "user"}
    if args.original:
        safe = {n: r for n, r in SIMULATED.items() if share(r["stays_up"]) >= EVERYDAY}
        names = args.names or sorted(safe, key=lambda n: safe[n]["tilt_deg"])
    else:
        names = args.names or sorted((n for n in own if not n.startswith("get_up")), key=own.get)  # falls show those
    folder = USER_DIR / "trials" / time.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    (folder / "calibration.json").write_text(json.dumps(Calibration.load().data))
    rows, why, began = [], "all done", felt(tonyd) if args.by_feel else None
    watch = desk.watching("trying moves", 1800) if args.watch else nullcontext()
    with robot_lock(), (folder / "moves.jsonl").open("a") as f, watch:
        for n, name in enumerate(names):
            name, _, count = name.partition(":")
            seen = gone = before = placed = None
            fell = False
            try:
                ready(tonyd)
                feel = began and felt(tonyd, began)
                before = may_go(name, int(count or 1), feel) if args.watch else None
                if before and not (began and _only_feet_missing(before)):
                    tonyd.call("tether", seen=True)  # all is well with his cables: no more doubt about where he is
                if feel:
                    sees = he_looks(name, int(count or 1))
                    if name in FLOOR:
                        known(name, feel, args.free, sees)
                with Tape() as tape:
                    job = play(tonyd, name, int(count or 1), set() if args.original else set(own), saved)
                    seen = tape.wait("compared", 4, job=job["id"])
                    if name.startswith(GOES):  # then he looks at it (tonyd/place.py)
                        placed = tape.wait("placed", 2, job=job["id"])
                fell = any(e["event"] == "fell" for e in tape.events)  # tonyd gets him up and finishes the move
                tape.save(folder / f"{n + 1:03}-{name}.npz")
            except Over as e:
                why = str(e)
                break
            except (TonydError, ValueError, desk.HomeError) as e:
                job = {"state": "refused", "error": str(e)}
            row = {"move": name, "simulated": SIMULATED.get(name) if args.original else None}
            row |= {k: job.get(k) for k in KEEP} | {"fell": fell, "compared": seen, "placed": placed, "desk": None}
            row["ok"] = row["state"] == "done" and not fell and bool(row["lying_after"]) == ends_lying(name)
            print(f"{n + 1}/{len(names)} {name:28} {row['state']:9} tilt {row['max_tilt_deg']} turn {row['yaw_deg']}"
                  f"{'' if seen is None else expected(seen)}"
                  f"{'' if row['ok'] else '  FELL' if fell or row['lying_after'] else '  NO'}"
                  f"{'  ' + row['error'] if row['error'] else ''}", flush=True)
            if name.startswith(GOES) and "id" in job:
                print(on_the_carpet(placed), flush=True)
            if args.watch and "id" in job:
                row["desk"] = looked(job)
                gone, after = out_of_place(name, row["desk"], args.by_feel)
                row |= {"before": kept(before), "after": kept(after)}
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            if args.careful and "id" in job and (fell or name.startswith("turn_")):
                explained(job)
                gone = gone or ("he fell" if fell else None)
            if gone:
                why = gone
                break
    good = sum(r["ok"] for r in rows)
    print(f"{good} of {len(rows)} worked, {len(names) - len(rows)} not tried ({why}). {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
