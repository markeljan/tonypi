"""How well does a model read off his own picture how far the floor in front of him is free, and where somebody stands
(motion/way.py)? It looks at drawn rooms, of which every distance is known, through his own lens.

    uv run python tools/way_eval.py                 # 24 rooms, about a minute; needs the simulator (docs/MOTION_LAB.md)
    uv run python tools/way_eval.py --first 24      # 24 others, to see that a change was not made for the first ones
    uv run python tools/way_eval.py --light 0.15    # in the evening, with the lamp off
    uv run python tools/way_eval.py --out FOLDER    # keeps the pictures there; with --draw it asks nobody
    TONYPI_MODEL_LOOK=claude:claude-haiku-5-5:low uv run python tools/way_eval.py    # another model

Each room is a carpet that ends somewhere, with things on it, now and then a cable across or somebody's legs, and he looks
down at it.
"into it" is the mistake that counts: he would walk on, although less than that is free.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from tonypi.core.client import BodyError
from tonypi.lab.sim import ensure_gl
from tonypi.motion import neck, way
from tonypi.motion.around import View
from tonypi.motion.going import SPARE_CM
from tonypi.tonyd.place import seen_from

UPRIGHT, FAR_CM = (-1.0, 0.0, 0.0), 120
SIDE, WIDE = 1200, 100.0  # pixels and degrees of the straight picture that his lens then bends
NOISE = 4.0


class Room:
    """x ahead of the middle of his soles, y to his left, metres."""

    def __init__(self, seed: int) -> None:
        dice = random.Random(seed)
        self.edge = dice.uniform(0.25, 1.3), dice.uniform(0.4, 1.1), dice.uniform(0.4, 1.1)  # ahead, left, right
        self.things = []  # ahead, left, half as long and as wide, tall, colour
        for _ in range(dice.randint(0, 2)):
            half = dice.uniform(0.02, 0.08), dice.uniform(0.02, 0.08)
            self.things.append((dice.uniform(0.2, 0.9) + half[0], dice.uniform(-0.3, 0.3), *half, dice.uniform(0.015, 0.3),
                                [dice.uniform(0.05, 0.8) for _ in range(3)]))
        self.cables = []
        if dice.random() < 0.4:
            far, askew = dice.uniform(0.22, 0.8), dice.uniform(-0.25, 0.25)
            self.cables.append(((far - askew, -0.9), (far + dice.uniform(-0.05, 0.05), 0.0), (far + askew, 0.9)))
        self.ink = dice.choice(([0.04] * 3, [0.85] * 3, [0.1, 0.5, 0.2]))
        self.feet = None  # ahead, left: between the tips of somebody's feet, who faces him
        if dice.random() < 0.5:
            self.feet = x, y = dice.uniform(0.5, 1.9), dice.uniform(-0.4, 0.4)
            shoes, jeans = [dice.uniform(0.05, 0.9) for _ in range(3)], [0.13, 0.17, dice.uniform(0.25, 0.45)]
            for side in (-0.09, 0.09):
                self.things += [(x + 0.13, y + side, 0.13, 0.045, 0.08, shoes), (x + 0.19, y + side, 0.055, 0.055, 0.8, jeans)]


def free(room) -> tuple[int, str]:
    """How many cm from the tips of his feet on the strip is free, and what ends it."""
    for cm in range(FAR_CM):
        for y in np.linspace(-way.HALF, way.HALF, 9):
            x = way.TOES + cm / 100
            if x > room.edge[0] or not -room.edge[2] < y < room.edge[1]:
                return cm, "edge"
            for ahead, left, long, wide, tall, _ in room.things:
                if abs(x - ahead) < long and abs(y - left) < wide:
                    return cm, f"thing, {100 * tall:.0f} cm tall"
            for line in room.cables:
                for (ax, ay), (bx, by) in zip(line, line[1:]):
                    if min(ay, by) <= y <= max(ay, by) and abs(ax + (bx - ax) * (y - ay) / (by - ay) - x) < 0.008:
                        return cm, "cable"
    return FAR_CM, ""


def draw(room, tilt: float = way.TILT) -> np.ndarray:
    """What he sees of it."""
    import mujoco as mj

    spec, box, solid = mj.MjSpec(), mj.mjtGeom.mjGEOM_BOX, {"contype": 0, "conaffinity": 0}
    spec.visual.global_.offwidth = spec.visual.global_.offheight = SIDE
    spec.visual.headlight.diffuse, spec.visual.headlight.ambient, spec.visual.map.znear = [0.35] * 3, [0.25] * 3, 0.01
    world, noise = spec.worldbody, np.random.default_rng(1)
    for name, colour, grain in (("carpet", (150, 143, 134), 16), ("wood", (112, 80, 52), 5)):
        texture = np.clip(np.array(colour) + noise.normal(0, grain, (256, 256, 1)), 0, 255).astype(np.uint8)
        spec.add_texture(name=name, type=mj.mjtTexture.mjTEXTURE_2D, width=256, height=256, nchannel=3,
                         data=texture.ravel().tolist())
        spec.add_material(name=name, texrepeat=[4, 4], texuniform=True).textures[mj.mjtTextureRole.mjTEXROLE_RGB] = name
    world.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1], material="wood", pos=[0, 0, -0.001])
    ahead, left, right = room.edge
    world.add_geom(type=box, size=[(ahead + 1) / 2, (left + right) / 2, 0.0005], material="carpet",
                   pos=[(ahead - 1) / 2, (left - right) / 2, 0], **solid)
    world.add_geom(type=box, size=[0.02, 4, 1.5], pos=[2.4, 0, 1.5], rgba=[0.8, 0.79, 0.76, 1], **solid)
    for x, y, long, wide, tall, colour in room.things:
        world.add_geom(type=box, size=[long, wide, tall / 2], pos=[x, y, tall / 2], rgba=[*colour, 1], **solid)
    for line in room.cables:
        for a, b in zip(line, line[1:]):
            world.add_geom(type=mj.mjtGeom.mjGEOM_CAPSULE, size=[0.0025, 0, 0], fromto=[*a, 0.003, *b, 0.003],
                           rgba=[*room.ink, 1], **solid)
    world.add_light(pos=[0.4, 0.6, 1.9], dir=[0.2, -0.3, -1], diffuse=[0.35] * 3)
    right_, down, _ = (neck.attitude(UPRIGHT) @ neck.axes(0.0, tilt)).T
    world.add_camera(name="his", pos=seen_from(UPRIGHT, 0.0, tilt).tolist(), xyaxes=[*right_, *(-down)], fovy=WIDE)
    model = spec.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    with mj.Renderer(model, SIDE, SIDE) as renderer:
        renderer.update_scene(data, camera="his")
        straight = renderer.render()[:, :, ::-1]
    rays = neck.Lens.load().rays(np.stack(np.meshgrid(np.arange(640.0), np.arange(480.0)), -1).reshape(-1, 2))
    u, v = (rays[:, :2] / rays[:, 2:] * (SIDE / 2 / math.tan(math.radians(WIDE / 2))) + SIDE / 2 - 0.5).T
    return cv2.remap(straight, *(k.astype(np.float32).reshape(480, 640) for k in (u, v)), cv2.INTER_LINEAR)


class He:
    """Stands there and looks down (a stand-in for around.Turning)."""

    def __init__(self, room: Room, light: float) -> None:
        self.sees, self.dice, self.shown = light * draw(room).astype(np.float32), np.random.default_rng(0), b""

    tilt = way.TILT  # already

    def bend(self, hold_s: float) -> None:
        pass

    def view(self) -> View:
        grain = self.dice.normal(0, NOISE, self.sees.shape)
        return View(np.clip(self.sees + grain, 0, 255).astype(np.uint8), 0.0, UPRIGHT, way.TILT)

    _seen = view

    def asked(self, prompt: str, jpeg: bytes) -> dict:
        self.shown = jpeg
        return way._ask(prompt, jpeg)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rooms", type=int, default=24)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--light", type=float, default=1.0)
    p.add_argument("--draw", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    ensure_gl()
    rooms = [Room(args.first + n) for n in range(args.rooms)]
    them = [He(room, args.light) for room in rooms]

    def look(he: He) -> tuple[way.Free | str, float]:
        began = time.monotonic()
        try:
            return way.ahead(he, ask=he.asked), time.monotonic() - began
        except BodyError as e:
            return str(e), 0.0

    if args.draw:
        said = [("not asked", 0.0)] * len(them)
        for he in them:
            view = he.view()
            he.shown = cv2.imencode(".jpg", way.drawn(View(way._lit(he, view), 0.0, UPRIGHT, way.TILT)))[1].tobytes()
    else:
        with ThreadPoolExecutor(2) as pool:  # more do not run at once (mind/models.py)
            said = list(pool.map(look, them))
    off, feet, into, took = [], [], 0, []
    for n, (room, he, (got, seconds)) in enumerate(zip(rooms, them, said), args.first):
        cm, what = free(room)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{n:02}.jpg").write_bytes(he.shown)
        if isinstance(got, str):
            print(f"{n:2} {cm:4} cm {what:20} {got[:150]}")
            continue
        off.append(got.cm - min(cm, way.LINES[-1]))
        took.append(seconds)
        into += (wrong := got.cm - SPARE_CM > cm)
        there = room.feet and (math.hypot(*room.feet), math.degrees(math.atan2(room.feet[1], room.feet[0])))
        if there and got.feet:
            feet.append([a - b for a, b in zip(got.feet, there)])
        print(f"{n:2} {cm:4} cm {what:20} said {got.cm:3.0f} cm {got.what:30} feet " + " said ".join(
            f"{at[0]:.2f} m {at[1]:+3.0f}" if at else "none" for at in (there, got.feet)) + " into it" * wrong)
    if off:
        print(f"\nhalf of the answers are off by less than {np.median(np.abs(off)):.0f} cm, nine of ten by less than "
              f"{np.percentile(np.abs(off), 90):.0f}; into it {into} of {len(off)}; one look takes {np.median(took):.1f} s")
    if feet:
        far, aside = np.abs(feet).max(0)
        print(f"{len(feet)} times he saw their feet where they were, at worst {100 * far:.0f} cm and {aside:.0f} degrees off")
    return 0 if off or args.draw else 1


if __name__ == "__main__":
    sys.exit(main())
