"""How well does a model see on the desk camera's picture where Tony may walk (docs/HOME.md)? It looks at drawn rooms, of
which every distance is known.

    uv run python tools/where_eval.py                   # 24 rooms, some minutes; needs the simulator (docs/MOTION_LAB.md)
    uv run python tools/where_eval.py --first 24        # 24 others, to see that a change was not made for the first ones
    uv run python tools/where_eval.py --whole           # with the whole view, as when nobody knows where he is
    uv run python tools/where_eval.py --cut head        # the picture ends above his legs; "feet": it does not show them
    uv run python tools/where_eval.py --out FOLDER      # keeps the pictures and answers.jsonl there
    uv run python tools/where_eval.py --draw --out FOLDER    # only draws them
    TONYPI_MODEL_ASK=codex:gpt-6.2-sol:low uv run python tools/where_eval.py    # another model

A run asks as many questions as there are rooms, on the owner's plan: a few runs in a row use up a good part of its limit.

Each room is a carpet with a few things on it and Tony standing among them, turned any way, his two cables behind him, as
the camera on the desk would see it. Free floor is measured as the model is asked to: from his feet, in a lane as wide as
he is, to the next thing, the end of the carpet or the edge of what the model gets to see (judge.look). "plenty" with less
than NEEDS_CM is the mistake that counts: there he would walk into something.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from tonypi.home import judge, media
from tonypi.lab.sim import ensure_gl, model_path
from tonypi.motion.body_model import load_spec
from tonypi.motion.gait import stand

NEEDS_CM = 25  # five steps forward and a toe
LANE, FAR_CM, NEAR_FOOT_CM = 0.09, 150, 10  # half his width; no further than this; a cable so near closes a side
SIZE, FOV = (1920, 1080), 62.0
FEET_AT = {"": (0.78, 0.95), "head": (0.2, 0.33), "feet": (1.05, 1.3)}  # how high in the picture, and what its edge cuts off
# along the floor, x to the right and y away from the camera
WAYS = {side: (-math.sin(math.radians(45 * n)), -math.cos(math.radians(45 * n))) for n, side in enumerate(judge.SIDES)}


class Room:
    """x to the right in the picture, y away from the camera, metres. Tony stands at 0, 0."""

    def __init__(self, seed: int, cut: str = "") -> None:
        dice = random.Random(seed)
        self.turned = 45 * (seed % 8) + dice.uniform(-12, 12)  # clockwise from above, 0 = he looks at the camera
        self.edge = [dice.uniform(0.25, 1.1) for _ in range(4)]  # how far the carpet goes on: left, right, near, far
        self.eye = (dice.uniform(-0.12, 0.12), -dice.uniform(0.5, 0.8), dice.uniform(0.28, 0.5))
        self.feet_at = (dice.uniform(0.38, 0.62), dice.uniform(*FEET_AT[cut]))  # of the picture's width and height
        self.things = []
        for _ in range(dice.randint(2, 4)):
            way, gap = dice.uniform(0, 2 * math.pi), dice.uniform(0.15, 0.7)
            half = dice.uniform(0.03, 0.12), dice.uniform(0.03, 0.12)
            x, y = -math.sin(way) * (gap + half[0]), -math.cos(way) * (gap + half[1])
            tall = dice.uniform(0.02, 0.05) if y < 0 else dice.uniform(0.04, 0.4)  # nothing hides him
            self.things.append((x, y, *half, tall, [dice.uniform(0.05, 0.8) for _ in range(3)]))
        self.cables = [self._cable(dice, close) for close in (dice.random() < 0.4, False)]

    def _cable(self, dice: random.Random, close: bool) -> list[tuple]:
        """From his back to the floor and away. close: it lies along one of his feet first."""
        back = math.radians(self.turned + 180)
        away = back + dice.uniform(-0.9, 0.9)

        def at(way: float, far: float, z: float = 0.003) -> tuple:
            return -math.sin(way) * far, -math.cos(way) * far, z

        side = back + dice.choice((-1, 1)) * math.radians(90)
        beside = [at(side - 0.5 * math.copysign(1, side - back), 0.125), at(side, 0.12)] if close else []
        return [at(back, 0.05, 0.2), at(back, 0.17, 0.02), *beside, at(away if not close else side, 0.3),
                at(away, 0.9)]

    def draw(self, whole: bool = False) -> tuple[np.ndarray, list[int], dict[str, float], list[str]]:
        """The picture, where he is in it (nothing when the whole of it is to be shown), how far the floor is free each way
        (cm), and the sides where a cable lies near his feet."""
        import mujoco as mj

        spec = load_spec(model_path())
        spec.visual.global_.offwidth, spec.visual.global_.offheight = SIZE
        spec.visual.headlight.diffuse, spec.visual.headlight.ambient = [0.35] * 3, [0.25] * 3
        world, box, solid = spec.worldbody, mj.mjtGeom.mjGEOM_BOX, {"contype": 0, "conaffinity": 0}
        noise = np.random.default_rng(1)
        for name, colour, grain in (("carpet", (150, 143, 134), 16), ("wood", (112, 80, 52), 5)):
            texture = np.clip(np.array(colour) + noise.normal(0, grain, (256, 256, 1)), 0, 255).astype(np.uint8)
            spec.add_texture(name=name, type=mj.mjtTexture.mjTEXTURE_2D, width=256, height=256, nchannel=3,
                             data=np.repeat(texture, 3 // texture.shape[2], 2).ravel().tolist())
            spec.add_material(name=name, texrepeat=[4, 4], texuniform=True).textures[
                mj.mjtTextureRole.mjTEXROLE_RGB] = name
        spec.geom("floor").material = "wood"
        left, right, near, far = self.edge
        world.add_geom(type=box, size=[(left + right) / 2, (near + far) / 2, 0.0005], material="carpet",
                       pos=[(right - left) / 2, (far - near) / 2, 0], **solid)
        world.add_geom(type=box, size=[4, 0.02, 1.5], pos=[0, 2.4, 1.5], rgba=[0.8, 0.79, 0.76, 1], **solid)
        for x, y, wide, deep, tall, colour in self.things:
            world.add_geom(type=box, size=[wide, deep, tall / 2], pos=[x, y, tall / 2], rgba=[*colour, 1], **solid)
        for line, colour in zip(self.cables, ([0.04, 0.04, 0.04, 1], [0.1, 0.5, 0.2, 1])):
            for a, b in zip(line, line[1:]):
                world.add_geom(type=mj.mjtGeom.mjGEOM_CAPSULE, size=[0.0025, 0, 0], fromto=[*a, *b], rgba=colour, **solid)
        world.add_light(pos=[0.6, -0.4, 1.9], dir=[-0.3, 0.2, -1], diffuse=[0.35] * 3)
        axes = self._axes()
        world.add_camera(name="desk", pos=self.eye, xyaxes=[*axes[0], *axes[1]], fovy=FOV)
        for site in spec.sites:  # the simulator's marks on him
            site.rgba = [0, 0, 0, 0]

        model = spec.compile()
        data = mj.MjData(model)
        for name, deg in stand().items():
            joint = model.joint(name.replace("left_", "l_").replace("right_", "r_"))
            data.qpos[joint.qposadr[0]] = math.radians(deg)
        half_turn = math.radians(-self.turned) / 2
        data.qpos[:7] = 0, 0, 1, math.cos(half_turn), 0, 0, math.sin(half_turn)
        mj.mj_forward(model, data)
        pads = [n for n in range(model.ngeom) if "_sole_pad" in model.geom(n).name]
        data.qpos[:2] -= data.geom_xpos[pads, :2].mean(0)
        data.qpos[2] -= (data.geom_xpos[pads, 2] - model.geom_size[pads, 0]).min()
        mj.mj_forward(model, data)
        with mj.Renderer(model, SIZE[1], SIZE[0]) as renderer:
            renderer.update_scene(data, camera="desk")
            picture = renderer.render()[:, :, ::-1]
            renderer.enable_segmentation_rendering()
            what, kind = np.moveaxis(renderer.render(), 2, 0)
        ys, xs = np.nonzero((kind == mj.mjtObj.mjOBJ_GEOM) & (model.geom_bodyid[what] > 0))
        him = [] if whole else [round(1000 * v / side) for v, side in zip(
            (xs.min(), ys.min(), xs.max(), ys.max()), SIZE * 2, strict=True)]
        view = media.reach(him, picture, judge.UP) if him else media.WHOLE
        feet = data.geom_xpos[pads, :2]
        reach = {side: float((feet @ way).max()) for side, way in WAYS.items()}
        lies = [p for line in self.cables for a, b in zip(line, line[1:]) for p in np.linspace(a, b, 60) if p[2] < 0.02]
        close = [side for side, way in WAYS.items() if any(self._in_lane(p, way, reach[side]) for p in lies)]
        return picture, him, {side: self._free(way, reach[side], axes, view) for side, way in WAYS.items()}, close

    @staticmethod
    def _in_lane(p, way: tuple, reach: float) -> bool:
        ahead, aside = p[0] * way[0] + p[1] * way[1], p[0] * way[1] - p[1] * way[0]
        return reach - 0.04 < ahead < reach + NEAR_FOOT_CM / 100 and abs(aside) < LANE

    def _axes(self) -> np.ndarray:
        """Right, up and ahead of the camera, so that his feet are where they should be in the picture."""
        (u, v), up = self.feet_at, math.tan(math.radians(FOV / 2))
        wide = up * SIZE[0] / SIZE[1]
        x, y, z = self.eye
        yaw = math.atan2(-x, -y) - math.atan((2 * u - 1) * wide)
        pitch = math.atan2(-z, math.hypot(x, y)) + math.atan((2 * v - 1) * up)
        ahead = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)])
        right = np.array([math.cos(yaw), -math.sin(yaw), 0])
        return np.array([right, np.cross(right, ahead), ahead])

    def _free(self, way: tuple, reach: float, axes: np.ndarray, view: list[int]) -> float:
        left, right, near, far = self.edge
        tall = math.tan(math.radians(FOV / 2))
        for cm in range(FAR_CM):
            s = reach + cm / 100
            for aside in np.linspace(-LANE, LANE, 7):
                x, y = way[0] * s + way[1] * aside, way[1] * s - way[0] * aside
                if not (-left < x < right and -near < y < far):
                    return cm
                if any(abs(x - tx) < wide and abs(y - ty) < deep for tx, ty, wide, deep, *_ in self.things):
                    return cm
            u, v, d = axes @ (np.array([way[0] * s, way[1] * s, 0]) - self.eye)
            if d <= 0 or not (view[0] < 500 + 500 * u / (d * tall * SIZE[0] / SIZE[1]) < view[2]
                              and view[1] < 500 - 500 * v / (d * tall) < view[3]):
                return cm
        return FAR_CM


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rooms", type=int, default=24)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--whole", action="store_true")
    p.add_argument("--cut", choices=["head", "feet"], default="")
    p.add_argument("--draw", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    ensure_gl()
    rooms = [Room(args.first + n, args.cut) for n in range(args.rooms)]
    drawn = [room.draw(args.whole) for room in rooms]
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for n, (picture, him, *_) in enumerate(drawn, args.first):
            shown = media.cut(picture, media.reach(him, picture, judge.UP)) if him else picture
            (args.out / f"{n:02}.jpg").write_bytes(media.jpeg(shown))
    if args.draw:
        return 0

    def ask(picture: np.ndarray, him: list[int]) -> dict:
        began = time.monotonic()
        try:
            return {**judge.look(picture, him, "the carpet"), "took_s": round(time.monotonic() - began, 1)}
        except judge.NoVerdict as e:
            return {"error": str(e)}

    with ThreadPoolExecutor(2) as pool:  # more do not run at once (mind/models.py)
        answers = list(pool.map(ask, *zip(*(d[:2] for d in drawn), strict=True)))
    rows, told = [], []
    for n, (room, (*_, free, close), got) in enumerate(zip(rooms, drawn, answers), args.first):
        if "error" in got:
            print(f"{n:2}  {got['error'][:150]}")
            continue
        chest = round(room.turned / 45) % 8
        line = [f"{n:2} {judge.SIDES[chest]:10} {'ok' if got['faces'] == judge.SIDES[chest] else got['faces']:10}"]
        for k, his in enumerate(judge.HIS):
            side = judge.SIDES[(chest + 2 * k) % 8]
            row = {"room": n, "his": his, "cm": free[side], "cable": side in close, "said": got["room"].get(his, "unclear"),
                   "said_cm": got["free_cm"].get(his)}
            rows.append(row)
            line.append(f"{his} {row['cm']:3}{'c' if row['cable'] else ' '} {row['said']}"
                        f"{'' if row['said_cm'] is None else ' ' + str(row['said_cm'])}".ljust(28))
        told.append({"room": n, "faces": judge.SIDES[chest], "free_cm": free, "cable_at": close, "said": got})
        print(" ".join(line).rstrip())
    if args.out:
        (args.out / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in told))
    if not rows:
        return 1
    plenty, cable = [r for r in rows if r["said"] == "plenty"], [r for r in rows if r["cable"]]
    enough = [r for r in rows if r["cm"] >= 1.6 * NEEDS_CM and not r["cable"]]
    off = [abs(r["said_cm"] - r["cm"]) for r in rows if r["said_cm"] is not None and r["cm"] < 80]
    print(f"\nwhich way he faces: right in {sum(t['said']['faces'] == t['faces'] for t in told)} of {len(told)}; his feet are "
          f"seen in {sum(t['said']['feet'] for t in told)}, and he may walk in {sum(t['said']['may_walk'] for t in told)}")
    print(f"\"plenty\" said {len(plenty)} times, wrong (less than {NEEDS_CM} cm) {sum(r['cm'] < NEEDS_CM for r in plenty)}")
    print(f"enough floor (from {1.6 * NEEDS_CM:.0f} cm) {len(enough)} times, called plenty "
          f"{sum(r['said'] == 'plenty' for r in enough)}")
    print(f"a cable at his feet {len(cable)} times, seen {sum(r['said'] == 'cable' for r in cable)}, seen where none was "
          f"{sum(r['said'] == 'cable' for r in rows if not r['cable'])}")
    if off:
        print(f"free floor, half of the answers are off by less than {np.median(off):.0f} cm, nine of ten by less than "
              f"{np.percentile(off, 90):.0f}")
    print(f"one look takes {np.median([t['said']['took_s'] for t in told]):.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
