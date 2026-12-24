"""Standing and walking as a formula instead of a recording, corrected by the IMU while it runs.

The OEM gaits are fixed loops. `Walk` makes the same kind of steps from a handful of numbers (`Gait`), in any direction
and at any speed, so the core can steer it as it goes:

    walk = Walk(forward=60)               # mm/s, keeps its heading; negative = backward
    walk = Walk(heading=45)               # turns 45 degrees to the left on the spot and stops
    pose = walk.start(state)              # joint name -> degrees (lab frame)
    pose = walk.step(state, dt)           # call every `FRAME_S`
    walk.steer(forward=0, side=20)        # new speeds at any time; heading=... for another direction
    walk.finish()                         # puts the feet together; then `walk.done` is True

Every walk starts and ends in `stand()`. Before the first step he stands still for a moment and feels how he leans.

`state` needs `up` (world up in IMU axes), `gyro` (degrees/s, IMU axes) and `heading` (degrees, + = left, any zero).
Whatever is missing or None is simply not corrected.

Tony's legs have no yaw joint. He turns while both feet are on the floor: one slides forward, the other back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

from .balance import felt
from .body_model import SOLE

FRAME_S = 0.05

# Leg geometry in mm, from the pinned model (measured on the CAD): hip roll axis -> hip pitch -> knee -> ankle pitch ->
# ankle roll axis -> sole. The sole's centre is further out than the ankle and a little ahead of it.
HIP_OUT, HIP_LINK, THIGH, SHANK, FOOT_LINK = 32.8, 46.5, 59.1, 58.06, 46.5
SOLE_OUT, SOLE_BACK, SOLE_DOWN = (SOLE["out"] - SOLE["in"]) / 2, (SOLE["back"] - SOLE["front"]) / 2, 13.5


def leg(side: int, forward: float, out: float, height: float) -> dict[str, float]:
    """Joint angles (degrees) that put the centre of the flat sole `forward` mm ahead of the hip, `out` mm to the
    outside of the body's middle, and `height` mm below the hip roll axis. `side` is +1 for the left leg."""
    x = side * (out - HIP_OUT - SOLE_OUT)  # ankle roll axis, + = left
    down = height - SOLE_DOWN
    length = math.hypot(x, down)
    roll = -math.asin(max(-1.0, min(1.0, x / length)))
    reach, back = length - HIP_LINK - FOOT_LINK, -(forward + SOLE_BACK)
    d2 = reach * reach + back * back
    c = (d2 - THIGH**2 - SHANK**2) / (2 * THIGH * SHANK)
    knee = math.acos(max(-1.0, min(0.9998, c)))  # never fully straight: the knee would flip through
    hip = math.atan2(back, reach) - math.atan2(SHANK * math.sin(knee), THIGH + SHANK * math.cos(knee))
    return {"hip_roll": math.degrees(roll), "hip_pitch": math.degrees(hip), "knee": math.degrees(knee),
            "ankle_pitch": math.degrees(-hip - knee), "ankle_roll": math.degrees(-roll)}


@dataclass(frozen=True)
class Gait:
    """The numbers that make a gait. Lengths in mm, angles in degrees, times in seconds."""

    period: float = 0.75  # left step + right step
    height: float = 200.0  # hip roll axis above the sole while standing
    out: float = 46.0  # sole centre from the middle of the body
    ahead: float = 20.0  # sole centre ahead of the hip
    lean: float = 0.0  # torso, + = forward
    lean_speed: float = 0.0  # more of it per 100 mm/s forward
    sway: float = 11.0  # the body moves this far over the standing foot
    sway_lead: float = 0.0  # how much earlier than the foot it does so, in periods
    dwell: float = 1.0  # above 1 the body waits over the standing foot
    lift: float = 12.0  # foot clearance
    land: float = 1.0  # 1: the foot comes up and down at speed, 2: it leaves the floor and lands softly
    match: float = 0.0  # 1: it lands as fast as the floor goes by, 0: standing still beside the body
    flat: float = 0.0  # how much of his rocking the foot in the air takes back, so that it lands flat
    air: float = 1.0  # share of the balancing that the ankle of the foot in the air takes part in
    swing: float = 0.40  # share of the period a foot is in the air
    push: float = 0.0  # the standing leg is this much longer in the middle of the step
    hip_out: float = 0.0  # hip roll added on the standing side, against sagging
    ankle_out: float = 0.0  # the same at the ankle
    arms: float = 8.0  # arm swing
    arms_out: float = 7.0  # degrees the arms are held further away from the hips than in the stand
    turn_wide: float = 0.0  # feet this much further apart at full turning speed
    side_wide: float = 0.0  # ... and at full side speed
    roll_p: float = 0.0  # body shift (mm) per degree of roll away from upright
    roll_d: float = 0.0  # ... per degree/s
    pitch_p: float = 0.0  # hip (degrees) per degree of pitch
    pitch_d: float = 0.0
    ankle_share: float = 0.5  # what the ankles answer to pitch, per what the hips do
    upright: float = 0.0  # pitch the correction aims for, + = forward
    level: float = 0.0  # pitch he should stand at before the first step; the ankles take off what he is away from it
    level_share: float = 0.0  # ... this share of it (a sloping floor, joint zeros that are off, soft servos)
    level_rate: float = 0.0  # and this share per second of what he is away from `level_at` while he walks
    level_at: float = 0.5  # pitch he has on average in this gait
    side_level: float = 0.0  # mm the body moves over for every degree he leans to one side all the time
    max_forward: float = 90.0  # mm/s
    max_side: float = 40.0
    max_turn: float = 18.0  # degrees/s
    slip: float = 1.0  # speed the body gets per speed the feet are given
    back_slip: float = 1.0
    side_slip: float = 1.0
    turn_slip: float = 0.5
    creep: float = 0.0  # mm/s he drifts forward when stepping on the spot; taken off

    def tuned(self, **changes) -> Gait:
        known = {f.name for f in fields(self)}
        return replace(self, **{k: float(v) for k, v in changes.items() if k in known})

    def mix(self, other: Gait, share: float) -> Gait:
        """The gait `share` (0..1) of the way to `other`."""
        if share <= 0:
            return self
        blend = lambda name: (1 - share) * getattr(self, name) + share * getattr(other, name)  # noqa: E731
        return Gait(**{f.name: blend(f.name) for f in fields(self)})


# Tuned on the corrected body in random worlds with pushes, and then on carpets of all depths with the balance sensor he
# really has (docs/MOVES.md). There the ankles do the balancing, and most of it against how fast he tips (pitch_d). More
# than this held him even better, but not if his servos answered 25 ms later than we think.
# Forward, back, sideways and curves ...
WALK = Gait(period=0.9, height=197.0, out=48.0, ahead=20.5, lean=5.9, lean_speed=8.0, sway=22.0, sway_lead=-0.05,
            dwell=1.49, lift=12.0, swing=0.37, hip_out=2.6, ankle_out=-1.5, arms=12.0, turn_wide=3.0, roll_p=0.2,
            roll_d=0.03, pitch_p=0.08, pitch_d=0.03, ankle_share=4.0, upright=0.5, max_turn=8.0, slip=0.66,
            back_slip=0.56, side_slip=0.78, turn_slip=0.2, creep=0.0, side_wide=10.0, level=0.7, level_share=1.0,
            level_rate=0.5, level_at=3.5, side_level=2.0)
# ... and turning on the spot: slower steps with more time on both feet, because that is when he turns. The sway and the
# ankles bring him further over the standing foot than in a walk: a foot that still drags when it swings back turns him
# back too. max_turn is how far the feet slide, and the more a carpet grips them, the more that shakes him: with 15 he
# fell in 13 of 100 turns on carpets that grip like rubber, with 12 in 5.
SPIN = Gait(period=1.19, height=194.0, out=48.0, ahead=17.5, lean=7.0, lean_speed=-2.5, sway=22.0, sway_lead=-0.035,
            dwell=1.62, lift=18.0, swing=0.34, hip_out=3.4, ankle_out=-4.5, arms=12.0, turn_wide=5.0, roll_p=0.38,
            roll_d=0.045, pitch_p=0.08, pitch_d=0.035, ankle_share=4.0, max_turn=12.0, slip=0.83, back_slip=0.87,
            side_slip=0.55, turn_slip=0.34, creep=3.0, side_wide=10.0, level=0.7, level_share=1.0,
            level_rate=0.3, level_at=5.0, side_level=2.0)
# Both feet flat, his weight over the middle of the soles. His hips are 7 mm further back than in Hiwonder's stand,
# because his joints give way forward under load: like this the moves that begin here forgive 14 mm to either side. The
# stand before was made for the weight in the CAD (body_model.FRONT_MM), with the hips 2.5 cm further forward: from
# there he fell on his face in five of six turns.
STAND = Gait(height=213.0, ahead=12.5, out=50.0, lean=0.0)

STAND_ARMS = {"left_shoulder_pitch": 4.0, "right_shoulder_pitch": 4.0, "left_shoulder_roll": 10.0,
              "right_shoulder_roll": -10.0, "left_elbow": -8.0, "right_elbow": 8.0}
HEADING_GAIN = 1.2  # degrees/s of turning per degree off course
HEADING_OK = 7.0  # end a turn on the spot this close: the last step still turns him
LEVEL_MAX, SIDE_MAX, SIDE_S, ANKLE_MAX = 7.0, 12.0, 2.0, 36.0  # degrees, mm, seconds, degrees
STILL_DPS, STILL_S, SETTLE_S = 12.0, 0.15, 0.8  # he feels how he leans once he stood still this long; at most 0.8 s
TURN_TRIES = 3  # steps again when he ends up further off than that (the body swings a few degrees within a step)


def _smooth(x: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, x)))


def _clip(x: float, limit: float) -> float:
    return max(-limit, min(limit, x))


class Walk:
    """`heading` (degrees from where he faces at the start, + = left) is held against drift; None: `turn` is a plain
    turning speed. `seconds` ends the walk by itself. A turn on the spot ends when he stands and faces the heading, or
    after `TURN_TRIES` corrections."""

    def __init__(self, forward: float = 0.0, side: float = 0.0, turn: float | None = None, heading: float | None = None,
                 seconds: float | None = None, gait: Gait | None = None, spin: Gait | None = None) -> None:
        self.walking, self.spinning = gait or WALK, spin or gait or SPIN
        self.want, self.now = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]  # forward and side in mm/s, turn in degrees/s
        self.heading = 0.0 if heading is None and turn is None else heading
        self.seconds = seconds
        self.steer(forward, side, turn)
        self._begin()

    def _begin(self) -> None:
        self.turned: float | None = None  # degrees since the start
        self._last = None
        self.phase, self.size, self.time = self._first(), 0.0, 0.0  # size: 0 standing .. 1 full steps
        self.now = [0.0, 0.0, 0.0]
        self.ending = self.done = self._arrived = False
        self._tries, self._rest = TURN_TRIES, 0.0
        self.roll = self.pitch = self.droll = self.dpitch = 0.0
        self.off_level = self.off_side = 0.0  # degrees the ankles have to make up for, mm the body
        self._settling, self._still, self._lean, self._side = SETTLE_S, 0.0, 0.0, 0.0

    def _first(self) -> float:
        """The phase he begins with. Everything begins with the right foot, but a turn to the left on the spot with the
        left one: so it mirrors a turn to the right. Begun with the outer foot, a turn carries him back."""
        on_the_spot = not (self.want[0] or self.want[1])
        return 0.5 if on_the_spot and (self.want[2] if self.heading is None else self._off()) > 0 else 0.0

    # ---- steering ---------------------------------------------------------------------------------------------------

    def steer(self, forward: float | None = None, side: float | None = None, turn: float | None = None,
              heading: float | None = None) -> None:
        """New speeds (mm/s, degrees/s) from the next frame on; what is left out stays."""
        if turn is not None:
            self.heading = None
        if heading is not None:
            self.heading = float(heading)
        for i, (v, limit) in enumerate(zip((forward, side, turn), self._limits())):
            if v is not None:
                self.want[i] = _clip(float(v), limit)

    def finish(self) -> None:
        self.ending = True

    def _limits(self) -> tuple[float, float, float]:
        return self.walking.max_forward, self.walking.max_side, self.spinning.max_turn

    @property
    def gait(self) -> Gait:
        """The walk, or the turn on the spot, or something in between."""
        forward, side, turn = (abs(n) / limit for n, limit in zip(self.now, self._limits()))
        return self.walking.mix(self.spinning, min(1.0, 2 * turn) * max(0.0, 1 - 3 * (forward + side)))

    # ---- controller -------------------------------------------------------------------------------------------------

    def start(self, state=None) -> dict[str, float]:
        self._begin()
        self._feel(state)
        return self.pose()

    def step(self, state, dt: float) -> dict[str, float]:
        """The pose to be in `dt` seconds from now."""
        self._feel(state)
        if self._felt and self._settling > 0 and not self._settled(dt):
            return self.pose()
        self.time += dt
        if self._felt:
            more = self.gait.level_rate * dt * (self.pitch - self.gait.level_at)
            self.off_level = _clip(self.off_level + more, LEVEL_MAX)
            self.off_side += dt / SIDE_S * (self._over(self.roll) - self.off_side)
        if self._rest > 0:
            self._rest -= dt
            return self.pose()
        self._course()
        period = self.gait.period
        if self.seconds is not None and self.time >= self.seconds:
            self.ending = True
        self.phase += dt / period
        rate = 2 * dt / period  # full speed after half a step
        self.size = max(0.0, self.size - rate) if self.ending else min(1.0, self.size + rate)
        self.now = [n + _clip((0.0 if self.ending else w) - n, m * rate)
                    for n, w, m in zip(self.now, self.want, self._limits())]
        self.done = self.ending and self.size == 0.0
        if self.done and self._arrived and self._tries and abs(self._off()) > HEADING_OK:
            self.ending = self.done = self._arrived = False  # stand still for a moment and turn the rest of the way
            self._tries, self._rest, self.phase = self._tries - 1, 0.4, self._first()
        return self.pose()

    def _settled(self, dt: float) -> bool:
        """He stands still, and the ankles know what they have to take off."""
        self._settling -= dt
        still = abs(self.dpitch) + abs(self.droll) < STILL_DPS
        self._still, self._lean, self._side = (
            (self._still + dt, self._lean + self.pitch * dt, self._side + self.roll * dt) if still else (0.0, 0.0, 0.0))
        if self._still < STILL_S - 1e-6 and self._settling > 0:
            return False
        lean, side = (self._lean / self._still, self._side / self._still) if self._still else (self.pitch, self.roll)
        self.off_level, self._settling = _clip(self.gait.level_share * (lean - self.gait.level), LEVEL_MAX), 0.0
        self.off_side = self._over(side)
        return True

    def _over(self, roll: float) -> float:
        return _clip(self.gait.side_level * roll, SIDE_MAX)

    def _off(self) -> float:
        """Degrees still to turn."""
        return (self.heading or 0.0) - (self.turned or 0.0)

    def _course(self) -> None:
        if self.heading is None:
            return
        off = self._off()
        self.want[2] = _clip(HEADING_GAIN * off, self.spinning.max_turn) if self.turned is not None else 0.0
        if self.ending or self.want[0] or self.want[1] or self.seconds is not None:
            return
        if self.turned is None or abs(off) < HEADING_OK:
            self.ending = self._arrived = True
        elif self.time > 4 + abs(self.heading) / 3:  # he does not get there: slippery floor, weak battery
            self.finish()

    def _feel(self, state) -> None:
        self._felt = (got := felt(state)) is not None
        self.pitch, self.roll, self.dpitch, self.droll = got or (self.walking.upright, 0.0, 0.0, 0.0)
        heading = state.get("heading") if isinstance(state, dict) else getattr(state, "heading", None)
        if heading is not None:
            step = 0.0 if self._last is None else (heading - self._last + 180) % 360 - 180
            self.turned, self._last = (self.turned or 0.0) + step, heading

    def pose(self) -> dict[str, float]:
        k, p = self.size, self.phase % 1.0
        g = self.gait
        stance = STAND.mix(g, k)
        height, out_mm, ahead, lean = stance.height, stance.out, stance.ahead, stance.lean
        wave = _clip(g.dwell * math.sin(2 * math.pi * (p + g.sway_lead)), 1.0)  # + = over the left foot
        body = k * (g.sway * wave - self.off_side - _clip(g.roll_p * self.roll + g.roll_d * self.droll, 15.0))
        fix = k * _clip(g.pitch_p * (self.pitch - g.upright) + g.pitch_d * self.dpitch, 12.0)
        lean += k * g.lean_speed * self.now[0] / 100
        stand, both = 1 - g.swing, max(0.02, 0.5 - g.swing)  # share of the period on the floor; on both feet, twice
        travel = stand * g.period
        forward, turn = self.now[0] - k * g.creep, _clip(self.now[2], g.max_turn)
        ahead_mm = forward * travel / (g.slip if forward > 0 else g.back_slip)
        side_mm = self.now[1] * travel / g.side_slip
        out_mm += k * (g.turn_wide * abs(turn) / g.max_turn + g.side_wide * abs(self.now[1]) / g.max_side)
        slide = math.radians(turn * g.period / 2) * out_mm / g.turn_slip
        arm = g.arms * k * math.sin(2 * math.pi * p) * (1 if self.now[0] >= 0 else -1)
        pose = dict(STAND_ARMS)
        for side, name, shift in ((1, "left", 0.0), (-1, "right", 0.5)):
            q = (p + shift + stand / 2 - 0.25) % 1.0  # 0..stand on the floor, then in the air; left mid stance at 1/4
            if q < stand:
                s, up_mm, press = 0.5 - q / stand, 0.0, math.sin(math.pi * q / stand)
                spin = min(0.0, q / both - 1) + max(0.0, 1 - (stand - q) / both)  # slides only while both feet stand
            else:
                a = (q - stand) / g.swing
                by = -g.match * g.swing / stand
                s = a * (by + a * (3 - 3 * by + a * (2 * by - 2))) - 0.5
                up_mm, press = g.lift * math.sin(math.pi * a) ** g.land, 0.0
                spin = 1 - 2 * _smooth(a)
            joints = leg(side, ahead + s * ahead_mm + side * spin * slide, out_mm + side * (s * side_mm - body),
                         height + k * (g.push * press - up_mm))
            joints["hip_roll"] -= side * k * g.hip_out * press
            joints["ankle_roll"] += side * k * g.ankle_out * press
            joints["hip_pitch"] += fix - lean
            share, level = (1.0, 0.0) if q < stand else (g.air, k * g.flat * (self.pitch - g.level_at))
            joints["ankle_pitch"] += _clip(share * fix * g.ankle_share + k * self.off_level - level, ANKLE_MAX)
            pose |= {f"{name}_{j}": v for j, v in joints.items()}
        pose["left_shoulder_pitch"] += arm
        pose["right_shoulder_pitch"] -= arm
        pose["left_shoulder_roll"] += k * g.arms_out
        pose["right_shoulder_roll"] -= k * g.arms_out
        return pose


# The everyday walks. One count is a left and a right step, as in the original moves: about 4 cm, or 13 degrees.
MOVES = {
    "walk_forward": lambda count: Walk(forward=50, seconds=count * WALK.period),
    "walk_backward": lambda count: Walk(forward=-32, seconds=count * WALK.period),
    "step_left": lambda count: Walk(side=25, seconds=count * WALK.period),
    "step_right": lambda count: Walk(side=-25, seconds=count * WALK.period),
    "step_in_place": lambda count: Walk(seconds=count * WALK.period),
    "turn_left": lambda count: Walk(heading=15 * count),
    "turn_right": lambda count: Walk(heading=-15 * count),
}


def stand() -> dict[str, float]:
    """The pose every walk starts and ends in."""
    return Walk().pose()
