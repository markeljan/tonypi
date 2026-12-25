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
    rock: float = 0.5  # periods it does so with both feet on the floor, before the first step and after the last
    dwell: float = 1.0  # above 1 the body waits over the standing foot
    lift: float = 12.0  # foot clearance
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


# Tuned in the simulated worlds of lab/worlds.py, on carpets in which his feet sink and twist, with the balance sensor
# he really has (docs/MOVES.md). There the ankles do the balancing, and most of it against how fast he tips (pitch_d).
# More than this held him even better, but not if his servos answered 25 ms later than we think.
# When he falls, he nearly always falls on his back in the first steps, on the real carpet too, where his cables pull at
# his back. So he sways twice before he lifts a foot (rock), keeps his weight further forward over his feet (ahead) and
# is quick to correct how he leans (level_rate). In worlds twice as uncertain as ours that halves his falls.
# Forward, back, sideways and curves ...
WALK = Gait(period=0.97, height=198.5, out=50.0, ahead=15.7, lean=0.6, lean_speed=2.2, sway=20.2, sway_lead=0.023,
            rock=1.25, dwell=1.73, lift=13.0, swing=0.255, push=1.0, hip_out=1.55, ankle_out=-0.15, arms=12.0,
            turn_wide=3.0, roll_p=0.03, roll_d=0.011, pitch_p=0.026, pitch_d=0.04, ankle_share=2.4, upright=0.5,
            max_turn=8.0, slip=0.86, back_slip=0.84, side_slip=0.84, turn_slip=0.2, creep=0.0, side_wide=8.0, level=0.7,
            level_share=1.0, level_rate=0.6, level_at=0.9, side_level=3.0)
# ... and turning on the spot. A carpet takes back a part of every step: his feet only twist in the pile, and as soon as
# one of them comes up, the other springs back and turns him the wrong way. What they slide beyond that stays. So he
# takes quick steps and lets his feet slide far. With slow steps that only twisted his feet he hardly got on.
SPIN = Gait(period=0.72, height=187.3, out=50.6, ahead=16.5, lean=1.3, lean_speed=5.3, sway=18.8, sway_lead=0.073,
            rock=1.26, dwell=1.54, lift=12.5, swing=0.27, push=1.2, hip_out=0.35, ankle_out=-0.25, arms=12.0,
            turn_wide=8.6, roll_p=0.053, roll_d=0.032, pitch_p=0.0, pitch_d=0.033, ankle_share=2.7, upright=0.5,
            max_turn=11.0, slip=0.83, back_slip=0.87, side_slip=0.55, turn_slip=0.24, creep=3.0, side_wide=3.0,
            level=0.7, level_share=1.0, level_rate=0.43, level_at=0.67, side_level=3.15)
# Both feet flat, his weight over the middle of the soles. His hips are 7 mm further back than in Hiwonder's stand,
# because his joints give way forward under load: like this the moves that begin here forgive 14 mm to either side. The
# stand before was made for the weight in the CAD (body_model.FRONT_MM), with the hips 2.5 cm further forward: from
# there he fell on his face in five of six turns.
STAND = Gait(height=213.0, ahead=12.5, out=50.0, lean=0.0)

STAND_ARMS = {"left_shoulder_pitch": 4.0, "right_shoulder_pitch": 4.0, "left_shoulder_roll": 10.0,
              "right_shoulder_roll": -10.0, "left_elbow": -8.0, "right_elbow": 8.0}
HEADING_GAIN = 2.4  # degrees/s per degree off course, on the spot: slow steps would only twist his feet in the pile
# While he walks he only holds his direction. His feet twist in the carpet and turn him 10 degrees to and fro with every
# step, so the mean of a whole cycle counts. When he answered every twist at once, his feet slid apart in the middle of
# walking, and that threw him (2026-12-24, 4:20 pm).
STRAIGHT_GAIN, STRAIGHT_DPS = 1.2, 6.0
HEADING_OK = 4.0  # end a turn on the spot this close: the last step still turns him
STUCK_DEG, STUCK_S = 8.0, 4.0  # or when he has not come this much closer in this time: a slippery floor, a weak battery
LEVEL_MAX, SIDE_MAX, SIDE_S, ANKLE_MAX = 7.0, 12.0, 2.0, 36.0  # degrees, mm, seconds, degrees
STILL_DPS, STILL_S, SETTLE_S = 12.0, 0.15, 0.8  # he feels how he leans once he stood still this long; at most 0.8 s
TURN_AGAIN, TURN_TRIES = 7.0, 3  # so many degrees off at the end are worth 3 s of stepping again, and so often


def _smooth(x: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, x)))


def _clip(x: float, limit: float) -> float:
    return max(-limit, min(limit, x))


class Walk:
    """`heading` (degrees from where he faces at the start, + = left) is held against drift; None: `turn` is a plain
    turning speed. `seconds` ends the walk by itself. A turn on the spot ends when he stands and faces the heading, when
    he does not get on, or after `TURN_TRIES` corrections."""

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
        self._last, self._faced = None, []  # his heading before, and `turned` over the last cycle
        self.now, self.time = [0.0, 0.0, 0.0], 0.0
        self.ending = self.done = self._arrived = False
        self._tries, self._rest = TURN_TRIES, 0.0
        self._closest: tuple[float, float] | None = None  # degrees still to turn when he last got on, and when that was
        self.roll = self.pitch = self.droll = self.dpitch = 0.0
        self.off_level = self.off_side = 0.0  # degrees the ankles have to make up for, mm the body
        self._settling, self._still, self._lean, self._side = SETTLE_S, 0.0, 0.0, 0.0
        self._rock()

    def _rock(self) -> None:
        """He shifts his weight from side to side until it swings over the foot that stands first. Without that it is
        still 5 cm beside this foot when the other one comes up: so he fell on his first walk over the real carpet."""
        self.spin = self._spins()  # 0 the walk's numbers .. 1 the ones for turning on the spot
        self.first = self._first()  # the phase of the first step, and later of the last one
        self.phase, self.last = self.first - self.gait.rock, math.inf
        self.size = 0.0  # 0 standing .. 1 the whole gait

    def _first(self) -> float:
        """The phase he begins with. Everything begins with the right foot, but a turn to the left on the spot with the
        left one: so it mirrors a turn to the right. Begun with the outer foot, a turn carries him back."""
        return 0.5 if self._spins() and self._turn() > 0 else 0.0

    def _turn(self) -> float:
        """How fast he wants to turn, degrees/s."""
        if self.heading is None:
            return self.want[2]
        if self._on_the_spot():
            return _clip(HEADING_GAIN * self._off(), self.spinning.max_turn)
        faced = sum(self._faced) / len(self._faced) if self._faced else 0.0
        return _clip(STRAIGHT_GAIN * (self.heading - faced), STRAIGHT_DPS)

    def _on_the_spot(self) -> bool:
        """He turns until he faces `heading`. In everything else he only holds it."""
        return self.heading is not None and self.seconds is None and not (self.want[0] or self.want[1])

    # ---- steering ---------------------------------------------------------------------------------------------------

    def steer(self, forward: float | None = None, side: float | None = None, turn: float | None = None,
              heading: float | None = None) -> None:
        """New speeds (mm/s, degrees/s) from the next frame on; what is left out stays."""
        if turn is not None:
            self.heading = None
        if heading is not None:
            self.heading, self._closest = float(heading), None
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
        return self.walking.mix(self.spinning, self.spin)

    def _spins(self) -> float:
        if self.heading is not None and not self._on_the_spot():
            return 0.0
        forward, side, turn = (abs(n) / limit for n, limit in zip((*self.want[:2], self._turn()), self._limits()))
        return min(1.0, 2 * turn) * max(0.0, 1 - 3 * (forward + side))

    @property
    def steps(self) -> bool:
        """He lifts his feet. Before and after that he rocks."""
        return self.first <= self.phase < self.last

    # ---- controller -------------------------------------------------------------------------------------------------

    def start(self, state=None) -> dict[str, float]:
        self._begin()
        self._feel(state)
        return self.pose()

    def step(self, state, dt: float) -> dict[str, float]:
        """The pose to be in `dt` seconds from now."""
        self._feel(state)
        if self.turned is not None:
            self._faced = [*self._faced, self.turned][-round(self.gait.period / dt):]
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
        g, rate = self.gait, 2 * dt / self.gait.period  # full speed after half a step
        if self.seconds is not None and self.phase - self.first >= self.seconds / g.period:
            self.ending = True
        if self.ending and self.last == math.inf:  # one more step to put the feet side by side
            self.last = max(self.first, math.ceil(2 * self.phase + 0.8) / 2) if self.steps else self.first
        want = (self.want[0] - g.creep, *self.want[1:]) if self.steps and not self.ending else (0.0, 0.0, 0.0)
        self.now = [n + _clip(w - n, m * rate) for n, w, m in zip(self.now, want, self._limits())]
        if not self.ending:
            self.spin += _clip(self._spins() - self.spin, rate)
        self.phase += dt / g.period
        self.size = _clip(1 + min(self.phase - self.first, self.last - self.phase) / max(0.01, g.rock), 1.0)
        self.done = self.phase >= self.last + g.rock - 1e-6
        if self.done:
            self.size = 0.0
            if self._arrived and self._tries and abs(self._off()) > TURN_AGAIN:
                self.ending = self.done = self._arrived = False  # stand still for a moment and turn the rest of the way
                self._tries, self._rest, self._closest = self._tries - 1, 0.4, None
                self._rock()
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
        self.want[2] = self._turn() if self.turned is not None else 0.0
        if self.ending or not self._on_the_spot():
            return
        if self.turned is None or (off := abs(self._off())) < HEADING_OK:
            self.ending = self._arrived = True
        elif self._closest is None or off <= self._closest[0] - min(STUCK_DEG, self._closest[0] / 2):
            self._closest = off, self.time
        elif self.time > self._closest[1] + STUCK_S:
            self.finish()

    def _feel(self, state) -> None:
        self._felt = (got := felt(state)) is not None
        self.pitch, self.roll, self.dpitch, self.droll = got or (self.walking.upright, 0.0, 0.0, 0.0)
        heading = state.get("heading") if isinstance(state, dict) else getattr(state, "heading", None)
        if heading is not None:
            step = 0.0 if self._last is None else (heading - self._last + 180) % 360 - 180
            self.turned, self._last = (self.turned or 0.0) + step, heading

    def pose(self) -> dict[str, float]:
        g, k, p = self.gait, self.size, self.phase % 1.0
        stance = STAND.mix(g, k)
        height, out_mm, ahead, lean = stance.height, stance.out, stance.ahead, stance.lean
        wave = _clip(g.dwell * math.sin(2 * math.pi * (p + g.sway_lead)), 1.0)  # + = over the left foot
        body = k * (g.sway * wave - self.off_side - _clip(g.roll_p * self.roll + g.roll_d * self.droll, 15.0))
        fix = k * _clip(g.pitch_p * (self.pitch - g.upright) + g.pitch_d * self.dpitch, 12.0)
        lean += k * g.lean_speed * self.now[0] / 100
        stand, both = 1 - g.swing, max(0.02, 0.5 - g.swing)  # share of the period on the floor; on both feet, twice
        travel = stand * g.period
        forward, turn = self.now[0], _clip(self.now[2], g.max_turn)
        ahead_mm = forward * travel / (g.slip if forward > 0 else g.back_slip)
        side_mm = self.now[1] * travel / g.side_slip
        out_mm += k * (g.turn_wide * abs(turn) / g.max_turn + g.side_wide * abs(self.now[1]) / g.max_side)
        slide = math.radians(turn * g.period / 2) * out_mm / g.turn_slip
        arm = g.arms * k * math.sin(2 * math.pi * p) * (1 if self.want[0] >= 0 else -1)
        pose = dict(STAND_ARMS)
        for side, name, shift in ((1, "left", 0.0), (-1, "right", 0.5)):
            q = (p + shift + stand / 2 - 0.25) % 1.0  # 0..stand on the floor, then in the air; left mid stance at 1/4
            if q < stand:
                s, up_mm, press = 0.5 - q / stand, 0.0, math.sin(math.pi * q / stand)
                spin = min(0.0, q / both - 1) + max(0.0, 1 - (stand - q) / both)  # slides only while both feet stand
            else:
                a = (q - stand) / g.swing
                s, up_mm, press = _smooth(a) - 0.5, g.lift * math.sin(math.pi * a) * self.steps, 0.0
                spin = 1 - 2 * _smooth(a)
            joints = leg(side, ahead + s * ahead_mm + side * spin * slide, out_mm + side * (s * side_mm - body),
                         height + k * (g.push * press - up_mm))
            joints["hip_roll"] -= side * k * g.hip_out * press
            joints["ankle_roll"] += side * k * g.ankle_out * press
            joints["hip_pitch"] += fix - lean
            joints["ankle_pitch"] += _clip(fix * g.ankle_share + k * self.off_level, ANKLE_MAX)
            pose |= {f"{name}_{j}": v for j, v in joints.items()}
        pose["left_shoulder_pitch"] += arm
        pose["right_shoulder_pitch"] -= arm
        pose["left_shoulder_roll"] += k * g.arms_out
        pose["right_shoulder_roll"] -= k * g.arms_out
        return pose


# The everyday walks. One count is a left and a right step, as in the original moves: about 5 cm, or 14 degrees.
MOVES = {
    "walk_forward": lambda count: Walk(forward=50, seconds=count * WALK.period),
    "walk_backward": lambda count: Walk(forward=-37, seconds=count * WALK.period),
    "step_left": lambda count: Walk(side=21, seconds=count * WALK.period),
    "step_right": lambda count: Walk(side=-21, seconds=count * WALK.period),
    "step_in_place": lambda count: Walk(seconds=count * WALK.period),
    "turn_left": lambda count: Walk(heading=15 * count),
    "turn_right": lambda count: Walk(heading=-15 * count),
}


def stand() -> dict[str, float]:
    """The pose every walk starts and ends in."""
    return Walk().pose()
