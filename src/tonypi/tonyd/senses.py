"""What Tony's body feels, always fresh: nobody ever waits for a servo read again.

Two loops keep it up to date:
- every IMU sample (102 Hz, on the board's receive thread): which way is up (gyro + accelerometer fused), tilt, how
  fast he tips, heading, peaks; then whoever registered in `on_sample` (the fall reflex, the feed, touch).
- the servo reader (its own thread): positions all the time, 25 rounds a second while he moves and 5 while he is
  limp, with temperatures and torque flags in between. So a move starts from readings that are already there.

`ahead` is the fall predictor. A standing Tony is an upside-down pendulum about 20 cm high, so where his lean will end
up is lean + speed / 7 per second (the capture point of walking robots). In 618 simulated runs of the factory moves
(2026-12-22) it passed 46 degrees in every fall, 0.16 s before he was at 60 degrees and 0.36 s before "tilted past 40
for 0.3 s" noticed, and in none of the 471 runs in which he stayed on his feet.
"""

from __future__ import annotations

import bisect
import collections
import itertools
import logging
import math
import threading
import time
from pathlib import Path

from tonypi.core.files import keep, kept
from tonypi.hal.proto import ACC_Z0, GYRO_STEP, BusCmd

log = logging.getLogger(__name__)

IDS = tuple(range(1, 17))
GYRO_BIAS0 = (-1.05, 0.14, -0.37)  # zero points measured 2026-10-28; refined live
# Tilt = gravity direction from a complementary filter: the gyro carries it through fast moves (arm swings shake the
# torso and spike the accelerometer), the accelerometer pulls it back with time constant ~1 / (100 Hz * TILT_K).
TILT_K, TILT_K_JOLT, TILT_K_REST = 0.01, 0.002, 0.1  # per sample; JOLT when |accel| is far from 1 g (impacts, swings)
# The gyro's pitch axis comes in steps of 15.6 degrees/s (proto.GYRO_STEP) and its zero point drifts as he warms up, so
# at rest it reads 0 at one time and 15.6 at another. The first filter believed that: in October an upright Tony seemed
# to lean by more than 5 degrees in 12 % of his samples at rest, by 15 at worst. Hence two rules: at rest nothing turns,
# whatever the gyro says; and while he moves his pitch keeps closer to the accelerometer, which also shows the zero
# point (a proportional and an integral gain, strong enough to settle in about a second, damped enough not to swing).
COARSE_K, ZERO_K = 0.02, 0.03  # per sample: degrees, and degrees/s of zero point, per degree off
OFF_MAX, ZERO_MAX = 5.0, 12.0  # degrees off that count at most (jolts); degrees/s
# At rest: for this long no accelerometer axis (g) and no gyro axis (degrees/s) differed from its own slow average.
REST_S, SURE_S, CALM_G, CALM_DPS = 0.15, 2.0, 0.02, 1.5
# Lying flat (no more than FLAT_G on x and y) the accelerometer's z axis shows all of gravity: -1 g on his back, 1 g on
# his face, and an angle of 8 degrees changes that by only 1 %. So what both have in common is its zero point.
FLAT_G, FLAT_S, Z0_MAX = 0.15, SURE_S + 0.5, 0.15
PENDULUM = 7.0  # 1/s = sqrt(g / height of his centre of mass)
# Degrees/s faster than a pendulum that begins to fall by itself: he was pushed. In the simulator (2026-12-24) pushes of 3 to
# 12 N that threw him over gave 17 to 104, falls out of a pose that does not carry him at most 14; the real one, settling
# into his stance on his carpet, 11.
PUSHED_DPS = 16.0
STILL_DPS = 6.0  # every gyro axis below this = not moving
SWEEP_S = 0.2  # a round of position reads this often while nothing moves
READ_TIMEOUT_S = 0.025  # an answer takes 3 ms, plus 14 ms when a move for all 16 servos is on the bus before it
MISSES = 3  # answers missed in a row before a servo counts as silent


class Senses:
    def __init__(self, board, file: Path | None = None) -> None:
        """file: where he keeps what he measured about his own accelerometer."""
        self.board, self.file = board, file
        self.up: list[float] | None = None  # unit vector, board axes; upright = (-1, 0, 0)
        self.t: float | None = None  # monotonic time of the last IMU sample
        self.acc = (0.0, 0.0, 0.0)  # g, zero point removed
        self.acc_z0 = ACC_Z0
        self.flat: dict[str, float] = kept(file, {}) if file else {}  # what z read when he last lay "on_back", "face_down"
        self.gyro = (0.0, 0.0, 0.0)  # deg/s, zero point removed, 0 at rest
        self.gyro_raw = (0.0, 0.0, 0.0)  # as the board sends it
        self.ahead = 0.0  # where the lean is going, degrees
        self.tilt_rate = 0.0  # deg/s, + = tipping over further
        self.heading = 0.0  # degrees since start, + = left; drifts slowly, use differences
        self.rot = [0.0, 0.0, 0.0]  # the same integral on all three gyro axes (gait analysis)
        self.bias = list(GYRO_BIAS0)
        self.step = list(GYRO_STEP)
        self._slow: list[float] | None = None  # slow averages of the accelerometer and the gyro
        self._calm = SURE_S  # seconds without a change
        self._between = [0, 0, 0]  # readings in a row that the coarse axis cannot give
        self.moving = False  # a motion is playing (set by the player)
        self.still_since = 0.0
        self.peak: float | None = None  # highest tilt since reset_peaks (fused; accelerometer alone)
        self.peak_raw: float | None = None
        self.raw: dict[int, int | None] = dict.fromkeys(IDS)  # servo counts
        self.raw_t: dict[int, float] = dict.fromkeys(IDS, 0.0)
        self.temp: dict[int, int | None] = dict.fromkeys(IDS)
        self.temp_t: dict[int, float] = dict.fromkeys(IDS, 0.0)
        self.torque: dict[int, bool | None] = dict.fromkeys(IDS)
        self.torque_t: dict[int, float] = dict.fromkeys(IDS, 0.0)
        self.past: collections.deque = collections.deque(maxlen=400)  # (t, up, heading) of the last 4 s
        self.on_sample: list = []  # fn() after every IMU sample; must be quick
        self.on_round: list = []  # fn(began) when all joints have been read once more; must be quick too
        self._misses = dict.fromkeys(IDS, 0)
        self._silent: dict[int, float] = {}  # servos that do not answer -> when to ask again
        self._running = False
        self._zero_z()
        self._kept = dict(self.flat)
        self._reader = threading.Thread(target=self._read_loop, name="servo-reader", daemon=True)
        board.imu_listeners.append(self.on_imu)

    def start(self) -> None:
        self._running = True
        self._reader.start()

    def close(self) -> None:
        """The board closes next: the servo it is asking right now is the last one."""
        self._running = False
        self._reader.join(1)

    # ---- balance ----------------------------------------------------------------------------------------------------

    def on_imu(self, sample) -> None:
        prev, self.t = self.t, sample.t
        dt = 0.0 if prev is None else sample.t - prev
        dt = dt if 0 < dt < 0.1 else 0.0  # after a gap there is nothing to add up
        x, y, z = sample.accel
        self.acc, self.gyro_raw = (x, y, z - self.acc_z0), sample.gyro
        rest = self._at_rest(dt, sample.accel)
        if rest and not self.moving:
            for i, g in enumerate(sample.gyro):  # what it says now is its zero point, give or take half a step
                near = min(g + self.step[i] / 2, max(g - self.step[i] / 2, self.bias[i]))
                self.bias[i] += 0.01 * (near - self.bias[i])
            if self._calm >= FLAT_S and max(map(abs, self._slow[:2])) < FLAT_G:
                self.flat["face_down" if z > 0 else "on_back"] = self._slow[2]
                self._zero_z()
        self.gyro = (0.0, 0.0, 0.0) if rest else tuple(g - b for g, b in zip(sample.gyro, self.bias))
        self._fuse(dt, rest)
        for i in range(3):
            self.rot[i] += self.gyro[i] * dt
        if self.up is not None:  # around the vertical, + = left; within about 1 degree of what the camera saw
            self.heading += sum(u * g for u, g in zip(self.up, self.gyro)) * dt
        # over the last tenth of a second: one step of the coarse axis says little, and neither does a single jolt
        if not rest and max(abs(g - b) for g, b in zip(self._slow[3:], self.bias)) > STILL_DPS:
            self.still_since = sample.t
        tilt, raw = self.tilt, self.tilt_raw
        if tilt is not None and (self.peak is None or tilt > self.peak):
            self.peak = tilt
        if raw is not None and (self.peak_raw is None or raw > self.peak_raw):
            self.peak_raw = raw
        self.past.append((sample.t, self.up, self.heading))
        for fn in self.on_sample:
            fn()

    def _zero_z(self) -> None:
        if len(self.flat) == 2 and abs(z0 := sum(self.flat.values()) / 2) < Z0_MAX:
            self.acc_z0 = z0

    def _keep(self) -> None:
        """Save what he measured lying down, when it is news."""
        flat = {side: round(z, 3) for side, z in dict(self.flat).items()}
        if self.file is None or all(abs(z - self._kept.get(side, 9.0)) < 0.005 for side, z in flat.items()):
            return
        self._kept = flat
        log.info("accelerometer: lying still z reads %s; its zero point is %.3f g", flat, self.acc_z0)
        try:
            keep(self.file, flat)
        except OSError as e:
            log.warning("cannot save it: %s", e)

    def _at_rest(self, dt: float, acc: tuple) -> bool:
        """Has nothing turned or shaken him for a moment? The gyro alone cannot tell, its zero points drift."""
        for i, step in enumerate(self.step):
            between = step and abs(self.gyro_raw[i] / step - round(self.gyro_raw[i] / step)) > 0.05
            self._between[i] = self._between[i] + 1 if between else 0
            if self._between[i] > 10:  # a board without this fault, not one broken frame
                self.step[i], self.bias[i] = 0.0, GYRO_BIAS0[i]
        now = (*acc, *self.gyro_raw)
        slow = self._slow or now
        limits = [CALM_G] * 3 + [1.5 * step or CALM_DPS for step in self.step]
        calm = all(abs(x - s) < limit for x, s, limit in zip(now, slow, limits))
        self._slow = [s + 0.1 * (x - s) for x, s in zip(now, slow)]
        self._calm = self._calm + dt if calm else 0.0
        half = 1 if (self.tilt or 0) > 60 else 2  # who lies cannot tip over: there a whole step off is nothing yet
        off = max(abs(g - b) - step / half for g, b, step in zip(self.gyro_raw, self.bias, self.step))
        # something turns him slowly and evenly, or a zero point has moved: nobody turns him that evenly for two seconds
        return self._calm >= REST_S and (off < 2.0 or (self._calm >= SURE_S and not self.moving))

    def _fuse(self, dt: float, rest: bool) -> None:
        a, v = self.acc, self.up
        n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
        if n < 0.2:
            return
        a = [x / n for x in a]
        if v is None or not dt:
            self.up = a
            self.tilt_rate, self.ahead = 0.0, self.tilt or 0.0
            return
        w = [math.radians(g) for g in self.gyro]
        # a world-fixed vector seen from the rotating body: dv/dt = -w x v
        d = (w[2] * v[1] - w[1] * v[2], w[0] * v[2] - w[2] * v[0], w[1] * v[0] - w[0] * v[1])
        steady = abs(n - 1.0) < 0.15
        k = TILT_K_REST if rest else TILT_K if steady else TILT_K_JOLT
        mix = [(1 - k) * (v[i] + d[i] * dt) + k * a[i] for i in range(3)]
        if self.step[1] and steady and not rest:
            off = max(-OFF_MAX, min(OFF_MAX, math.degrees(a[0] * v[2] - a[2] * v[0])))  # against the accelerometer
            self.bias[1] = max(-ZERO_MAX, min(ZERO_MAX, self.bias[1] + ZERO_K * off))
            turn = math.radians(COARSE_K * off)
            mix[0] += turn * v[2]
            mix[2] -= turn * v[0]
        m = math.sqrt(sum(x * x for x in mix)) or 1.0
        self.up = v = [x / m for x in mix]
        lean = math.hypot(v[1], v[2])
        self.tilt_rate = math.degrees(d[0] / lean) if lean > 0.02 else 0.0
        if v[0] < 0:
            self.ahead = math.degrees(math.asin(min(1.0, math.hypot(v[1] + d[1] / PENDULUM, v[2] + d[2] / PENDULUM))))
        else:
            self.ahead = self.tilt

    @property
    def tilt(self) -> float | None:
        """Degrees from upright, gyro and accelerometer fused."""
        v = self.up
        return None if v is None else math.degrees(math.acos(max(-1.0, min(1.0, -v[0]))))

    @property
    def tilt_raw(self) -> float | None:
        """The same from the accelerometer alone (spikes during fast moves)."""
        ax, ay, az = self.acc
        n = math.sqrt(ax * ax + ay * ay + az * az)
        return None if not n else math.degrees(math.acos(max(-1.0, min(1.0, -ax / n))))

    def attitude_at(self, t: float) -> tuple[list[float], float] | None:
        """(up, heading) at a moment in the last seconds, to say how the body stood when a picture was taken."""
        past = list(self.past)
        i = bisect.bisect_left(past, t, key=lambda row: row[0])
        near = min(past[max(0, i - 1):i + 1], key=lambda row: abs(row[0] - t), default=None)
        return None if near is None or near[1] is None or abs(near[0] - t) > 0.05 else near[1:]

    def leans(self) -> str:
        """Which way he leans, as he says it."""
        ways = ((abs(self.up[2]), "forward" if self.up[2] > 0 else "backward"),
                (abs(self.up[1]), "to my left" if self.up[1] > 0 else "to my right"))
        return " and ".join(way for much, way in ways if much > 0.4 * max(ways)[0])

    def pushed(self) -> bool:
        """He stood still a second ago and tips over now: did somebody push him? Whoever loses his balance by himself begins
        slowly, PENDULUM times as far as he leans already. A push turns him at once."""
        past = [(self.t - t, up[1], up[2]) for t, up, _ in self.past if up is not None and self.t - t < 2]
        stood, tips = [row[1:] for row in past if row[0] > 1], [row for row in past if row[0] <= 1]
        if len(stood) < 50:  # his senses have only just begun
            return False
        y0, z0 = (sum(axis) / len(stood) for axis in zip(*stood))
        for (t, y, z), (t2, y2, z2) in zip(tips, tips[5:]):  # 50 ms, because one axis of the gyro comes in steps
            speed, lean = math.hypot(y2 - y, z2 - z) / (t - t2), math.hypot((y + y2) / 2 - y0, (z + z2) / 2 - z0)
            if math.degrees(speed - PENDULUM * lean) > PUSHED_DPS:
                return True
        return False

    def imu_age(self) -> float | None:
        return None if self.t is None else time.monotonic() - self.t

    def still_for(self) -> float:
        """Seconds without any rotation."""
        return 0.0 if self.t is None else self.t - self.still_since

    def reset_peaks(self) -> None:
        self.peak = self.peak_raw = None

    # ---- servos -----------------------------------------------------------------------------------------------------

    def _ask(self, sid: int, cmd: BusCmd, retries: int = 0, timeout: float = READ_TIMEOUT_S):
        value = self.board.bus_read(sid, cmd, timeout=timeout, retries=retries)
        now = time.monotonic()
        if value is None:
            self._misses[sid] += 1
            if self._misses[sid] >= MISSES:
                self._silent[sid] = now + 1.0
            return None
        self._misses[sid] = 0
        self._silent.pop(sid, None)
        if cmd == BusCmd.READ_POSITION:
            self.raw[sid], self.raw_t[sid] = value, now
        elif cmd == BusCmd.READ_TEMP:
            self.temp[sid], self.temp_t[sid] = value, now
        elif cmd == BusCmd.READ_TORQUE:
            self.torque[sid], self.torque_t[sid] = value == 1, now
        return value

    def _read_loop(self) -> None:
        both = [(i, c) for i in IDS for c in (BusCmd.READ_TEMP, BusCmd.READ_TORQUE)]
        for sid, cmd in [(i, BusCmd.READ_POSITION) for i in IDS] + both:  # everything once, at full speed
            if self._running and self._silent.get(sid, 0.0) <= time.monotonic():
                self._ask(sid, cmd)
        extra = itertools.cycle(both)
        while self._running:
            started = time.monotonic()
            for n, sid in enumerate(IDS):
                if self._silent.get(sid, 0.0) <= time.monotonic():
                    self._ask(sid, BusCmd.READ_POSITION)
                if n % 5 == 4:  # three other reads per round: every temperature within 0.5 s (moving) or 2.5 s (limp)
                    self._ask(*next(extra))
                if not self._running:
                    return
            try:
                for fn in self.on_round:
                    fn(started)
            except Exception:  # whatever they make of it, he goes on feeling his joints
                log.exception("after a round")
            self._keep()
            rest = started + SWEEP_S - time.monotonic()
            while rest > 0 and not self.moving and self._running:
                time.sleep(min(rest, 0.02))
                rest = started + SWEEP_S - time.monotonic()

    def _fresh(self, values: dict, times: dict, cmd: BusCmd, ids, max_age: float) -> dict:
        now = time.monotonic()
        for i in ids:
            if values[i] is None or now - times[i] > max_age:  # the reader is behind (or not running): ask now
                if self._ask(i, cmd, retries=2, timeout=0.05) is None:
                    values[i] = None
        return {i: values[i] for i in ids}

    def positions(self, ids=IDS, max_age: float = 0.5) -> dict[int, int | None]:
        return self._fresh(self.raw, self.raw_t, BusCmd.READ_POSITION, ids, max_age)

    def temps(self, ids=IDS, max_age: float = 5.0) -> dict[int, int | None]:
        return self._fresh(self.temp, self.temp_t, BusCmd.READ_TEMP, ids, max_age)

    def torques(self, ids=IDS, max_age: float = 5.0) -> dict[int, bool | None]:
        return self._fresh(self.torque, self.torque_t, BusCmd.READ_TORQUE, ids, max_age)
