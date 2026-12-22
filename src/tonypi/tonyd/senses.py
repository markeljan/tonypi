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

from tonypi.hal.proto import BusCmd

log = logging.getLogger(__name__)

IDS = tuple(range(1, 17))
# Heading: the gyro's turn about the vertical (`up`), + = left. Checked 2026-10-29 against the camera's shift: within
# about 1 degree. The bias is learned while nothing plays and the gyro is still; integration runs the rest of the time
# (a step keeps rotating after its keyframes end).
GYRO_BIAS0 = (-1.05, 0.14, -0.37)  # measured 2026-10-28; refined live
# Tilt = gravity direction from a complementary filter: the gyro carries it through fast moves (arm swings shake the
# torso and spike the accelerometer), the accelerometer pulls it back with time constant ~1 / (100 Hz * TILT_K).
TILT_K, TILT_K_JOLT = 0.01, 0.002  # per sample (tau ~1 s); JOLT when |accel| is far from 1 g (impacts, swings)
PENDULUM = 7.0  # 1/s = sqrt(g / height of his centre of mass)
STILL_DPS = 6.0  # every gyro axis below this = not moving
SWEEP_S = 0.2  # a round of position reads this often while nothing moves
READ_TIMEOUT_S = 0.025  # an answer takes 3 ms, plus 14 ms when a move for all 16 servos is on the bus before it
MISSES = 3  # answers missed in a row before a servo counts as silent


class Senses:
    def __init__(self, board) -> None:
        self.board = board
        self.up: list[float] | None = None  # unit vector, board axes; upright = (-1, 0, 0)
        self.t: float | None = None  # monotonic time of the last IMU sample
        self.acc = (0.0, 0.0, 0.0)  # g
        self.gyro = (0.0, 0.0, 0.0)  # deg/s, bias removed
        self.ahead = 0.0  # where the lean is going, degrees
        self.tilt_rate = 0.0  # deg/s, + = tipping over further
        self.heading = 0.0  # degrees since start, + = left; drifts slowly, use differences
        self.rot = [0.0, 0.0, 0.0]  # the same integral on all three gyro axes (gait analysis)
        self.bias = list(GYRO_BIAS0)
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
        self._misses = dict.fromkeys(IDS, 0)
        self._silent: dict[int, float] = {}  # servos that do not answer -> when to ask again
        self._running = False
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
        dt = None if prev is None else sample.t - prev
        self.acc = sample.accel
        g, bias = sample.gyro, self.bias
        self._fuse(sample.accel, g, dt)
        if not self.moving and all(abs(g[i] - bias[i]) < 2.0 for i in range(3)):
            for i in range(3):  # still: what the gyro says now is bias
                bias[i] += 0.01 * (g[i] - bias[i])
        elif dt is not None and 0 < dt < 0.1:
            for i in range(3):
                self.rot[i] += (g[i] - bias[i]) * dt
            if self.up is not None:  # around the vertical, however he leans
                self.heading += sum(u * (g[i] - bias[i]) for i, u in enumerate(self.up)) * dt
        self.gyro = (g[0] - bias[0], g[1] - bias[1], g[2] - bias[2])
        if max(abs(x) for x in self.gyro) > STILL_DPS:
            self.still_since = sample.t
        tilt, raw = self.tilt, self.tilt_raw
        if tilt is not None and (self.peak is None or tilt > self.peak):
            self.peak = tilt
        if raw is not None and (self.peak_raw is None or raw > self.peak_raw):
            self.peak_raw = raw
        self.past.append((sample.t, self.up, self.heading))
        for fn in self.on_sample:
            fn()

    def _fuse(self, a, gyro, dt: float | None) -> None:
        n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
        if n < 0.2:
            return
        v = self.up
        if v is None or dt is None or not 0 < dt < 0.1:
            self.up = [x / n for x in a]
            self.tilt_rate, self.ahead = 0.0, self.tilt or 0.0
            return
        w = [math.radians(gyro[i] - self.bias[i]) for i in range(3)]
        # a world-fixed vector seen from the rotating body: dv/dt = -w x v
        d = (w[2] * v[1] - w[1] * v[2], w[0] * v[2] - w[2] * v[0], w[1] * v[0] - w[0] * v[1])
        k = TILT_K if abs(n - 1.0) < 0.15 else TILT_K_JOLT
        mix = [(1 - k) * (v[i] + d[i] * dt) + k * a[i] / n for i in range(3)]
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
