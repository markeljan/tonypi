"""The balance sensor of a simulated Tony: tonyd's own senses (tonyd/senses.py), fed with what his board would send.

So whatever steers by them is tried with everything that is wrong with the real ones: the pitch gyro in steps of 15.6
degrees/s, zero points that nobody knows exactly, a board that sits a little crooked, an accelerometer that also feels
every jolt, and a reading that is old by the time the servos have their answer.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from tonypi.hal.proto import GYRO_STEP
from tonypi.tonyd.senses import GYRO_BIAS0, Senses

IMU_S = 1 / 102
LATE_S = 0.036  # half a sample, the filter, and the 27 ms after which his servos begin with what they are told
CROOKED_DEG = 1.0  # how the board sits, or what its accelerometer adds, forward and sideways
ZERO_DPS = (0.2, GYRO_STEP[1] / 2, 0.2)  # how far off the gyro's zero points may be from what he thinks they are
BOARD = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)  # torso (left, back, up) to IMU axes (down, right, back)


class Feeler(Senses):
    """One simulated Tony's senses. `up`: which way is up in his torso's frame when it begins."""

    def __init__(self, up, rng=None) -> None:
        super().__init__(SimpleNamespace(imu_listeners=[]))
        pitch, roll = (0.0, 0.0) if rng is None else np.radians(rng.normal(0, CROOKED_DEG, 2))
        off = np.zeros(3) if rng is None else rng.uniform(-1, 1, 3) * ZERO_DPS
        self._turn = np.array([[1, roll, pitch], [-roll, 1, 0], [-pitch, 0, 1]]) @ BOARD
        self._zero = np.array(GYRO_BIAS0) + off
        self._now, self.moving, self.acc_z0 = 0.0, True, 0.0
        v = self._turn @ up
        self.up = (v / np.linalg.norm(v)).tolist()

    def read(self, acc, gyro) -> None:
        """The next sample: m/s^2 and radians/s in the torso's frame, as MuJoCo's sensors say it."""
        g = np.degrees(self._turn @ gyro) + self._zero
        self._now += IMU_S
        self.on_imu(SimpleNamespace(t=self._now, accel=tuple((self._turn @ acc / 9.81).tolist()),
                                    gyro=tuple(s * round(v / s) if s else v for v, s in zip(g.tolist(), GYRO_STEP))))
