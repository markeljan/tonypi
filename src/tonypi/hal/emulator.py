"""A stand-in for Tony's controller board: its real serial protocol on a pseudo-terminal, with servos that take time.

    tonyd --sim                               the body daemon on a simulated Tony (MuJoCo, real time)
    python -m tonypi.hal.emulator [--start standing|on_back|face_down] [--world friction=0.6 lean=2] [--puppet]
                                              prints the device to open, runs until stdin closes
    with Emulator(Puppet()) as e: Board(e.device)     in tests: same protocol and timing, no physics

What it copies from the hardware: 1 Mbaud frames, one half-duplex servo bus behind the board (2-3 ms per read, 0.9 ms
per servo in a move), servos that take 19 ms to begin and go from where they are to the target at constant speed in the
given time, STOP, torque off, an IMU sample every 9.8 ms (zero points that are off, and the gyro's pitch axis in steps)
and a battery report every 100 ms.

Events it listens to (core.bus), so a test or a brain can do to the simulated Tony what a person does to the real one:
    sim.push   {"n": 8, "deg": 90, "ms": 150}        a shove at the chest; deg 0 = from behind, 90 = to his left
    sim.place  {"start": "on_back"}                  put him down again: standing, on_back, face_down, on_side
It publishes `sim.truth` twice a second: where he really is, which the real robot cannot know.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import json
import logging
import math
import os
import pty
import select
import struct
import sys
import threading
import time
import tty

from tonypi import config

from . import proto
from .proto import ACC_Z0, GYRO_STEP, BusCmd, Func, PwmCmd

log = logging.getLogger(__name__)

UART_S = 10 / 1_000_000  # per byte between the Pi and the board
READ_S = 0.0018  # one servo read on the bus; with the way there and back 2-2.8 ms, as measured on Tony 2026-10-28
MOVE_S, SHORT_S = 0.00087, 0.00052  # a move (10 bytes) and any other command (6 bytes) on the 115200 baud servo bus
IMU_S, BATTERY_S = 1 / 102, 0.1
BEGINS_S = 0.019  # a servo takes so long to set out: on Tony all 16 did 27 ms after their goals were sent
MAX_SPEED = 1250.0  # counts/s (300 deg/s)
IDS = range(1, 17)


class Servos:
    """The 16 bus servos' own controllers, in counts. Until a command has come through on their bus, a servo carries on
    with the one before."""

    def __init__(self, pos: dict[int, float]) -> None:
        self.coming: collections.deque = collections.deque()  # (when, servo, goal or None, ms, torque or None)
        self.begin = dict(pos)
        self.goal = dict(pos)
        self.t0 = dict.fromkeys(pos, 0.0)
        self.dur = dict.fromkeys(pos, 0.0)
        self.on = dict.fromkeys(pos, False)

    def setpoint(self, sid: int, t: float) -> float:
        dur = self.dur[sid]
        f = 1.0 if dur <= 0 else min(1.0, max(0.0, (t - self.t0[sid]) / dur))
        return self.begin[sid] + (self.goal[sid] - self.begin[sid]) * f

    def tell(self, at: float, sid: int, goal: int | None = None, ms: int = 0, on: bool | None = None) -> None:
        """What servo sid begins with at that time. Without a goal it stays where it is then, and nothing that it was told
        before counts any more."""
        while goal is None and (late := next((c for c in self.coming if c[1] == sid and c[0] > at), None)):
            self.coming.remove(late)
        bisect.insort(self.coming, (at, sid, goal, ms, on), key=lambda c: c[0])

    def hear(self, t: float, pos: dict[int, float]) -> None:
        """Take in what has arrived by now. A timed move starts from where the joint is at that moment."""
        while self.coming and self.coming[0][0] <= t:
            at, sid, goal, ms, on = self.coming.popleft()
            self.begin[sid], self.goal[sid] = pos[sid], pos[sid] if goal is None else goal
            self.t0[sid], self.dur[sid] = at, ms / 1000
            if on is not None:
                self.on[sid] = on


class Puppet:
    """No physics: joints go where they are told, and he stands still unless `tip` lays him over."""

    def __init__(self, stand: dict[int, int] | None = None) -> None:
        self.pos = {i: float((stand or {}).get(i, 500)) for i in IDS}
        self.servos = Servos(self.pos)
        self.temps = dict.fromkeys(IDS, 35.0)
        self._t = time.monotonic()
        self._tip: tuple[float, float, float, float] | None = None  # (start, seconds, from, to); + = onto his back
        self.tilt = 0.0
        self.hit = 1.0  # g felt for a moment when a tip ends (1 = laid down gently)
        self._hit_until = 0.0

    def advance(self, t: float) -> None:
        for at in [c[0] for c in self.servos.coming if c[0] < t] + [t]:
            dt, self._t = max(0.0, at - self._t), max(at, self._t)
            for i in IDS:
                if self.servos.on[i]:
                    step = self.servos.setpoint(i, self._t) - self.pos[i]
                    self.pos[i] += max(-MAX_SPEED * dt, min(MAX_SPEED * dt, step))
            self.servos.hear(self._t, self.pos)

    def tip(self, deg: float, seconds: float = 0.6) -> None:
        """Go over to `deg` like a falling stick, slow at first (0 = back on his feet)."""
        self._tip = (time.monotonic(), seconds, self.tilt, deg)

    def imu(self, t: float) -> tuple[list[float], list[float]]:
        """accel (g), gyro (deg/s) in board axes: -X up, +Z toward his back, +Y toward his right."""
        rate = 0.0
        if self._tip is not None:
            t0, seconds, start, deg = self._tip
            f = (t - t0) / seconds
            if 0 <= f < 1:
                self.tilt, rate = start + (deg - start) * f ** 3, 3 * (deg - start) * f * f / seconds
            elif f >= 1:
                self.tilt, self._tip, self._hit_until = deg, None, t + 0.03
        a, g = math.radians(self.tilt), self.hit if t < self._hit_until else 1.0
        return [-g * math.cos(a), 0.0, -g * math.sin(a)], [0.0, rate, 0.0]

    def truth(self) -> dict:
        return {"tilt_deg": round(self.tilt, 1)}


class Physical:
    """Tony in MuJoCo, stepped in real time by the emulator's clock. `cal` is this robot's true calibration, `world` what
    else is not as he expects it: his floor and his servos, by the names in lab/worlds.FIELDS."""

    STARTS = ("standing", "on_back", "face_down", "on_side")

    def __init__(self, start: str = "standing", cal=None, world: dict[str, float] | None = None) -> None:
        import numpy as np

        from tonypi.lab.calibration import Calibration
        from tonypi.lab.physics import LYING, SIDS, Physics
        from tonypi.lab.sim import model_path
        from tonypi.lab.worlds import FIELDS, variant

        if unknown := set(world or {}) - set(FIELDS):
            raise ValueError(f"a world has {', '.join(FIELDS)}, not {', '.join(sorted(unknown))}")
        true = variant(({k: typical for k, (typical, _) in FIELDS.items()} | (world or {})).values())
        self.np, self.sids, self.lying = np, SIDS, LYING
        self.cal = cal or Calibration()
        self.p = Physics(model_path(), threads=1)
        self.model = self._powered = self.p.variant(true)
        self._off: list[int] = []
        self.d = self.p.mj.MjData(self.model)
        self.sign = np.array([self.cal.joint(s)["sign"] for s in SIDS], float)
        self.per_rad = np.array([self.cal.joint(s)["counts_per_rad"] for s in SIDS], float)
        self.zero = np.array([self.cal.joint(s)["zero"] for s in SIDS], float)
        self.zero -= self.sign * self.per_rad * np.radians(true.offsets)
        self.temps = dict.fromkeys(IDS, 32.0)
        self._t = time.monotonic()
        self._push: tuple[float, list[float]] | None = None
        self.servos = Servos(dict.fromkeys(IDS, 500.0))
        self.place(start)

    def place(self, start: str) -> None:
        """Put him down in his home pose: servos that were on keep holding it, limp ones stay limp."""
        self.p.place(self.d, self.np.zeros(16), self.lying.get(start), self.model)
        self.servos.coming.clear()
        for i in IDS:
            self.servos.tell(self._t, i)
        self.servos.hear(self._t, self.pos)

    def push(self, n: float = 8.0, deg: float = 0.0, ms: float = 150) -> None:
        a = math.radians(deg + self.truth()["yaw_deg"])
        self._push = (time.monotonic() + ms / 1000, [n * math.sin(a), -n * math.cos(a), 0.0])  # at 0 he faces -y, left = +x

    @property
    def pos(self) -> dict[int, float]:
        return dict(zip(self.sids, self.zero + self.sign * self.d.qpos[self.p.qadr] * self.per_rad))

    def advance(self, t: float) -> None:
        mj, d, dt = self.p.mj, self.d, self.p.dt
        if t - self._t > 0.25:  # the process slept: do not try to catch up
            self._t = t - dt
        while self._t + dt <= t:
            self._t += dt
            if self.servos.coming and self.servos.coming[0][0] <= self._t:
                self.servos.hear(self._t, self.pos)
            if (off := [k for k, s in enumerate(self.sids) if not self.servos.on[s]]) != self._off:
                self._off, self.model = off, self.p.limp(self._powered, off)
            goals = self.np.array([self.servos.setpoint(s, self._t) for s in self.sids])
            d.ctrl[self.p.act] = (goals - self.zero) / (self.sign * self.per_rad)
            d.xfrc_applied[self.p.torso, :3] = 0
            if self._push is not None:
                until, force = self._push
                if self._t < until:
                    d.xfrc_applied[self.p.torso, :3] = force
                    r = d.xpos[self.p.torso] + [0, 0, 0.28] - d.xipos[self.p.torso]
                    d.xfrc_applied[self.p.torso, 3:] = self.np.cross(r, force)
                else:
                    self._push = None
                    d.xfrc_applied[self.p.torso] = 0
            mj.mj_step(self.model, d)
            load = self.np.abs(d.actuator_force[self.p.act]) / self.p.torque_limit
            for k, s in enumerate(self.sids):  # warms with load squared, cools toward the room
                self.temps[s] += dt * (0.05 * load[k] ** 2 - (self.temps[s] - 30) / 600)

    def imu(self, t: float) -> tuple[list[float], list[float]]:
        s, d = self.p.sensor, self.d
        # torso frame (he faces -y, +x = his left, +z up) -> board axes (-X up, +Y his right, +Z his back)
        board = lambda v: [-v[2], -v[0], v[1]]
        acc = d.sensordata[s["acc"]] / 9.81
        return board(acc), [math.degrees(x) for x in board(d.sensordata[s["gyro"]])]

    def truth(self) -> dict:
        x, y, z = (float(v) for v in self.d.subtree_com[self.p.torso])
        w, i, j, k = (float(v) for v in self.d.qpos[3:7])
        yaw = math.degrees(math.atan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k)))
        return {"forward_m": round(-y, 3), "left_m": round(x, 3), "height_m": round(z, 3), "yaw_deg": round(yaw, 1),
                "tilt_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, float(self.d.xmat[self.p.torso, 8]))))), 1)}


class Emulator:
    """One thread plays the board. `log` keeps what reached the servos and when (monotonic), for latency tests."""

    def __init__(self, body, battery_mv: int = 11_800, eeprom: dict[int, dict] | None = None, events: bool = False) -> None:
        self.body, self.battery_mv = body, battery_mv
        self.eeprom = {i: {"offset": 0, "limits": [0, 1000], **(eeprom or {}).get(i, {})} for i in IDS}
        self.mute: set[int] = set()  # servos that do not answer
        self.gyro_zero = [-1.05, 2.8, -0.37]  # what it says at rest, degrees/s; Tony's drift by several as he warms up
        self.acc_z0 = ACC_Z0  # g
        self.head = {1: 1500, 2: 1500}
        self.log: collections.deque[tuple[float, str, object]] = collections.deque(maxlen=20_000)
        self._fd, self._slave = pty.openpty()
        tty.setraw(self._slave)
        os.set_blocking(self._fd, False)
        self.device = os.ttyname(self._slave)
        self._decoder = proto.Decoder()
        self._bus: collections.deque[tuple[float, bytes]] = collections.deque()  # (arrived, payload)
        self._bus_free = 0.0
        self._replies: list[tuple[float, bytes]] = []
        self._events = events
        self._todo: collections.deque = collections.deque()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="emulator", daemon=True)
        self._thread.start()

    def __enter__(self) -> Emulator:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._running = False
        self._thread.join(2)
        os.close(self._fd)
        os.close(self._slave)

    # ---- the board's side of the wire -------------------------------------------------------------------------------

    def _write(self, func: int, payload: bytes) -> None:
        try:
            os.write(self._fd, proto.encode(func, payload))
        except BlockingIOError:
            pass  # nobody reads: the real UART would lose it too

    def _loop(self) -> None:
        if self._events:
            from tonypi.core import bus

            bus.subscribe("sim.push", "sim.place", on_event=self._todo.append)
        next_imu = next_battery = next_truth = time.monotonic()
        while self._running:
            now = time.monotonic()
            due = min([next_imu, next_battery] + [t for t, _ in self._replies[:1]]
                      + ([max(self._bus_free, self._bus[0][0])] if self._bus else []))
            if due > now:
                select.select([self._fd], [], [], due - now)
                now = time.monotonic()
            self._receive(now)
            self.body.advance(now)
            while self._bus and max(self._bus_free, self._bus[0][0]) <= now:
                self._servo_bus(*self._bus.popleft(), now)
            while self._replies and self._replies[0][0] <= now:
                self._write(Func.BUS_SERVO, self._replies.pop(0)[1])
            if now >= next_imu:
                next_imu = max(next_imu + IMU_S, now - IMU_S)
                self._write(Func.IMU, struct.pack("<6f", *self._imu(now)))
            if now >= next_battery:
                next_battery = now + BATTERY_S
                self._write(Func.SYS, struct.pack("<BH", 4, self.battery_mv))
            if self._events:
                while self._todo:
                    self._do(self._todo.popleft())
                if now >= next_truth:
                    from tonypi.core import bus

                    next_truth = now + 0.5
                    bus.publish("sim.truth", self.body.truth(), src="emulator")

    def _imu(self, now: float) -> list[float]:
        (x, y, z), gyro = self.body.imu(now)
        read = [g + zero for g, zero in zip(gyro, self.gyro_zero)]
        return [x, y, z + self.acc_z0, *(step * round(g / step) if step else g for g, step in zip(read, GYRO_STEP))]

    def _do(self, ev) -> None:
        try:
            if ev.topic == "sim.push":
                self.body.push(**ev.data)
            else:
                self.body.place(**ev.data)
        except (TypeError, KeyError, AttributeError) as e:
            log.warning("%s %s: %s", ev.topic, ev.data, e)

    def _receive(self, now: float) -> None:
        try:
            data = os.read(self._fd, 4096)
        except (BlockingIOError, OSError):
            return
        for func, payload in self._decoder.feed(data):
            at = now + (len(payload) + 5) * UART_S
            if func == Func.BUS_SERVO:
                self._bus.append((at, payload))
            elif func == Func.PWM_SERVO:
                self._pwm(at, payload)

    def _pwm(self, at: float, p: bytes) -> None:
        if p[0] == PwmCmd.MOVE:
            pulses = {p[4 + 3 * k]: struct.unpack_from("<H", p, 5 + 3 * k)[0] for k in range(p[3])}
            self.head.update(pulses)
            self.log.append((at, "head", pulses))
        elif p[0] == PwmCmd.READ_POSITION:
            self._write(Func.PWM_SERVO, struct.pack("<BBH", p[1], p[0], self.head.get(p[1], 1500)))

    def _servo_bus(self, arrived: float, p: bytes, now: float) -> None:
        """One command on the servo bus. It is busy as long as the bytes take, so commands queue up like on Tony."""
        t, cmd, servos = max(arrived, self._bus_free), p[0], self.body.servos
        if cmd == BusCmd.MOVE:
            ms, n = p[1] | p[2] << 8, p[3]
            for k in range(n):
                sid, goal = struct.unpack_from("<BH", p, 4 + 3 * k)
                if sid in servos.goal:
                    servos.tell(t + (k + 1) * MOVE_S + BEGINS_S, sid, goal, ms, on=True)
                    self.log.append((t + (k + 1) * MOVE_S, "move", (sid, goal, ms)))
            self._bus_free = t + n * MOVE_S
        elif cmd == BusCmd.STOP:
            for k, sid in enumerate(p[2:2 + p[1]]):
                if sid in servos.goal:
                    servos.tell(t + (k + 1) * SHORT_S, sid)
                    self.log.append((t + (k + 1) * SHORT_S, "stop", sid))
            self._bus_free = t + p[1] * SHORT_S
        elif cmd in (BusCmd.UNLOAD, BusCmd.LOAD):
            sid = p[1]
            if sid in servos.goal:
                servos.tell(t + SHORT_S, sid, on=cmd == BusCmd.LOAD)
                self.log.append((t + SHORT_S, "torque", (sid, cmd == BusCmd.LOAD)))
            self._bus_free = t + SHORT_S
        elif cmd in proto.BUS_READ_FORMATS:
            self._bus_free = t + READ_S
            if p[1] in servos.goal and p[1] not in self.mute:
                self._replies.append((self._bus_free, self._answer(cmd, p[1])))
        else:  # EEPROM writes
            if cmd == BusCmd.SET_OFFSET and p[1] in self.eeprom:
                self.eeprom[p[1]]["offset"] = struct.unpack_from("<b", p, 2)[0]
            elif cmd == BusCmd.SET_ANGLE_LIMIT and p[1] in self.eeprom:
                self.eeprom[p[1]]["limits"] = list(struct.unpack_from("<HH", p, 2))
            self._bus_free = t + SHORT_S

    def _answer(self, cmd: int, sid: int) -> bytes:
        b = self.body
        value = {BusCmd.READ_POSITION: lambda: (round(b.pos[sid]),), BusCmd.READ_TEMP: lambda: (round(b.temps[sid]),),
                 BusCmd.READ_TORQUE: lambda: (int(b.servos.on[sid]),), BusCmd.READ_VIN: lambda: (self.battery_mv,),
                 BusCmd.READ_OFFSET: lambda: (self.eeprom[sid]["offset"],),
                 BusCmd.READ_ANGLE_LIMIT: lambda: tuple(self.eeprom[sid]["limits"]), BusCmd.READ_ID: lambda: (sid,),
                 BusCmd.READ_VIN_LIMIT: lambda: (4500, 14000), BusCmd.READ_TEMP_LIMIT: lambda: (85,)}[BusCmd(cmd)]()
        return struct.pack(proto.BUS_READ_FORMATS[BusCmd(cmd)], sid, cmd, 0, *value)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", default="standing", choices=Physical.STARTS)
    ap.add_argument("--world", nargs="*", default=[], metavar="NAME=NUMBER", help="what is not as he expects it "
                    "(lab/worlds.py)")
    ap.add_argument("--puppet", action="store_true", help="no physics (no MuJoCo needed)")
    ap.add_argument("--battery-mv", type=int, default=11_800)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    world = {k: float(v) for k, _, v in (pair.partition("=") for pair in args.world)}
    body = Puppet() if args.puppet else Physical(args.start, world=world)
    with Emulator(body, args.battery_mv, config.eeprom(), events=True) as e:
        print(json.dumps({"device": e.device}), flush=True)
        sys.stdin.read()  # whoever started this one closes it


if __name__ == "__main__":
    main()
