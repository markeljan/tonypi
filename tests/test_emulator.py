"""The simulated board speaks the real protocol: the real driver on it behaves like on Tony."""

import time

import pytest

from tonypi.hal.board import Board
from tonypi.hal.emulator import Emulator, Puppet
from tonypi.hal.proto import ACC_Z0, BusCmd


@pytest.fixture
def wired():
    with Emulator(Puppet(), battery_mv=11_640) as e, Board(e.device) as b:
        yield e, b


def test_samples_arrive_at_the_real_rate(wired):
    _, b = wired
    time.sleep(0.1)
    before = b.imu_count
    time.sleep(0.5)
    assert 40 <= b.imu_count - before <= 60 and b._decoder.crc_errors == 0
    assert b.imu.accel[0] == pytest.approx(-1) and b.battery_mv == 11_640


def test_a_servo_takes_its_time_and_stop_freezes_it(wired):
    e, b = wired
    b.move(400, {8: 700})
    time.sleep(0.2)
    b.stop([8])
    time.sleep(0.05)
    halfway = b.read_position(8)
    time.sleep(0.2)
    assert 560 < halfway < 660 and b.read_position(8) == halfway
    assert b.bus_read(8, BusCmd.READ_TORQUE) == 1 and b.bus_read(7, BusCmd.READ_TORQUE) == 0
    b.torque([8], on=False)
    assert b.bus_read(8, BusCmd.READ_TORQUE) == 0


def test_a_servo_carries_on_until_its_next_command_has_come_through():
    puppet = Puppet()
    t, moving = puppet._t, puppet.servos
    moving.tell(t, 16, 600, 100, on=True)
    puppet.advance(t + 0.05)
    moving.tell(t + 0.064, 16, 620, 100)  # the last of 16 servos hears a frame 14 ms after the first
    puppet.advance(t + 0.06)
    assert puppet.pos[16] == pytest.approx(560)
    puppet.advance(t + 0.114)  # half the way to 620 from where it was by then, 564
    assert puppet.pos[16] == pytest.approx(592)


def test_a_stop_counts_at_once_also_for_what_a_servo_has_not_begun_yet(wired):
    e, b = wired
    b.move(20, {8: 700})
    time.sleep(0.005)  # it takes 19 ms to set out
    b.stop([8])
    time.sleep(0.1)
    assert b.read_position(8) == 500


def test_reads_take_as_long_as_on_the_servo_bus_and_a_dead_servo_stays_silent(wired):
    e, b = wired
    t = time.monotonic()
    assert set(b.read_positions(range(1, 17)).values()) == {500}
    assert 0.028 < time.monotonic() - t < 0.12
    e.mute.add(3)
    assert b.bus_read(3, BusCmd.READ_POSITION, timeout=0.01, retries=1) is None


def test_falling_over_shows_in_the_imu(wired):
    e, b = wired
    e.body.tip(-90, 0.2)
    time.sleep(0.3)
    assert b.imu.accel[2] == pytest.approx(1 + ACC_Z0, abs=0.01)  # face down: +Z, which reads too high on Tony


def test_the_pitch_gyro_comes_in_steps_like_on_tony(wired):
    e, b = wired
    seen = []
    b.imu_listeners.append(lambda sample: seen.append(sample.gyro))
    e.body.tip(-90, 0.3)
    time.sleep(0.4)
    assert len({y for _, y, _ in seen}) > 5 and all(y % 15.625 == 0 for _, y, _ in seen)
    assert {round(x, 2) for x, _, _ in seen} == {-1.05}
