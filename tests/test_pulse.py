"""One row a minute that survives a power cut, and a word when the charger does not charge."""

import csv

import pytest

from tonypi.tonyd import pulse as pulse_module
from tonypi.tonyd.pulse import HEAD, KEEP_BYTES, LOOSE, SAMPLES, STUCK, Now, Pulse, computer, cut_off, ports, trend


def minutes(pulse, volts, *, rests=True, plugged_in=True, start=0.0):
    """One beat a minute with these voltages."""
    for i, v in enumerate(volts):
        pulse.beat(start + 60.0 * i, [Now(round(1000 * v), 41, rests, plugged_in)] * SAMPLES)


@pytest.fixture
def pulse(tmp_path):
    said = []
    p = Pulse(tmp_path / "pulse.csv", lambda: None, said.append)
    p.said = said
    return p


def falling(v, per_hour, n):
    return [v - per_hour * i / 60 for i in range(n)]


def test_he_says_that_his_charger_does_not_charge(pulse):
    minutes(pulse, falling(12.29, 0.25, 24))
    assert pulse.per_hour is None and not pulse.said and not pulse.draining  # too early to know
    minutes(pulse, falling(12.19, 0.25, 90), start=24 * 60)
    assert pulse.per_hour == pytest.approx(-0.25, abs=0.01)
    assert len(pulse.said) == 1 and "charger" in pulse.said[0]  # once is enough for hours
    assert pulse.draining
    minutes(pulse, falling(11.9, -0.3, 60), start=114 * 60)  # somebody has looked at it
    assert not pulse.draining


@pytest.mark.parametrize("volts, how", [
    (falling(12.2, -0.3, 60), {}),  # it goes up
    (falling(12.1, 0.02, 60), {}),  # it stays
    (falling(12.6, 0.25, 60), {}),  # nearly full: the charger may have stopped
    (falling(12.2, 0.25, 60), {"plugged_in": False}),
    (falling(12.2, 0.25, 60), {"rests": False}),  # his motors pull it down
])
def test_no_word_about_the_charger(pulse, volts, how):
    minutes(pulse, volts, **how)
    assert not pulse.said and not pulse.draining


def test_a_move_now_and_then_does_not_hide_it(pulse):
    for i, v in enumerate(falling(12.25, 0.25, 60)):
        busy = i % 5 == 0
        pulse.beat(60.0 * i, [Now(round(1000 * v) - 400 * busy, 45, not busy, True)] * SAMPLES)
    assert pulse.per_hour == pytest.approx(-0.25, abs=0.01) and pulse.said


def test_the_file_keeps_the_last_days(pulse):
    minutes(pulse, [12.1, 12.0])
    rows = list(csv.DictReader(pulse.path.open()))
    assert [r["volts"] for r in rows] == ["12.100", "12.000"] and ",".join(rows[0]) == HEAD
    assert rows[0]["servo_c"] == "41" and rows[0]["rested"] == "1" and rows[0]["volts_per_hour"] == ""
    pulse.path.write_text(HEAD + "\n" + "x" * KEEP_BYTES)
    minutes(pulse, [11.9])
    assert [r["volts"] for r in csv.DictReader(pulse.path.open())] == ["11.900"]
    assert (pulse.path.parent / "pulse.old.csv").stat().st_size > KEEP_BYTES


def test_a_network_port_that_sends_nothing_is_stuck(pulse, monkeypatch):
    sent = iter([{"eth0": "10"}, {"eth0": "25"}, {"eth0": "25", "wlan0": "7"}, {"eth0": "31", "wlan0": "9"}, {}])
    monkeypatch.setattr(pulse_module, "ports", lambda: next(sent))
    minutes(pulse, [12.1] * 5)
    rows = [r["network"] for r in csv.DictReader(pulse.path.open())]
    assert rows == ["eth0", "eth0", "eth0 stuck+wlan0", "eth0+wlan0", "none"]


@pytest.mark.parametrize("a_minute_ago, now, says", [
    (["eth0", "eth0 stuck"], {"eth0": "25"}, STUCK),
    (["eth0 stuck", "eth0"], {"eth0": "31"}, ""),  # it sends again: then it is the router, or somebody else's computer
    (["eth0", "eth0"], {}, LOOSE),
    (["eth0+wlan0", "wlan0"], {"wlan0": "7"}, LOOSE),  # his Wi-Fi is up, but he would not be asked if it reached far enough
    (["wlan0", "wlan0"], {"wlan0": "7"}, ""),  # he has no cable
    (["none"], {}, ""),
    ([], {}, ""),
])
def test_he_says_what_can_be_done_when_his_cable_is_to_blame(pulse, monkeypatch, a_minute_ago, now, says):
    monkeypatch.setattr(pulse_module, "ports", lambda: now)
    assert cut_off(pulse.path) == ""  # there is no file yet
    row = ",".join("{}" if name == "network" else "" for name in HEAD.split(","))
    pulse.path.write_text("\n".join([HEAD, *(row.format(network) for network in a_minute_ago)]) + "\n12.1,he was switched off")
    assert cut_off(pulse.path) == says


def test_nothing_known_is_no_reason_to_stop(pulse):
    pulse.beat(0.0, [Now(None, None, False, True)] * SAMPLES)
    assert list(csv.DictReader(pulse.path.open()))[0]["volts"] == ""
    assert trend([]) is None
    heat, load, free = computer()
    assert (heat is None or heat > 0) and load >= 0 and free > 0 and "lo" not in ports()
