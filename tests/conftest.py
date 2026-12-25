import importlib.util
import json
import math
import shutil
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tonypi.lab.sim import model_path
from tonypi.motion.gait import stand

needs_model = pytest.mark.skipif(importlib.util.find_spec("mujoco") is None or not model_path().is_file(),
                                 reason="MuJoCo or the PAB47 model is not installed")


@pytest.fixture(autouse=True)
def _private_places(tmp_path, monkeypatch):
    """Tests never meet the real robot: their own run dir (sockets, shared memory, the stop latch), job log and robot
    lock (a live harness test may hold the real one)."""
    from tonypi.agent import daemon
    from tonypi.lab import robot as lab_robot
    from tonypi.learn import runner
    from tonypi.tonyd import server
    from tonypi.voice import autonomy

    run = Path(tempfile.mkdtemp(prefix="tony"))  # short: a Unix socket path has room for 107 characters
    monkeypatch.setenv("TONYPI_RUN_DIR", str(run))
    monkeypatch.delenv("TONYPI_PAN", raising=False)
    monkeypatch.setattr(server, "JOBS_LOG", tmp_path / "jobs.jsonl")
    monkeypatch.setattr(server, "TRACE_DIR", tmp_path / "traces")
    for module in (daemon, runner, autonomy, lab_robot):
        monkeypatch.setattr(module, "ROBOT_LOCK", str(tmp_path / "robot.lock"))
    monkeypatch.setenv("TONYPI_LIVE_DIR", str(tmp_path / "live"))
    monkeypatch.setenv("TONYPI_BRAIN_DIR", str(tmp_path / "brain"))
    monkeypatch.setenv("TONYPI_MODEL_WHOM", "none")  # it would hold a real `claude` open for every conversation
    yield
    shutil.rmtree(run, ignore_errors=True)


class FakeSenses:
    """What the senses say, set by the test (see tonyd/senses.py)."""

    def __init__(self):
        self.up, self.temp = [-1.0, 0.0, 0.0], dict.fromkeys(range(1, 17), 40)
        self.age, self.ahead, self.acc = 0.0, 0.0, (-1.0, 0.0, 0.0)
        self.heading, self.rot, self.peak = 0.0, [0.0, 0.0, 0.0], None
        self.joints = stand()  # in degrees, by name

    def lie(self, z):
        """z > 0: face-down, z < 0: on his back, near 0: on his side."""
        self.up = [0.0, math.sqrt(1 - z * z), z]

    @property
    def tilt(self):
        return math.degrees(math.acos(max(-1, min(1, -self.up[0]))))

    @tilt.setter
    def tilt(self, deg):
        self.up = [-math.cos(math.radians(deg)), 0.0, math.sin(math.radians(deg))]

    def temps(self, ids=range(1, 17)):
        return {i: self.temp[i] for i in ids}

    def kneel(self):
        self.up, legs = [-1.0, 0.0, 0.0], {"hip_pitch": -51, "knee": 143.5, "ankle_pitch": 23}
        self.joints = stand() | {f"{side}_{joint}": deg for side in ("left", "right") for joint, deg in legs.items()}

    def positions(self):
        return dict.fromkeys(range(1, 17), 500)

    def imu_age(self):
        return self.age

    def still_for(self):
        return 1.0

    def reset_peaks(self):
        self.peak = None


def until(cond, timeout: float = 3.0, step: float = 0.005):
    """Wait for something to become true and return it."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if got := cond():
            return got
        time.sleep(step)
    raise AssertionError("it did not happen in time")


STAND = {str(i): 500 for i in range(1, 17)}


def frames(*arm: int, ms: int = 40) -> list[dict]:
    """A harmless move: the left shoulder visits these positions, everything else holds."""
    return [{"ms": ms, "pos": {**STAND, "8": a, "17": 500}} for a in arm]


@pytest.fixture
def tony(tmp_path):
    """The real daemon with the real board driver on a simulated board (no physics), and a client on its socket. A
    learning brain left a few small recordings there under the names of library moves; `run` plays them."""
    from tonypi import config
    from tonypi.hal.emulator import Emulator, Puppet
    from tonypi.tonyd.body import Body
    from tonypi.tonyd.client import TonydClient
    from tonypi.tonyd.server import Tonyd
    from tonypi.tonyd.studio import Studio

    factory = tmp_path / "factory"
    factory.mkdir()
    studio = Studio(tmp_path / "user", defaults=(factory,))
    for k, motion in enumerate(("wave", "squat", "*turn_left", "*walk_forward", "*walk_backward")):
        name = motion.lstrip("*")
        (factory / f"{name}.json").write_text(json.dumps({"name": name, "frames": frames(520 + k, 500)}))
        studio.save_skill(name, [motion])
    board = Emulator(Puppet(), battery_mv=11_500, eeprom=config.eeprom())
    body = Body(board.device, studio=studio)
    body.went = lambda: None  # his legs do not carry him anywhere here: every step counts as it usually does
    daemon = Tonyd(body).start()
    sock = daemon.run_dir / "tonyd.sock"
    threading.Thread(target=daemon.serve, args=(sock,), daemon=True).start()
    until(lambda: sock.exists() and body.senses.tilt is not None and all(v is not None for v in body.senses.temp.values()))
    client = TonydClient(str(sock))
    moves = lambda after=0.0: [v for t, kind, v in list(board.log) if kind == "move" and t >= after]  # noqa: E731
    yield SimpleNamespace(d=daemon, c=client, body=body, board=board, puppet=board.body, moves=moves,
                          arm=lambda after=0.0: [goal for sid, goal, _ in moves(after) if sid == 8],
                          torque=lambda: sum(board.body.servos.on.values()))
    client.close()
    daemon.close()
    board.close()
