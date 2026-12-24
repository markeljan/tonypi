"""The lab's only path to the body: tonyd's socket (or a simulator-only stand-in when no robot is attached).

Positions here are raw servo counts. tonyd's frames are in motion space (raw minus tonyd's trim), so this layer
subtracts the trim on the way out and refuses anything tonyd's own soft limits would silently clamp.
"""

from __future__ import annotations

import fcntl
import time
from contextlib import contextmanager
from pathlib import Path

from tonypi.core import paths

ROBOT_LOCK = str(paths.robot_lock())
STAY_S = 15.0  # to try a move in the simulator takes seconds on his own computer


class RobotError(RuntimeError):
    pass


class RobotLink:
    available = True

    def __init__(self, sock: str | None = None, on_event=None) -> None:
        from tonypi.tonyd.client import TonydClient

        self.client = TonydClient(sock, on_event=on_event)

    # ---- reading -----------------------------------------------------------------------------------------------

    def ping(self) -> bool:
        try:
            self.client.call("ping", timeout=2)
            return True
        except Exception:
            return False

    def state(self, fresh: bool = False) -> dict:
        return self.client.state(fresh=fresh)

    def joints_raw(self) -> dict[int, int | None]:
        return {int(k): v for k, v in self.client.joints().get("raw", {}).items() if int(k) <= 16}

    def joints_held(self) -> dict[int, int | None]:
        """Where a move begins: the targets of joints under power, the places of limp ones."""
        return {int(k): v for k, v in self.client.joints()["held"].items() if int(k) <= 16}

    def tonyd_calibration(self) -> dict:
        cal = self.client.call("calibration")["calibration"]
        return {"trim": {int(k): int(v) for k, v in cal.get("trim", {}).items()},
                "limits": {int(k): list(v) for k, v in cal.get("limits", {}).items()}}

    def snapshot(self) -> dict:
        return self.client.snapshot()

    def skills(self) -> dict:
        return self.client.skills()

    def job(self, job_id=None) -> dict:
        return self.client.job(job_id)

    # ---- acting ------------------------------------------------------------------------------------------------

    def to_motion_space(self, frames: list[dict]) -> list[dict]:
        cal = self.tonyd_calibration()
        out = []
        for n, f in enumerate(frames):
            pos = {}
            for sid, raw in f["pos"].items():
                sid = int(sid)
                lo, hi = cal["limits"].get(sid, (0, 1000))
                if not lo <= raw <= hi:
                    raise RobotError(f"frame {n}: servo {sid} target {raw} is outside tonyd's soft limits "
                                     f"[{lo}, {hi}]; it would be clamped. Recalibrate or change the move.")
                pos[str(sid)] = int(raw) - cal["trim"].get(sid, 0)
            out.append({"ms": int(f["ms"]), "pos": pos})
        return out

    def play(self, raw_frames: list[dict], *, hold_s: float = 0.0, guard_tilt_deg: float = 30.0,
             label: str = "lab", trace: bool = True, wait: bool = True, timeout: float = 120,
             **balance) -> dict:
        """balance, balance_from: see tonyd's op `play`."""
        frames = self.to_motion_space(raw_frames)
        return self.client.play(frames, hold_s=hold_s, wait=wait, timeout=timeout,
                                guard_tilt_deg=guard_tilt_deg, label=label, trace=trace, **balance)

    def pose(self, raw: dict[int, int], ms: int = 600, hold_s: float = 2.0, guard_tilt_deg: float = 20.0,
             wait: bool = True) -> dict:
        return self.play([{"ms": max(20, int(ms)), "pos": raw}], hold_s=hold_s, guard_tilt_deg=guard_tilt_deg,
                         label="lab-pose", trace=False, wait=wait, timeout=30)

    def torque(self, ids, on: bool, hold_s: float = 0.0) -> None:
        self.client.torque(list(ids), on, hold_s=hold_s)

    def stop(self, latch: bool = False) -> None:
        self.client.stop(latch=latch)

    def unlatch(self) -> None:
        self.client.unlatch()

    def relax(self) -> None:
        self.client.call("relax")

    def moves(self) -> list[dict]:
        return self.client.call("moves")["moves"]

    def act(self, name: str, count: int = 1, label: str = "live page", hold_s: float = 0.0) -> dict:
        return self.client.act(name, count, label=label, hold_s=hold_s)

    def stay(self, seconds: float = STAY_S) -> None:
        """He waits as he is while his next move is tried in the simulator, ready for it (tonyd's op `stay`)."""
        self.client.call("stay", seconds=seconds, label="lab", timeout=30)

    def run_skill(self, name: str, count: int = 1, wait: bool = True) -> dict:
        return self.client.call("execute", timeout=185 if wait else 10, skill=name, count=count, wait=wait,
                                wait_s=180)["job"]

    def head(self, pan_deg: float, tilt_deg: float) -> dict:
        return self.client.head(pan_deg, tilt_deg)

    def set_soft_limits(self, limits: dict[str, list[int]]) -> dict:
        return self.client.call("calibration", limits=limits)["calibration"]

    def say(self, text: str) -> None:
        from tonypi.voice.client import VoiceClient

        VoiceClient().say(text)


class NoRobot:
    """Simulator-only mode (a laptop, CI, or tonyd down): every body call explains itself instead of moving."""

    available = False

    def ping(self) -> bool:
        return False

    def __getattr__(self, name):
        def refuse(*a, **k):
            raise RobotError("no robot connected (simulator-only mode); start the lab on the Pi or pass --tonyd")
        return refuse


@contextmanager
def robot_lock(path: str | None = None, wait_s: float = 2.0):
    """The same lock the cortex and learning lab take, so two brains never drive the body at once."""
    path = path or ROBOT_LOCK
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        deadline = time.monotonic() + wait_s
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise RobotError(f"the robot lock {path} is held by another program (cortex, learning lab, ...)") from None
                time.sleep(0.1)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
