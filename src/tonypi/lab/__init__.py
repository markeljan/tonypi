"""Motion Lab: calibrate Tony's servos against MuJoCo, author moves in joint space, run them in the simulator
first and on the body only after the simulation passes, and drive it all from a web dashboard.

Modules:
- joints: the 16 body joints (servo ids, simulator names, mirror rules) and the default servo mapping
- calibration: per-joint zero/sign/limits that map servo counts to simulator angles, and calibration procedures
- moves: the move format (degrees per named joint, keyframes, easing, mirror) compiled to servo frames
- sim: MuJoCo world (live viewer stream + deterministic gate evaluation)
- gate: pass/fail rules for a simulated move and the guarded body executor
- library: saved moves with their simulation reports and body trials; publishing to tonyd
- robot: tonyd link (or a simulator-only stand-in)
- agent / learn: Claude chat with motion tools; learning loops that author and refine moves in simulation
- server / cli: the dashboard (`tonypi-lab serve`) and command line
"""

from pathlib import Path

from tonypi.core.paths import run_dir


def lab_sock() -> Path:
    """The brains' door to the running lab (server.brain_app)."""
    return run_dir() / "lab.sock"
