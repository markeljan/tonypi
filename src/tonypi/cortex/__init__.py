"""Cortex: a brain-region harness for Tony (docs/CORTEX.md).

Layered "regions" share a global workspace instead of one monolithic LLM loop:

  brainstem     sensory relay + interoception (tonyd state -> percepts), no learning, every tick
  hypothalamus  homeostatic drives, affect and vetoes (battery, heat, tilt, stop latch, curiosity)
  columns       Thousand-Brains cortical columns: object models in reference frames, lateral voting
  cerebellum    forward models of every library skill: predict yaw/tilt/fall, learn from prediction error
  basal_ganglia action selection by Go/NoGo disinhibition, dopamine-like reward prediction error
  hippocampus   episodic memory, path-integrated place estimate, offline replay ("sleep")
  prefrontal    goals and plans: fast rules (System 1), optional slow LLM planner (System 2)
  motor         the only region that calls the body, and only with everyday library actions
  workspace     Global Workspace: the most salient content each cycle is broadcast to every region

Everything runs against a ``BodyPort``: ``SimBody`` (pure Python, tests and experiments) or ``TonydBody`` (the
real robot through tonyd's everyday ``execute`` op, so every tonyd reflex still applies).
"""

from tonypi.cortex.brain import Brain, BrainConfig, PRESETS
from tonypi.cortex.body import BodyPort, SimBody, SimObject

__all__ = ["Brain", "BrainConfig", "PRESETS", "BodyPort", "SimBody", "SimObject"]
