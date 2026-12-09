"""Tony's always-on companion engine: passive senses (mic, head camera, body sensors) 24/7, attention that decides
when he is being talked to or handled, and reflexes (stop, orienting) that live in the engine instead of keyword
overrides. docs/COMPANION.md has the design."""

from tonypi.companion.attention import STOP_WORDS, Social, Verdict, judge
from tonypi.companion.engine import CompanionEngine
from tonypi.companion.hearing import Hearing
from tonypi.companion.sight import MotionDetector, Percept
from tonypi.companion.touch import HandlingDetector

__all__ = ["CompanionEngine", "HandlingDetector", "Hearing", "MotionDetector", "Percept", "STOP_WORDS", "Social",
           "Verdict", "judge"]
