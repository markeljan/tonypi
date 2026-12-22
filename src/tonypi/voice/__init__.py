"""tonypi-voice: his ears, his mouth and the live voice between them (service.py)."""

import os

SOCK = os.environ.get("TONYPI_VOICE_SOCK", "/run/tonypi/voice.sock")
