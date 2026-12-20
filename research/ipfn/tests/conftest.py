"""Put the project root on the import path, so tests import ``prior`` and ``eval``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
