"""Locate the same checkpoints in a checkout or an installed wheel."""
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
INSTALLED = (PACKAGE / "weights" / "ema_12000.pt").is_file()
ROOT = PACKAGE if INSTALLED else PACKAGE.parent
WEIGHTS = ROOT / "weights"
DATA = Path.home() / ".clairo-immunity" if INSTALLED else ROOT / "data"
