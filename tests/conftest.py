"""Make the standalone HyPoPy application package importable in tests."""

from pathlib import Path
import sys

SOFTWARE_DIR = Path(__file__).resolve().parents[1] / "software"
if str(SOFTWARE_DIR) not in sys.path:
    sys.path.insert(0, str(SOFTWARE_DIR))
