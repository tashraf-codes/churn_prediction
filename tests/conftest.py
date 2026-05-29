import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = ROOT / "src"

sys.path.insert(0, str(SRC_PATH))