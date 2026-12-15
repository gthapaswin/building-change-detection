"""Make the modules in src/ importable from the tests (scripts in src/ import each other by name)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
