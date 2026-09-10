"""Verify the fixed joint temporal composite over HTTP."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.verify_evolution_dataset import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main("joint"))
