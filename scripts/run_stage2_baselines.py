"""Evaluate the prespecified baseline library with the shared nested CV runner."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_stage2b_zoo import main as benchmark


def main(argv=None):
    return benchmark(argv, baselines=True)


if __name__ == "__main__":
    raise SystemExit(main())
