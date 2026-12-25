"""Run the Diana 7 lab directly from a checkout."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diana_viser import main

if __name__ == "__main__":
    main()
