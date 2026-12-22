"""Run the A2 learning experiment from the original script path."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from train.__main__ import main

    main("A2")
