import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import classical_baselines  # noqa: E402,F401  (adds the repository's src to sys.path)
