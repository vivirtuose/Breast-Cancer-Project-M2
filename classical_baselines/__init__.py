"""Non-deep baselines scored on the U-Net's patches: centred disc and pixel random forests.

This package sits at the root of the project repository. It only imports the repository's patch
index reader, metrics and overlays, and refuses to write results inside the repository. The
repository is the parent folder of this package, unless the `CBIS_REPO` environment variable
points elsewhere.
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(os.environ.get("CBIS_REPO") or Path(__file__).resolve().parents[1])
if not (REPO_ROOT / "src" / "cbis_ddsm").is_dir():
    raise ImportError(
        f"no src/cbis_ddsm under {REPO_ROOT}; set CBIS_REPO to the project repository"
    )

sys.dont_write_bytecode = True  # leave no __pycache__ in the repository
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
