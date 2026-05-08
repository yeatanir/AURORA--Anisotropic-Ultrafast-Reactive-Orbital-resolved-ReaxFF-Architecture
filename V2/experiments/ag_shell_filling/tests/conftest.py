"""conftest.py for shell-filling experiment tests.

Adds experiment directory and project paths to sys.path so that
the standalone experiment modules can be imported without installing.
"""

import sys
from pathlib import Path

# Repository root
ROOT = Path(__file__).resolve().parents[4]   # .../V2

# Experiment directory
EXPR_DIR = Path(__file__).resolve().parents[1]

# Insert paths
for p in [
    str(EXPR_DIR),               # aurora_shell_common, aurora_shell_parity, etc.
    str(ROOT / "src"),           # aurora_active_space etc. (for integration tests)
    str(ROOT / "training"),      # ag_dataset_loader
    str(ROOT / "data"),          # ag_clusters_dft
]:
    if p not in sys.path:
        sys.path.insert(0, p)
