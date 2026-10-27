"""Settings of the retained GRU experiment; shared paths/protocol stay separate."""
from __future__ import annotations

from uwb_falltrack.config import ROOT, model_dirs

CONFIG_PATH = ROOT / "src" / "uwb_falltrack" / "model_configs" / "gru.py"
DIRS = model_dirs("gru")
# Read-only historical run; new runs use DIRS.results instead.
SELECTED_RUN = ROOT / "experiments" / "modeling" / "gru_cv" / "cv13_10epoch_cuda_20261025_024414"

# Each runner copies this mapping before applying explicit CLI overrides.
CONFIG = {
    "seed": 42,
    "model": {"input_size": 528, "projection_size": 64, "hidden_size": 32},
    "training": {
        "device": "auto",
        "epochs": 10,
        "batch_size": 4,
        "learning_rate": 0.001,
        "max_windows_per_stream": None,
        "num_threads": 4,
    },
    "thresholds": [i / 20 for i in range(1, 20)],
}
