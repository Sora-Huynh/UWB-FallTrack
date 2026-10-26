"""Shared paths of the project, in one place.

Scripts, notebooks and modules read their folders from here instead of building them from
``__file__``. Environment variables move the raw data elsewhere:

    UWB_DATA_ROOT   unpacked training package   (default data/raw/abc2027_uwb_train_v1)
    UWB_TEST_ROOT   unpacked test package       (default data/raw/abc2027_uwb_test_v1)

What is shared, and where it lives:
- paths: this file;
- protocol (seed, folds, channels, windows, labels, post-processing): ``configs/modeling/``,
  read with ``uwb_falltrack.modeling.load_protocol`` / ``load_folds``;
- preprocessing settings: ``uwb_falltrack.preprocess`` (cached features are checked against a hash
  of that file, so it is not changed for configuration).

Each model keeps its own settings in ``uwb_falltrack/model_configs/<name>.py`` on its own branch and
writes its outputs under ``model_dirs(<name>)``. Model branches add files there and do not edit this
file, so merging them into develop does not conflict.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# ===== Data (not tracked) =====

DATA_DIR = ROOT / "data"
DATA_ROOT = Path(os.environ.get("UWB_DATA_ROOT", DATA_DIR / "raw" / "abc2027_uwb_train_v1"))   # train + val streams
TEST_ROOT = Path(os.environ.get("UWB_TEST_ROOT", DATA_DIR / "raw" / "abc2027_uwb_test_v1"))    # test streams
PROCESSED_DIR = DATA_DIR / "processed"            # (6, T, 88) unscaled log amplitudes per stream
INTERIM_DIR = DATA_DIR / "interim"                # caches of the confusion analysis
FEATURES_DIR = DATA_DIR / "features"              # model-specific feature caches: FEATURES_DIR / <name>

# ===== Shared protocol =====

PROTOCOL_DIR = ROOT / "configs" / "modeling"
PROTOCOL_PATH = PROTOCOL_DIR / "protocol.yaml"
SPLITS_PATH = PROTOCOL_DIR / "splits.json"

# ===== Outputs =====

SAVED_MODELS_DIR = ROOT / "saved_models"          # exported models, one folder per model (tracked if small)
EXPERIMENTS_DIR = ROOT / "experiments"            # runs, logs, reports (not tracked)
SUBMISSIONS_DIR = ROOT / "submissions"            # submission CSVs


def raw_root(split: str) -> Path:
    """Package folder holding the streams of ``split`` (train, val or test)."""
    return TEST_ROOT if split == "test" else DATA_ROOT


@dataclass(frozen=True)
class ModelDirs:
    name: str
    saved: Path          # exported model
    results: Path        # cross-validation and validation reports
    features: Path       # model-specific feature cache

    def submission(self, split: str = "test") -> Path:
        return SUBMISSIONS_DIR / f"{self.name}_{split}.csv"


def model_dirs(name: str) -> ModelDirs:
    """Output folders of one model, e.g. ``model_dirs("gru")``."""
    return ModelDirs(name, SAVED_MODELS_DIR / name, EXPERIMENTS_DIR / name, FEATURES_DIR / name)
