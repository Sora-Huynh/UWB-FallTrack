"""Paths and settings of the project, in one place.

Every script, notebook and module reads its folders and the settings of the chosen model from here.
Edit this file (or set the environment variables below) instead of the scripts.

    UWB_DATA_ROOT   unpacked training package   (default data/raw/abc2027_uwb_train_v1)
    UWB_TEST_ROOT   unpacked test package       (default data/raw/abc2027_uwb_test_v1)

Settings tried in experiments only (other runs, grids) stay in the research scripts.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# ===== Paths =====

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
DATA_ROOT = Path(os.environ.get("UWB_DATA_ROOT", DATA_DIR / "raw" / "abc2027_uwb_train_v1"))   # train + val streams
TEST_ROOT = Path(os.environ.get("UWB_TEST_ROOT", DATA_DIR / "raw" / "abc2027_uwb_test_v1"))    # test streams
PROCESSED_DIR = DATA_DIR / "processed"            # (6, T, 88) per stream, norm_stats.npz, params.json
INTERIM_DIR = DATA_DIR / "interim"                # caches of the confusion analysis
FEATURES_DIR = DATA_DIR / "features"
GBM_FEATURES_DIR = FEATURES_DIR / "gbm"           # (T, F) LightGBM features per stream, names.json
POSTURE_DIR = FEATURES_DIR / "posture"            # (T, 6) posture-change curves per stream
CNN_CURVES_DIR = FEATURES_DIR / "cnn_curves"      # (22, T) layer-2 input curves per stream

MODEL_DIR = ROOT / "saved_models" / "main"        # the exported model (scripts/train.py)
EXPERIMENTS_DIR = ROOT / "experiments"            # research outputs, not tracked
RESULTS_DIR = EXPERIMENTS_DIR / "main"            # train CV and validation reports of the chosen model
SUBMISSIONS_DIR = ROOT / "submissions"


def raw_root(split: str) -> Path:
    """Package folder holding the streams of ``split``."""
    return TEST_ROOT if split == "test" else DATA_ROOT


# ===== Data =====

SPLITS = ("train", "val", "test")
SEED = 2027                    # base random seed; seed N of a repeated run uses SEED + N

# ===== Preprocessing (scripts/run_preprocessing.py) =====

EMA_TAU_S = 1.0                # EMA background time constant
RANGE_KEEP = slice(4, 180)     # range bins kept (0-3 and 180-183 are unreliable)
RANGE_POOL = 2                 # neighbouring range bins averaged together
LOG_EPS = 1e-7                 # log(x + LOG_EPS)

# ===== Events from per-frame probabilities (uwb_falltrack.postprocess) =====

SMOOTH_FRAMES = 25             # centred moving average, 0.5 s
LO_RATIO = 0.5                 # hysteresis: low threshold = LO_RATIO * high threshold
MERGE_GAP_S = 0.8
MIN_LEN_S = 0.6
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.025), 3)   # layer-1 threshold sweep

# ===== Layer 1: LightGBM frame detector (run R8) =====

LAYER1_PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                     subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                     random_state=SEED, n_jobs=-1, verbose=-1)
LAYER1_SAMPLING = dict(exclude_near_flagged=True, hard_share=0.35)   # uwb_falltrack.models.gbm_cv.Sampling
FLAG_MARGIN_S = 2.0            # frames this close to a flagged fall are left out of training

# ===== Layer 2: CNN verification of candidate intervals =====

PROPOSAL_HI = 0.2              # layer-1 threshold that makes the candidates
POS_IOU = 0.1                  # candidate is positive at tIoU >= POS_IOU with an evaluated fall
N_JITTER = 5                   # jittered positives per evaluated fall
EXTRA_HI = 0.03                # extra hard negatives: layer-1 candidates at this very low threshold
N_MOTION = 100                 # easy negatives per stream centred on strong motion
N_RANDOM = 40                  # easy negatives per stream at random
NEG_MARGIN_S = 3.0             # easy negatives stay this far from any fall
USE_POSTURE = True             # posture curves as extra CNN channels
CNN_EPOCHS = 20
CNN_SEEDS = (0, 1, 2)          # one CNN per seed, scores averaged
KEEP_SCORE = "mean"            # keep a candidate by the mean of layer-1 peak and layer-2 probability
KEEP_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)
TORCH_THREADS = 8

# ===== Layer 3: boundary regression =====

L3_WIN_S = 3.0                 # window around each edge
L3_MAX_MOVE_S = 3.0            # largest move of an edge
L3_JITTER_S = 2.5              # jitter of the training copies of each fall
L3_PARAMS = dict(objective="huber", alpha=0.5, n_estimators=500, learning_rate=0.03, num_leaves=15,
                 min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
                 random_state=SEED, n_jobs=-1, verbose=-1)
