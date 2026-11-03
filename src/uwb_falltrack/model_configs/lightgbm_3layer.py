"""Settings of the three-layer model: LightGBM R8 proposals -> CNN verification -> boundary regression.

Model code: ``uwb_falltrack.models.lightgbm_3layer``; commands: ``scripts/1_preprocess.py`` to
``scripts/4_predict.py``; notes and scores: ``README.md``. Shared paths: ``uwb_falltrack.config``.
"""
from __future__ import annotations

import numpy as np

from uwb_falltrack.config import SUBMISSIONS_DIR, model_dirs

NAME = "lightgbm_3layer"
DIRS = model_dirs(NAME)

# ===== Paths =====

MODEL_DIR = DIRS.saved                            # saved_models/lightgbm_3layer: the exported model
RESULTS_DIR = DIRS.results                        # experiments/lightgbm_3layer: train CV and val reports
REFIT_DIR = MODEL_DIR.with_name(f"{NAME}_refit")  # saved_models/lightgbm_3layer_refit: same model on train + val
REFIT_RESULTS_DIR = RESULTS_DIR / "refit"         # out-of-fold output of the refit
FINAL_SUBMISSION = SUBMISSIONS_DIR / "final.csv"  # test submission of the refit model
GBM_FEATURES_DIR = DIRS.features / "gbm"          # (T, 142) LightGBM features per stream, names.json
POSTURE_DIR = DIRS.features / "posture"           # (T, 6) posture-change curves per stream
CNN_CURVES_DIR = DIRS.features / "cnn_curves"     # (20, T) layer-2 input curves per stream

SEED = 2027                    # base random seed; seed N of a repeated run uses SEED + N
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.025), 3)   # layer-1 threshold sweep
FLAG_MARGIN_S = 2.0            # frames / candidates this close to a flagged fall are left out of training

# ===== Layer 1: LightGBM frame detector (run R8) =====

LAYER1_PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                     subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                     random_state=SEED, n_jobs=-1, verbose=-1)
LAYER1_SAMPLING = dict(exclude_near_flagged=True, hard_share=0.35)   # uwb_falltrack.models.gbm_cv.Sampling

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
