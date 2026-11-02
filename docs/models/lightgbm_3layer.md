# LightGBM three-layer model (`lightgbm_3layer`)

R8 LightGBM proposals -> 3 CNNs verify each candidate -> two LightGBM regressors move its edges. Settings: `src/uwb_falltrack/model_configs/lightgbm_3layer.py`; code: `src/uwb_falltrack/models/lightgbm_3layer.py` (plus `gbm_cv.py`, `layer2_cnn.py`, `boundary_model.py`, `features/`); commands: `scripts/lightgbm_3layer/`; experiments behind the choices: `scripts/lightgbm_3layer/research/`.

## Pipeline

```bash
python scripts/lightgbm_3layer/run_preprocessing.py   # slow the first time; streams already cached are skipped
python scripts/lightgbm_3layer/train.py               # ~40 min on CPU; writes saved_models/lightgbm_3layer/
python scripts/lightgbm_3layer/validate.py            # val scores of the saved model -> experiments/lightgbm_3layer/val_report.json
python scripts/lightgbm_3layer/predict.py             # test submission -> submissions/lightgbm_3layer_test.csv
python scripts/lightgbm_3layer/train.py --refit       # ~7 min; same model on train + val -> saved_models/lightgbm_3layer_refit/
python scripts/lightgbm_3layer/predict.py --model-dir saved_models/lightgbm_3layer_refit --out submissions/lightgbm_3layer_refit_test.csv
```

**1. Preprocessing** (`run_preprocessing.py`). Per stream: repeated-frame interpolation, then frame difference and EMA residual (τ = 1 s), I/Q amplitude, range bins 4–179 averaged in pairs, `log(x + 1e-7)`; channels `diff_r0..r2, ema_r0..r2` -> `data/processed/<stream>.npy` `(6, T, 88)`. Per-channel normalisation statistics are fitted on train only (`norm_stats.npz`). Then the model features: posture-change curves from the raw amplitude, 142 LightGBM features per frame (v3) and the 20 layer-2 curves -> `data/features/lightgbm_3layer/`. Nothing else is fitted, so val and test are processed like train.

**2. Training** (`train.py`, 13 train streams only). Layer 1 LightGBM (run R8): leave-one-stream-out CV gives out-of-fold probabilities and its threshold, then the final model on all 13 streams. Layers 2 (3 CNNs) and 3 (boundary regressors) are trained on the out-of-fold layer-1 output; their CV chooses the keep threshold (mean of layer-1 peak and layer-2 probability), then they are trained on all 13 streams. Everything is saved to `saved_models/lightgbm_3layer/`. The committed `saved_models/lightgbm_3layer/` is the original run (CNNs of `experiments/layer2_R8_posture`, keep threshold 0.75; see `model.json`). CNN training on CPU is not bit-reproducible, so rerunning `train.py` gives a close but not identical model (one rerun: keep threshold 0.80, same val F1 0.877, 81 of the 82 test events).

**3. Validation** (`validate.py`). Loads the saved model, nothing is refitted, and scores the 5 val streams with the official evaluator, flagged falls ignored. Note: the keep rule (`KEEP_SCORE = "mean"`) was chosen after looking at validation, so the val score is optimistic (see `scripts/lightgbm_3layer/research/layer2_cv.py`).

**4. Test** (`predict.py`). Same model on `data/raw/abc2027_uwb_test_v1`; the CSV is checked with the official validator.

**5. Refit** (`train.py --refit`). The final configuration trained on all 18 labelled streams, for the test submission. Layer-1 out-of-fold probabilities are recomputed over the 18 streams, the layer-2 and layer-3 models and the normaliser are refitted, and the keep threshold (0.75) and every setting stay frozen. Preprocessing and `norm_stats.npz` are unchanged. This model has no validation score: the scores below belong to the 13-stream model. Checks: 81 test events against 82, 79 matched at tIoU >= 0.3, median edge shift 0.11 s; layer 1 alone on the val streams, out of fold from 17 streams at threshold 0.825, reaches F1 0.886 against 0.860 from the 13 train streams (val was consulted for the configuration, and the other val streams are in those folds).

## Scores

| Validation (67 evaluated falls) | F1 mean | F1 @0.1 / 0.3 / 0.5 |
|---|---|---|
| LightGBM R8 alone | 0.860 | 0.931 / 0.916 / 0.733 |
| Three layers (saved model) | 0.877 | 0.954 / 0.892 / 0.785 |

These use leave-one-stream-out on the 13 train streams with thresholds chosen on the pooled out-of-fold predictions; compare with other models only when they are trained and scored the same way.
