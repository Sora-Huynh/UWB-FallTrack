# UWB-FallTrack: three-layer fall detector

Code for the ABC Challenge 2027 UWB FallTrack task: find each fall in a continuous, unsegmented
stream from three UWB radars (50 Hz, 368 range values per frame) and predict its start and end time.
Ranking score: mean event F1 at tIoU 0.1, 0.3 and 0.5.

The detector has three layers:

1. **Proposals.** A LightGBM classifier gives a fall probability for every frame from 142 features
   (motion statistics over several time windows, motion energy, posture change). Cutting the smoothed
   probability at a low threshold gives candidate intervals.
2. **Verification.** Three small 1-D CNNs (scores averaged) look at 10 s of per-frame curves around each
   candidate. A candidate is kept when the mean of its layer-1 peak probability and its CNN probability
   reaches the keep threshold (0.75).
3. **Boundaries.** Two LightGBM regressors move the start and the end of each kept candidate.

## Setup

Python 3.10+ (developed on 3.12).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install torch                              # CPU build is enough (developed with 2.14.1)
pip install -e data/raw/abc2027_uwb_train_v1   # official evaluator (package abc2027), from the challenge package
pip install -e .                               # this project (package uwb_falltrack)
```

## Data

The data is not included (CC BY-NC 4.0). Unpack the challenge packages so that these folders exist:

```
data/raw/abc2027_uwb_train_v1/streams/{train,val}/stream_XX.h5, streams_events.csv, streams_composition.csv, src/
data/raw/abc2027_uwb_test_v1/streams/test/stream_XX.h5
```

`UWB_DATA_ROOT` and `UWB_TEST_ROOT` point to other locations. `streams_composition.csv` is only read
during training, to weight hard negatives; it is never a model input.

## Reproduce the submission

The checkpoints are included, so the submitted file can be rebuilt without training:

```bash
python scripts/4_predict.py
```

This runs `saved_models/lightgbm_3layer_refit/` on `data/raw/abc2027_uwb_test_v1/streams/test` and writes
`submissions/final.csv` (81 events), checked with the official validator. About one minute on CPU.

## Pipeline

| Step | Command | What it does | Time (CPU) |
|---|---|---|---|
| 1 | `python scripts/1_preprocess.py` | Preprocesses train, val and test streams into the cache used by steps 2 and 3 | slow the first time; cached streams are skipped |
| 2 | `python scripts/2_train.py` | Trains on the 13 train streams -> `saved_models/lightgbm_3layer/` | ~40 min |
| 3 | `python scripts/3_validate.py` | Scores that model on the 5 val streams with the official evaluator | ~1 min |
| 2b | `python scripts/2_train.py --refit` | Same configuration on all 18 labelled streams -> `saved_models/lightgbm_3layer_refit/` | ~7 min |
| 4 | `python scripts/4_predict.py [--streams DIR] [--model-dir DIR] [--out FILE]` | Detects falls in any folder of streams and writes a submission CSV | ~1 min for the test set |

**Step 4 on other data.** `--streams` takes any folder of `stream_XX.h5` files (`cir` of shape
`(3, T, 368)`, 50 Hz). Each stream is preprocessed on the fly with the normalisation statistics saved in
the model folder (`norm_stats.npz`), so step 4 needs neither the training data nor the cache of step 1.
Stream ids follow the official evaluator: `test_XX` for a folder named `train`, `val` or `test`,
`stream_XX` otherwise.

```bash
python scripts/4_predict.py --streams /path/to/streams/test --model-dir saved_models/lightgbm_3layer_refit --out submissions/final.csv
python scripts/evaluate.py --pred submissions/lightgbm_3layer_val.csv   # score a train or val CSV
```

### 1. Preprocessing

Per stream and radar: frames that repeat the previous one (about 26%, held copies) are replaced by
linear interpolation; background removal by frame difference and by an exponential moving average
residual (τ = 1 s); I/Q amplitude (values `k` and `k + 184` are the I and Q of one range bin); range
bins 4–179 kept and averaged in pairs; `log(x + 1e-7)`. This gives six channels `(6, T, 88)`:
difference and EMA residual for each radar. Per-channel mean and standard deviation are fitted on the
train streams only. Then the model inputs per frame: 142 LightGBM features, six posture-change curves
from the raw amplitude (static range profile a few seconds after versus before), and 20 curves for the
CNNs. No feature uses the absolute range position. Nothing else is fitted, so val and test streams are
processed like train.

### 2. Training

- **Layer 1.** Leave-one-stream-out cross-validation on the training streams gives out-of-fold
  probabilities and the layer-1 threshold (middle of the plateau of mean F1). Training frames are
  sampled at 10 Hz and weighted: falls 50%, hard negatives (joins between recordings, post-fall,
  walking, housework, cooking, putting on a jacket or shoes) 35%, other frames 15%. Flagged falls (low quality, needs review, ignore)
  and frames within 2 s of them are left out.
- **Layers 2 and 3** are trained on the out-of-fold layer-1 output, which is what they see on new
  streams. Layer-2 positives: candidates with tIoU >= 0.1 with an evaluated fall, plus 5 jittered copies
  of each fall; negatives: candidates touching no fall, candidates at a very low threshold, and
  intervals on strong motion or at random at least 3 s from any fall. Layer-3 targets: the distance from
  each candidate edge to the true edge, on out-of-fold candidates and jittered copies of each fall.
- **Keep threshold.** Cross-validation of layers 2 and 3 on train, same plateau rule. Then every layer is
  trained on all training streams. All settings: `src/uwb_falltrack/model_configs/lightgbm_3layer.py`.
- **Refit** (`--refit`). Once the configuration was final, the same steps on all 18 labelled streams,
  with the keep and layer-1 thresholds frozen from the 13-stream model. This is the submitted model; it
  has no validation score.

### Scores

Validation, 5 streams, 67 evaluated falls, flagged falls ignored as on the test set (step 3):

| Model (trained on the 13 train streams) | F1 mean | F1 @0.1 | F1 @0.3 | F1 @0.5 | TP / FP / FN @0.3 |
|---|---|---|---|---|---|
| Layer 1 alone | 0.860 | 0.931 | 0.916 | 0.733 | 60 / 4 / 7 |
| Three layers | **0.877** | 0.954 | 0.892 | 0.785 | 58 / 5 / 9 |

The keep rule (mean of the layer-1 and layer-2 scores) was chosen after looking at validation, so this
score is somewhat optimistic.

## Reproducibility

Seeds are fixed (`SEED = 2027`). Rerunning `2_train.py --refit` on the same machine gave byte-identical
checkpoints and the same `final.csv`. CNN training on CPU may differ slightly across machines or
library versions; an earlier rerun of the 13-stream training gave keep threshold 0.80 instead of 0.75,
the same validation F1 (0.877) and 81 of the 82 test events.

## Layout

```
scripts/
  1_preprocess.py   2_train.py   3_validate.py   4_predict.py   evaluate.py
src/uwb_falltrack/
  config.py                    paths (data, cache, outputs)
  io.py                        streams (.h5) and fall annotations
  preprocess.py                repeated frames, background removal, I/Q amplitude, range crop and pooling, log
  frame_groups.py              activity / join / fall phase of each training frame (hard-negative weights)
  features/                    LightGBM features, posture-change curves, per-stream inputs and cache (store.py)
  models/lightgbm_3layer.py    the three-layer model: training helpers, save / load, detection
  models/gbm_cv.py             layer 1: sampling, weights, leave-one-stream-out cross-validation
  models/layer2_cnn.py         layer 2: CNN, inputs, training
  models/boundary_model.py     layer 3: boundary regressors
  model_configs/lightgbm_3layer.py   every setting of the model
  postprocess.py               probabilities -> events (smoothing, hysteresis), official scoring
  submission.py                submission CSV
saved_models/
  lightgbm_3layer/             trained on the 13 train streams (validation model)
  lightgbm_3layer_refit/       trained on all 18 labelled streams (submitted model)
submissions/
  final.csv                    submitted test predictions
  lightgbm_3layer_val.csv      validation predictions of the 13-stream model
tests/                         pytest
```

Outputs that are not tracked: `data/processed/` and `data/features/` (cache of step 1), `experiments/`
(cross-validation and validation reports).

## Data citation

Please cite the dataset papers listed in `data/raw/abc2027_uwb_train_v1/README.md`.
