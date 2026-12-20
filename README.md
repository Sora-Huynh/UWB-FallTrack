# UWB-FallTrack: three-layer fall detector

Code for the [ABC Challenge 2027 UWB FallTrack](https://sites.google.com/view/abc2027-uwbfalltrack-challenge/the-challenge#h.qs9yvo6sbnah) task: find each fall in a continuous, unsegmented
stream from three UWB radars (50 Hz, 368 range values per frame) and predict its start and end time.
Ranking score: mean event F1 at tIoU 0.1, 0.3 and 0.5.

- Challenge: <https://sites.google.com/view/abc2027-uwbfalltrack-challenge/the-challenge#h.qs9yvo6sbnah>
- Dataset: <https://drive.google.com/drive/folders/1vw3cdnXMdV1sPgLtaf5lIwPpzjyIiVzT>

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

The data is not included (CC BY-NC 4.0). Download the training and test packages from the
[challenge dataset folder](https://drive.google.com/drive/folders/1vw3cdnXMdV1sPgLtaf5lIwPpzjyIiVzT) and unpack them so that these folders exist:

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

### Pipeline diagram

**Step 1: preprocessing and model inputs** (the same code runs inside step 4 for new streams)

```mermaid
flowchart TD
    raw["Raw stream stream_XX.h5<br/>cir (3 radars, T frames, 368 values), 50 Hz"]
    raw --> rep["Repeated frames (about 26%, held copies)<br/>replaced by linear interpolation"]
    rep --> diff["Frame difference<br/>x(t) - x(t-1)"]
    rep --> ema["EMA background residual<br/>x(t) - EMA(x), τ = 1 s"]
    diff --> iq["I/Q amplitude<br/>values k and k+184 -> 184 range bins"]
    ema --> iq
    iq --> crop["Drop edge bins: keep bins 4-179<br/>average pairs -> 88 bins"]
    crop --> logx["log(x + 1e-7)"]
    logx --> chan["6 channels (6, T, 88)<br/>diff r0-r2, EMA r0-r2"]
    chan --> stats["Per-channel mean / std<br/>fitted on the 13 train streams only<br/>saved as norm_stats.npz"]
    chan --> norm["Normalised channels"]
    stats --> norm
    raw --> amp["Raw amplitude, no background removal<br/>same crop and pooling"]
    amp --> post["6 posture-change curves<br/>static profile 2-8 s after vs before<br/>relative change and decorrelation"]
    norm --> base["Per-frame signals per kind (diff, EMA)<br/>activity, peak, spread, spread on all radars,<br/>range-centroid speed, energy, width, radar disagreement"]
    base --> ctx["Context over 0.5-8 s windows<br/>moving mean / max / std, before vs after,<br/>energy area, rise, fall, step"]
    ctx --> gbm["142 LightGBM features per frame<br/>104 + 30 + 6 posture + 2 posture maxima"]
    post --> gbm
    norm --> curves["20 layer-2 curves<br/>mean / max / active share per channel,<br/>motion energy of diff and EMA"]
    gbm --> curves
```

**Step 2: training** (13 train streams; `--refit` runs the same on all 18 labelled streams with the
thresholds frozen)

```mermaid
flowchart TD
    feats["142 features per frame<br/>frame labels: fall 1, non-fall 0, flagged fall masked"]
    feats --> samp["Sample frames at 10 Hz<br/>weights: falls 50%, hard negatives 35%, others 15%<br/>drop frames within 2 s of flagged falls"]
    samp --> cv1["Layer 1: LightGBM, leave one stream out<br/>-> out-of-fold probability for every frame"]
    cv1 --> th1["Layer-1 threshold, for reports only<br/>middle of the plateau of mean F1"]
    samp --> l1["Final layer-1 LightGBM<br/>on all training streams"]
    cv1 --> cand["Candidates from out-of-fold probabilities<br/>smoothing 0.5 s, hysteresis high 0.2 / low 0.1"]
    cand --> s2["Layer-2 samples<br/>positives: tIoU >= 0.1 with a fall, + 5 jittered copies per fall<br/>negatives: candidates touching no fall, candidates at 0.03,<br/>strong-motion and random intervals >= 3 s from any fall"]
    cand --> s3["Layer-3 samples<br/>candidates and copies of each fall with edges jittered by up to 2.5 s<br/>target: distance to the true start and end"]
    s2 --> cv2["Leave-one-stream-out CV of layers 2 and 3<br/>keep threshold: plateau of mean F1 (0.75)"]
    s3 --> cv2
    s2 --> cnn["Layer 2: 3 CNNs (seeds 0, 1, 2)<br/>10 s window at 25 Hz, 26 curves + probability + candidate mask"]
    s3 --> l3["Layer 3: 2 LightGBM regressors<br/>start shift, end shift (Huber)<br/>inputs: probability and energy every 0.1 s within ±3 s of each edge"]
    l1 --> save["saved_models/lightgbm_3layer/ (or _refit/)<br/>layer 1, CNNs, layer-2 normaliser, layer 3,<br/>norm_stats.npz, model.json (thresholds, feature names)"]
    th1 --> save
    cv2 --> save
    cnn --> save
    l3 --> save
```

**Step 4: prediction** (step 3 runs the same on the cached validation streams and scores them)

```mermaid
flowchart TD
    h5["Any folder of stream_XX.h5"] --> pre["Step-1 preprocessing and model inputs<br/>with the saved norm_stats.npz"]
    pre --> p1["Layer 1: fall probability for every frame"]
    p1 --> sm["Smoothing 0.5 s + hysteresis (high 0.2, low 0.1)<br/>merge gaps < 0.8 s, drop events < 0.6 s<br/>-> candidate intervals"]
    sm --> v2["Layer 2: 3 CNNs score each candidate<br/>score = mean(layer-1 peak, CNN probability)"]
    v2 --> keep{"score >= 0.75?"}
    keep -- no --> drop["dropped"]
    keep -- yes --> b3["Layer 3: move start and end (at most ±3 s)<br/>merge overlapping events"]
    b3 --> csv["Submission CSV<br/>stream_id, t_start, t_end, score, t_alarm<br/>checked with the official validator"]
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
UWB-FallTrack/
├── README.md
├── requirements.txt, pyproject.toml
├── scripts/
│   ├── 1_preprocess.py              # step 1: raw streams -> cached channels and model inputs
│   ├── 2_train.py                   # step 2: train (13 streams) or --refit (18 streams)
│   ├── 3_validate.py                # step 3: score a model on the validation streams
│   ├── 4_predict.py                 # step 4: any folder of streams -> submission CSV
│   └── evaluate.py                  # official evaluator on a train or val CSV
├── src/uwb_falltrack/
│   ├── config.py                    # paths (data, cache, outputs)
│   ├── io.py                        # streams (.h5) and fall annotations
│   ├── preprocess.py                # repeated frames, background removal, I/Q amplitude, range crop and pooling, log
│   ├── frame_groups.py              # activity / join / fall phase of each training frame (hard-negative weights)
│   ├── features/
│   │   ├── gbm_features.py          # 142 LightGBM features per frame
│   │   ├── posture.py               # posture-change curves from the raw amplitude
│   │   └── store.py                 # model inputs of a stream: computed from raw, or cached
│   ├── models/
│   │   ├── lightgbm_3layer.py       # the three-layer model: training helpers, save / load, detection
│   │   ├── gbm_cv.py                # layer 1: sampling, weights, leave-one-stream-out cross-validation
│   │   ├── layer2_cnn.py            # layer 2: CNN, inputs, training
│   │   └── boundary_model.py        # layer 3: boundary regressors
│   ├── model_configs/
│   │   └── lightgbm_3layer.py       # every setting of the model
│   ├── postprocess.py               # probabilities -> events (smoothing, hysteresis), official scoring
│   └── submission.py                # submission CSV
├── saved_models/
│   ├── lightgbm_3layer/             # trained on the 13 train streams (validation model)
│   └── lightgbm_3layer_refit/       # trained on all 18 labelled streams (submitted model)
├── submissions/
│   ├── final.csv                    # submitted test predictions
│   └── lightgbm_3layer_val.csv      # validation predictions of the 13-stream model
├── tests/                           # pytest
└── data/                            # not tracked
    ├── raw/                         #   challenge packages
    ├── processed/                   #   (6, T, 88) channels and norm_stats.npz (step 1)
    └── features/                    #   model inputs per stream (step 1)
```

Outputs that are not tracked: `data/processed/` and `data/features/` (cache of step 1), `experiments/`
(cross-validation and validation reports).

## Data citation

Please cite the dataset papers listed in `data/raw/abc2027_uwb_train_v1/README.md`.
