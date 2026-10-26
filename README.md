# UWB-FallTrack
ABC Challenge 2027 – UWB FallTrack: Using Ultra-Wideband Radar to Detect and Localize Falls in Continuous Streams

Detect each fall in a continuous, unsegmented stream from three wall-mounted XeThru X4M200 UWB radars (50 Hz, 368 range bins) and predict its start and end time. Ranking score: mean event F1 at tIoU 0.1, 0.3 and 0.5.

## Setup

Python 3.10+ (developed on 3.12).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e data/raw/abc2027_uwb_train_v1   # official evaluator and baselines (package abc2027)
pip install -e .                               # this project (package uwb_falltrack)
```

PyTorch is not pinned: install the build matching your GPU from https://pytorch.org.

## Data

Download `abc2027_uwb_train_v1.zip` (~8.2 GB, CC BY-NC 4.0) from the challenge website and unpack it into `data/raw/`, so that `data/raw/abc2027_uwb_train_v1/streams/` exists. Set `UWB_DATA_ROOT` to use another location. `data/` is not tracked by Git.

| File | Content |
|---|---|
| `streams/{train,val}/stream_XX.h5` | `cir` `(3, T, 368)` float32, `t` seconds, `radar_serials` |
| `streams_events.csv` | 478 annotated falls: `stream_id`, `t_start`, `t_end`, `quality`, `needs_review`, ... |
| `streams_composition.csv` | source segments behind each train/val stream |

The challenge rules forbid using the original LIARA recordings; ask the organisers before using `segments/`. The project needs only `streams/`, the CSV files, `sample_submission.csv` and `src/` + `pyproject.toml` (the `abc2027` evaluator); the zip, `segments/` and the organisers' notebooks and outputs can be deleted. Unpack the test package into `data/raw/abc2027_uwb_test_v1/`.

## Project structure

```
UWB-FallTrack/
├── src/uwb_falltrack/          # Python package (pip install -e .)
│   ├── config.py               # ALL paths and settings of the chosen model: edit here, not in scripts
│   ├── io.py                   # read streams (.h5) and fall annotations
│   ├── preprocess.py           # repeated frames, background removal, I/Q amplitude, range crop, log
│   ├── features/               # gbm_features.py (LightGBM features), posture.py, edge_curves.py,
│   │                           # store.py (read/write the feature caches in data/features/)
│   ├── models/                 # gbm_cv.py (layer 1), layer2_cnn.py, boundary_model.py (layer 3),
│   │                           # three_layer.py (the chosen detector: train/save/load/detect), boundaries.py
│   ├── postprocess.py          # probabilities -> events (hysteresis), official scoring
│   ├── windows.py, submission.py
│   └── analysis*.py            # confusion analysis (notebooks/confusion_analysis)
├── scripts/
│   ├── run_preprocessing.py    # 1. raw streams -> data/processed + data/features (train, val, test)
│   ├── train.py                # 2. train on the 13 train streams -> saved_models/main/
│   ├── validate.py             # 3. load saved_models/main/ -> score the 5 val streams
│   ├── predict.py              # 4. load saved_models/main/ -> submissions/test_main.csv
│   ├── evaluate.py             # score any submission CSV on one split
│   └── research/               # experiments behind the choices (cv_gbm, layer2_cv, seeds, tables, ...)
├── saved_models/main/          # exported model (tracked): layer1_lgbm.txt, layer2_cnn.pt, layer2_norm.npz,
│                               # layer3_start.txt, layer3_end.txt, model.json (thresholds, feature names)
├── data/                       # not tracked
│   ├── raw/abc2027_uwb_train_v1/   # streams/{train,val}, streams_events.csv, streams_composition.csv, src/ (abc2027)
│   ├── raw/abc2027_uwb_test_v1/    # streams/test
│   ├── processed/              # <stream>.npy (6, T, 88), norm_stats.npz (train only), params.json
│   ├── features/               # gbm/ (T, 142) + names.json, posture/ (T, 6), cnn_curves/ (20, T)
│   └── interim/                # caches of the confusion analysis (notebooks 02-03)
├── experiments/                # research outputs, not tracked; main/ = train CV and val reports of the chosen model
├── submissions/                # val_main.csv, test_main.csv
├── notebooks/                  # data_preprocessing/, confusion_analysis/, modeling/model_report.ipynb
├── report/  docs/              # internal write-ups
└── tests/                      # pytest
```

Paths and settings live in `src/uwb_falltrack/config.py`; scripts and notebooks import them (`from uwb_falltrack import config`). `UWB_DATA_ROOT` and `UWB_TEST_ROOT` move the raw data elsewhere.

## Pipeline

```bash
python scripts/run_preprocessing.py   # slow the first time; streams already cached are skipped
python scripts/train.py               # ~40 min on CPU; writes saved_models/main/
python scripts/validate.py            # val scores of the saved model -> experiments/main/val_report.json
python scripts/predict.py             # test submission -> submissions/test_main.csv
```

**1. Preprocessing** (`run_preprocessing.py`). Per stream: repeated-frame interpolation, then frame difference and EMA residual (τ = 1 s), I/Q amplitude, range bins 4–179 averaged in pairs, `log(x + 1e-7)`; channels `diff_r0..r2, ema_r0..r2` -> `data/processed/<stream>.npy` `(6, T, 88)`. Per-channel normalisation statistics are fitted on train only (`norm_stats.npz`). Then the model features: posture-change curves from the raw amplitude, 142 LightGBM features per frame (v3) and the 20 layer-2 curves -> `data/features/`. Nothing else is fitted, so val and test are processed like train.

**2. Training** (`train.py`, 13 train streams only). Layer 1 LightGBM (run R8): leave-one-stream-out CV gives out-of-fold probabilities and its threshold, then the final model on all 13 streams. Layers 2 (3 CNNs) and 3 (boundary regressors) are trained on the out-of-fold layer-1 output; their CV chooses the keep threshold (mean of layer-1 peak and layer-2 probability), then they are trained on all 13 streams. Everything is saved to `saved_models/main/`. The committed `saved_models/main/` is the original run (CNNs of `experiments/layer2_R8_posture`, keep threshold 0.75; see `model.json`). CNN training on CPU is not bit-reproducible, so rerunning `train.py` gives a close but not identical model (one rerun: keep threshold 0.80, same val F1 0.877, 81 of the 82 test events).

**3. Validation** (`validate.py`). Loads the saved model, nothing is refitted, and scores the 5 val streams with the official evaluator, flagged falls ignored. Note: the keep rule (`KEEP_SCORE = "mean"`) was chosen after looking at validation, so the val score is optimistic (see `scripts/research/layer2_cv.py`).

**4. Test** (`predict.py`). Same model on `data/raw/abc2027_uwb_test_v1`; the CSV is checked with the official validator.

## Evaluate

```bash
python scripts/evaluate.py --pred submissions/val_main.csv
```

Scores only the chosen split (`--split val` by default) with low-quality and `needs_review` falls ignored, as on the official test. The command in the challenge README scores train and val together and under-reports validation scores.

| Method (val, 67 evaluated falls) | F1 mean | F1 @0.1 / 0.3 / 0.5 |
|---|---|---|
| Energy baseline (organisers) | 0.315 | 0.358 / 0.338 / 0.249 |
| LightGBM R8 alone | 0.860 | 0.931 / 0.916 / 0.733 |
| Chosen: three layers (R8 + CNN + boundaries) | 0.877 | 0.954 / 0.892 / 0.785 |

## Data findings

**Data rule.** Every design choice is made on the 13 training streams only; the 5 validation streams are kept for the final evaluation. Comparisons use all training streams; detailed checks use the two training streams where repeated frames are worst, `train_02` (longest runs) and `train_04` (most copies), chosen by ranking all 13 streams on three repetition measures. The switch from earlier validation-based checks is recorded in `docs/train_only_redesign.md`; no choice changed.

**Repeated frames.** About 26% of frames (24.2–28.0% per training stream and radar) are exact copies of the previous frame. Consecutive real frames share at most 3 of 368 values, and no pair shares 4–367, so these are held copies rather than coincidences. The share is 24.2–28.0% on every training stream and radar (mean 26.3%), so it is a property of the recording system, not of particular streams. Most copies are single frames, but runs reach 74 frames (about 1.5 s, `train_02`). Repeats are spaced mostly 2–4 frames apart and occur on all three radars at once. This is consistent with radars captured synchronously at about 37 Hz and placed on the 50 Hz grid by holding the last frame. Preprocessing replaces held frames by linear interpolation.

**I/Q layout.** The 368 values per frame are the I and Q components of 184 range bins: value `k` and value `k+184` belong to the same bin. Evidence on `train_02` and `train_04`: the motion profiles of both halves overlap (r = 0.64–0.98, lowered only by an edge spike at position 183); over time `k` and `k+184` are uncorrelated (median r ≈ −0.005) while neighbouring positions are not (0.77), with equal energy; the complex signal `I + jQ` rotates in a definite direction, with the spectral asymmetry peaking exactly at offset 184 (0.282 against 0.059 when pairing two radars); three neighbouring bins rotate the same way in 71% of windows (25% by chance); and the rotation direction follows the direction of movement in range with the same sign on all radars (r = −0.20 to −0.48, controls between −0.11 and +0.08). Which half is I and which is Q is unknown; it does not affect the amplitude.

**Edge bins.** Range bins 0–3 are irregular and bin 183 shows a jump in motion on all three radars (4–6 times bins 176–180); they are dropped.

**Segment joins.** Streams are concatenations of separate recordings with different static backgrounds. An EMA background residual jumps at each join and decays over several seconds, which looks like an event; frame differencing reacts for a single frame only. Around the 17 evaluated falls of `train_02`, the join peak exceeds the fall peak in 16 cases with the EMA (τ = 1 s) and 1 with the frame difference.

**Static shortcut.** As the organisers note, falls were recorded on mats at three fixed positions, so the static profile after a fall is itself informative.

### Background removal

Frame-level AUC of per-frame motion energy (sum of squares over radars and bins) against fall frames, flagged falls excluded. No model is trained here; this ranks how much fall information each input carries, and is not the event-level score.

| Input (13 training streams) | Raw | 0.5 s smoothed |
|---|---|---|
| EMA residual, τ = 1 s | 0.879 | 0.889 |
| EMA residual, τ = 2 s | – | 0.873 |
| EMA residual, τ = 3 s | – | 0.870 |
| Frame difference | 0.780 | **0.930** |
| Frame difference + repeated-frame interpolation | **0.910** | 0.929 |

Frame differencing beats every EMA variant on each of the 13 training streams once smoothed. Longer EMA time constants do worse because the residual keeps a tail after the person is lying still, which is labelled as non-fall. Interpolating repeated frames removes the sawtooth in raw differences; smoothing hides most of that effect. Whether interpolation helps models that see raw frames is still to be tested at event level.

Current choice: frame difference (main) and EMA τ = 1 s (posture change), both after interpolation.

## Confusion analysis

Stage 01 uses motion energy after repeated-frame interpolation and 0.5 s smoothing. Each of 13 leave-one-stream-out folds fits its threshold on valid fall frames from the other 12 training streams. OOF frame recall is 89.96%, while mean event F1 is 0.2004 with 147.53 false alarms per hour. This is an internal training analysis: reused ADL source recordings limit independence between streams.

Run `python -m uwb_falltrack.analysis_scores`, then open [notebook 01](notebooks/confusion_analysis/01_fall_likeness.ipynb). Results are written to `experiments/fall_likeness_train_only/`. The [Vietnamese analysis](report/fall_likeness_vi.md) explains the evidence, method and limitations; its main section and appendix are included in [the shared report source](report/report_vi.tex). To regenerate the Markdown, LaTeX, figures and standalone PDF, install `report/requirements_fall_likeness.txt` and run `python report/make_fall_likeness_report.py`.

## Status

| Component | State |
|---|---|
| Data loading, submission I/O, split-aware evaluator | done |
| Preprocessing: repeated-frame interpolation, background removal | done |
| Preprocessing: I/Q amplitude, range pooling, log + normalisation, cached features | done |
| Confusion analysis: groups and energy-based confusion (steps 00–01) | implemented; review pending; later steps in progress |
| Energy-score post-processing and internal event-level evaluation | implemented in confusion analysis |
| Three-layer model: training, export, validation, test prediction | done (`scripts/train.py`, `validate.py`, `predict.py`) |

## Citation

Please cite the dataset papers listed in `data/raw/abc2027_uwb_train_v1/README.md`.
