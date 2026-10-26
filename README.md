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
├── src/uwb_falltrack/              # Python package (pip install -e .)
│   ├── config.py                   # shared paths (data, protocol, outputs); read them from here, not from __file__
│   ├── model_configs/<name>.py     # settings of ONE model, created on that model's branch
│   ├── io.py                       # streams (.h5) and fall annotations
│   ├── preprocess.py               # repeated frames, background removal, I/Q amplitude, range crop, log
│   ├── modeling.py                 # shared protocol: folds, labels, fold normalisation, caches
│   ├── windows.py, postprocess.py, submission.py
│   ├── models/<name>.py            # model code, one module (or package) per model
│   └── analysis*.py                # confusion analysis (notebooks/confusion_analysis)
├── configs/modeling/               # shared protocol: protocol.yaml, splits.json
├── scripts/                        # preprocess.py, prepare_modeling.py, check_modeling_protocol.py, evaluate.py
│   └── <name>/                     # a model's own entry points (train, validate, predict, research)
├── docs/                           # modeling_protocol.md, model_development_plan.md, models/<name>.md
├── notebooks/                      # data_preprocessing/, confusion_analysis/, one folder per later stage
├── report/                         # internal write-ups
├── tests/                          # pytest
├── data/                           # not tracked
│   ├── raw/abc2027_uwb_train_v1/   #   streams/{train,val}, streams_events.csv, streams_composition.csv, src/ (abc2027)
│   ├── raw/abc2027_uwb_test_v1/    #   streams/test
│   ├── processed/                  #   (6, T, 88) unscaled log amplitudes per stream
│   ├── features/<name>/            #   model-specific feature caches
│   └── interim/                    #   caches of the confusion analysis
├── saved_models/<name>/            # exported model of each model (tracked when small)
├── experiments/<name>/             # runs, logs and reports (not tracked)
└── submissions/<name>_<split>.csv  # submission files
```

**Config.** Shared settings live in two places: paths in `src/uwb_falltrack/config.py` (`UWB_DATA_ROOT` and `UWB_TEST_ROOT` move the raw data), and the protocol (seed, folds, channels, windows, labels, post-processing) in `configs/modeling/`. Preprocessing settings stay in `preprocess.py`, because cached features are checked against a hash of that file.

**One model per branch.** Each model gets a short `<name>` (e.g. `lightgbm_3layer`, `gru`, `transformer`, `linear_svm`) and only *adds* files named after it: `model_configs/<name>.py` for its settings, `models/<name>.py` for its code, `scripts/<name>/` for its commands, `docs/models/<name>.md` for how to run it and its results. Outputs go to `config.model_dirs("<name>")` (`saved_models/<name>/`, `experiments/<name>/`, `data/features/<name>/`, `submissions/<name>_test.csv`). Shared files (`config.py`, `configs/modeling/`, `modeling.py`, this README) change only through their own PR, so model branches merge into `develop` without conflicts.

## LightGBM three-layer model (this branch)

The chosen model of this branch is documented in [docs/models/lightgbm_3layer.md](docs/models/lightgbm_3layer.md): settings in `src/uwb_falltrack/model_configs/lightgbm_3layer.py`, commands in `scripts/lightgbm_3layer/`, exported model in `saved_models/lightgbm_3layer/`.

```bash
python scripts/lightgbm_3layer/run_preprocessing.py
python scripts/lightgbm_3layer/train.py
python scripts/lightgbm_3layer/validate.py
python scripts/lightgbm_3layer/predict.py
```

## Evaluate

```bash
python scripts/evaluate.py --pred submissions/lightgbm_3layer_val.csv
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
| Three-layer model: training, export, validation, test prediction | done (`scripts/lightgbm_3layer/train.py`, `validate.py`, `predict.py`) |

## Citation

Please cite the dataset papers listed in `data/raw/abc2027_uwb_train_v1/README.md`.
