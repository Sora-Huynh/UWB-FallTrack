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

The challenge rules forbid using the original LIARA recordings; ask the organisers before using `segments/`.

## Layout

```
src/uwb_falltrack/   io.py, preprocess.py, windows.py, models/, postprocess.py, submission.py
scripts/             train.py, predict.py, evaluate.py
configs/             one YAML per experiment
notebooks/           data_preprocessing/ (one notebook per preprocessing step, 05 = summary); later stages get their own folder
experiments/         checkpoints, logs, reports (not tracked)
submissions/         submitted CSVs
```

## Preprocess

```bash
python scripts/preprocess.py
```

Writes `data/processed/<stream_id>.npy`, shape `(6, T, 88)` float32, for every train and val stream: repeated-frame interpolation, then frame difference and EMA residual (τ = 1 s), I/Q amplitude, range bins 4–179 averaged in pairs, `log(x + 1e-7)`; channels are `diff_r0..r2, ema_r0..r2`. Per-channel normalisation statistics are fitted on train only (`norm_stats.npz`) and applied by `load_features`. Settings are saved in `params.json`. About 3 GB in total.

## Evaluate

```bash
python scripts/evaluate.py --pred data/raw/abc2027_uwb_train_v1/sample_submission.csv
```

Scores only the chosen split (`--split val` by default) with low-quality and `needs_review` falls ignored, as on the official test. The command in the challenge README scores train and val together and under-reports validation scores.

| Method | Val F1 mean | F1 @0.1 / 0.3 / 0.5 |
|---|---|---|
| Energy baseline (organisers) | 0.315 | 0.358 / 0.338 / 0.249 |

## Data findings

Measured on the published train and validation streams.

**Repeated frames.** About 26% of frames (26.0 / 26.3 / 26.4% for radars 0/1/2 on `val_01`) are exact copies of the previous frame. Consecutive real frames share at most 2 of 368 values, and no pair shares 3–367, so these are held copies rather than coincidences. Repeats are spaced mostly 2–4 frames apart and occur on all three radars at once. This is consistent with radars captured synchronously at about 37 Hz and placed on the 50 Hz grid by holding the last frame. Preprocessing replaces held frames by linear interpolation.

**I/Q layout.** The 368 values per frame are the I and Q components of 184 range bins: value `k` and value `k+184` belong to the same bin. Evidence: the motion profiles of both halves overlap (r = 0.63–0.96, lowered only by an edge spike at position 183); over time `k` and `k+184` are uncorrelated (median r = −0.005) while neighbouring positions are not (0.77), with equal energy; the complex signal `I + jQ` rotates in a definite direction, with the spectral asymmetry peaking exactly at offset 184 (0.27 against 0.06 when pairing two radars); three neighbouring bins rotate the same way in 71% of windows (25% by chance); and the rotation direction follows the direction of movement in range with the same sign on all radars (r = −0.26 to −0.48 on `val_01` and `val_03`, controls ≈ 0). Which half is I and which is Q is unknown; it does not affect the amplitude.

**Edge bins.** Range bins 0–3 are irregular and bin 183 shows a jump in motion on all three radars; they are dropped.

**Segment joins.** Streams are concatenations of separate recordings with different static backgrounds. An EMA background residual jumps at each join and decays over several seconds, which looks like an event; frame differencing reacts for a single frame only.

**Static shortcut.** As the organisers note, falls were recorded on mats at three fixed positions, so the static profile after a fall is itself informative.

### Background removal

Frame-level AUC of per-frame motion energy (sum of squares over radars and bins) against fall frames, flagged falls excluded. No model is trained here; this ranks how much fall information each input carries, and is not the event-level score.

| Input | Train raw | Train 0.5 s smoothed | Val raw | Val 0.5 s smoothed |
|---|---|---|---|---|
| EMA residual, τ = 1 s | 0.879 | 0.889 | 0.903 | 0.915 |
| EMA residual, τ = 2 s | – | 0.873 | – | 0.908 |
| EMA residual, τ = 3 s | – | 0.870 | – | 0.909 |
| Frame difference | 0.780 | 0.930 | 0.794 | 0.961 |
| Frame difference + repeated-frame interpolation | **0.910** | 0.929 | **0.938** | **0.962** |

Frame differencing beats every EMA variant on all 18 streams once smoothed. Longer EMA time constants do worse because the residual keeps a tail after the person is lying still, which is labelled as non-fall. Interpolating repeated frames removes the sawtooth in raw differences; smoothing hides most of that effect, but models that see raw frames still benefit.

Current choice: frame difference (main) and EMA τ = 1 s (posture change), both after interpolation.

## Status

| Component | State |
|---|---|
| Data loading, submission I/O, split-aware evaluator | done |
| Preprocessing: repeated-frame interpolation, background removal | done |
| Preprocessing: I/Q amplitude, range pooling, log + normalisation, cached features | done |
| Confusion analysis: what looks like a fall (plan and assignment: `docs/confusion_analysis_plan.md`) | in progress |
| Windowing, post-processing (frame scores → events), first event-level score | to do |
| Model training and prediction | to do |

## Citation

Please cite the dataset papers listed in `data/raw/abc2027_uwb_train_v1/README.md`.
