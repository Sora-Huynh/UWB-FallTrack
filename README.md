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
notebooks/           exploration and error analysis
experiments/         checkpoints, logs, reports (not tracked)
submissions/         submitted CSVs
```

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

**Likely I/Q layout (unconfirmed).** The 368 values per frame behave like I and Q of 184 range bins: the motion profiles of bins 0–183 and 184–367 match (r = 0.69–0.96), bins `k` and `k+184` are uncorrelated (r ≈ 0), and both halves carry the same energy. Not yet used in the code.

**Segment joins.** Streams are concatenations of separate recordings with different static backgrounds. An EMA background residual jumps at each join and decays over several seconds, which looks like an event; frame differencing reacts for a single frame only.

**Static shortcut.** As the organisers note, falls were recorded on mats at three fixed positions, so the static profile after a fall is itself informative.

### Background removal

Frame-level AUC of per-frame motion energy (sum of squares over radars and bins) against fall frames, flagged falls excluded. No model is trained here; this ranks how much fall information each input carries, and is not the event-level score.

| Input | Train raw | Train 0.5 s smoothed | Val raw | Val 0.5 s smoothed |
|---|---|---|---|---|
| EMA residual, τ = 1 s | 0.879 | 0.889 | 0.903 | 0.915 |
| EMA residual, τ = 2 s | – | 0.873 | – | 0.908 |
| EMA residual, τ = 3 s | – | 0.870 | – | 0.909 |
| Frame difference | 0.779 | 0.930 | 0.790 | 0.961 |
| Frame difference + repeated-frame interpolation | **0.910** | 0.929 | **0.938** | **0.962** |

Frame differencing beats every EMA variant on all 18 streams once smoothed. Longer EMA time constants do worse because the residual keeps a tail after the person is lying still, which is labelled as non-fall. Interpolating repeated frames removes the sawtooth in raw differences; smoothing hides most of that effect, but models that see raw frames still benefit.

Current choice: frame difference (main) and EMA τ = 1 s (posture change), both after interpolation.

## Status

| Component | State |
|---|---|
| Data loading, submission I/O, split-aware evaluator | done |
| Preprocessing: repeated-frame interpolation, background removal | done |
| Preprocessing: I/Q amplitude, range pooling, log + normalisation, cached features | to do |
| Windowing, post-processing (frame scores → events), first event-level score | to do |
| Model training and prediction | to do |

## Citation

Please cite the dataset papers listed in `data/raw/abc2027_uwb_train_v1/README.md`.
