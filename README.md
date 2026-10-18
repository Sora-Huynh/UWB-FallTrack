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

## Progress and data findings

See [NOTES.md](NOTES.md) for the work log, data findings (repeated frames, I/Q layout, segment joins) and open questions.

## Citation

Please cite the dataset papers listed in `data/raw/abc2027_uwb_train_v1/README.md`.
