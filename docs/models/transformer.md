# Compact Transformer — Tai Nguyen Thanh

This page documents the implementation, the completed `run_01` experiment, and how to inspect
its results. It uses the shared modeling protocol without changing shared project files.

## Files

| File | Purpose |
|---|---|
| `src/uwb_falltrack/models/transformer.py` | Model and masked loss |
| `src/uwb_falltrack/model_configs/transformer.py` | Model-specific settings |
| `src/uwb_falltrack/models/transformer_workflow.py` | Training, selection, inference and scoring |
| `scripts/transformer/train.py` | Training entry point and OOF aggregation |
| `scripts/transformer/predict.py` | Prediction entry point |
| `tests/test_transformer.py` | Model and pipeline tests |
| `notebooks/modeling/03_transformer.ipynb` | Tables, learning curves and score plots |
| `report/modeling/transformer.md` | Detailed methodology and results report |

The detailed report was delivered as `Transformer_Methodology_Results_EN.md`.
Place that file at `report/modeling/transformer.md` if using the layout above.
It is separate from this implementation guide.

## Completed experiment

The 13 submitted manifests cover all folds, with ten fit streams, two tuning streams and
one held-out scoring stream per fold. Configurations, protocol and recorded source hashes
match across folds. Summed per-fold counts agree with the pooled OOF report.
This was a consistency check of reported outputs, not a fresh evaluation of prediction CSVs.

| tIoU | TP | FP | FN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 172 | 20 | 14 | 0.8958 | 0.9247 | 0.9101 |
| 0.3 | 164 | 28 | 22 | 0.8542 | 0.8817 | 0.8677 |
| 0.5 | 143 | 49 | 43 | 0.7448 | 0.7688 | 0.7566 |
| 0.7 | 77 | 115 | 109 | 0.4010 | 0.4140 | 0.4074 |

**Pooled OOF F1 mean at tIoU 0.1/0.3/0.5: 0.844797.** This is not frame accuracy.
At tIoU 0.3, false alarms are 4.529/hour, with median absolute start/end errors of
0.30/0.32 s. The evaluator excludes 173 flagged falls; 186 falls are evaluable.
These are internal training-stream development results, not official test scores.

The run used an RTX 5070 Laptop GPU, Python 3.12.10 and PyTorch 2.7.1+cu128.
The model has 348,232 parameters. Total fit+tune time was 2,196.66 s (36.61 min),
and total inference on loaded held-out feature streams was 8.273 s.
Per-fold peak CUDA tensor allocation was 100.96–115.16 MiB. End-of-run process RSS
was 2,372.71–4,366.52 MiB; this is not peak RAM. CUDA allocated memory is not total
VRAM from nvidia-smi. Initial raw-data preprocessing is excluded from these timings.

## View the completed results

Keep the original run folder at:

```text
experiments/transformer/run_01/
    official_report_oof.json
    predictions_train_oof.csv
    completed_streams.json
    fold_00/
    ...
    fold_12/
```

Open `notebooks/modeling/03_transformer.ipynb`, select the `.venv312` kernel and run all cells.
The notebook already points to `run_01`. Change `FOLD = 0` to inspect another fold.
Summary tables need all 13 manifests/reports and the pooled report. Learning curves need
`history.json`. Score plots need the selected fold's `.npy` scores, prediction CSV and
original `streams_events.csv`. Optional missing plots are skipped with an explanation.
The notebook does not retrain or select new thresholds.

## Architecture

Input is `(B, 6, 1280, 88)` at 50 Hz. Normalize unscaled feature caches using statistics
from the ten fit streams of each fold only. Never use the global `norm_stats.npz` for OOF.

Eight frames are concatenated into a 4,224-value patch and projected to 64 dimensions,
producing 160 tokens per 25.6 s window. Learned positional embeddings encode order.
Two independent Transformer encoder layers use four heads, feedforward width 128,
GELU, pre-layer normalization and dropout 0.1. Attention sees past and future context.

Each token is projected into Query, Key and Value vectors. Query–Key similarity determines
weights for combining Value vectors across the window. Encoder output remains a vector;
a final head produces eight logits per token, restoring 1,280 separate frame outputs.
Sigmoid is applied once. Eight-frame patches do not force boundaries onto a 0.16 s grid.

Padding masks use actual frame lengths. Flagged frames remain visible input context,
but labels `-1` are excluded from weighted BCE. Fit-label positive weight is capped at 20.
Training retains all fit windows and shuffles their order without resampling tune/test.

## Training and selection

Defaults: seed 42, batch size 8, AdamW learning rate 0.0003, weight decay 0.01,
gradient clip 1, at most 20 epochs, patience 5. Training uses CUDA mixed precision;
inference uses float32. Every fold starts with a fresh model and optimizer.

Only the two tune streams select checkpoint and high threshold, using pooled official
event F1. The threshold grid is 0.05–0.95 in steps of 0.05. Score ties choose the higher
threshold; epoch ties retain the earlier checkpoint. The held-out stream is loaded only
after selection. No extra fitting on tune streams occurs before held-out scoring.

The shared stitch rule keeps window centres rather than averaging overlapping outputs.
Post-processing smooths 25 frames, uses low/high ratio 0.5, merges gaps shorter than
0.8 s, and retains intervals at least 0.6 s long. Event scoring uses the official
`abc2027.evaluate` package with flagged events ignored.

## Commands for reproduction

Run from the project root with `.venv312` active. The completed `run_01` does not need
retraining to inspect it. Use a new run directory for any fresh experiment.

```powershell
python -m pip install -e .
python -m pytest tests/test_transformer.py -q
```

A two-epoch pipeline trial, using a new directory:

```powershell
python scripts/transformer/train.py --fold 0 --epochs 2 --device cuda --run-dir experiments/transformer/smoke_02
```

A fresh full 13-fold run:

```powershell
python scripts/transformer/train.py --all-folds --device cuda --run-dir experiments/transformer/run_02
```

Rebuild OOF aggregation from the existing completed fold outputs:

```powershell
python scripts/transformer/train.py --aggregate-only --run-dir experiments/transformer/run_01
```

Training refuses to overwrite an existing fold directory. To recover an interrupted run,
retain completed folds, move the interrupted fold folder aside, then run `--fold N`
with the original configuration and run directory. Aggregate only after all 13 finish.
The aggregate command checks matching configs and source hashes. It pools predictions
and calls the official evaluator; it does not average stream F1 or retune thresholds.

`predict.py` supports the held-out train stream and separate val/test inference using a
fold checkpoint. That checkpoint was fitted on ten streams; it is not a final model
refitted on all 13. The final refit and threshold policy remain a separate team decision.
Each val/test file is processed independently, with no repeated-content matching.

## Outputs

Each `fold_XX/` contains `best.pt`, `norm.npz`, `history.json`, `manifest.json`,
`best_tune_report.json`, `predictions_tune.csv`, `scores_train_XX.npy`,
`predictions_test.csv` and `official_report.json`. Here, `test` means the held-out
role within train, not the official competition test set.

Manifests record the split, seed, configuration, hashes, selected epoch/threshold,
class counts, device and timing/memory fields. Keep checkpoints and caches locally.
Commit model code, settings, scripts, tests, a notebook without large outputs, and
compact documentation/report files on `tai/transformer`; open the PR into `develop`.

## Remaining report requirements

The existing summary supports methodology, aggregate/per-stream results and compute cost.
It cannot yet establish a gain over GRU: matching GRU outputs have not been supplied.
Short-fall recall and verified ADL/join FP examples need individual predictions,
annotations/composition and score curves. A decrease at stricter tIoU suggests a
localization limitation but does not prove that eight-frame patching caused it.

Assign frame-score FP groups using the peak of the same smoothed score used for event
extraction. Normalize join false alarms against time near joins. Include correct
examples and missed falls where present. Do not infer categories from summary counts.

The method is offline. Default `t_alarm` equals predicted interval start and does not
measure online alarm latency. Reused ADL source recordings limit stream independence.
OOF-driven design changes are development decisions, and the team's validation set
has previously been examined. No independent test or real-world performance is claimed.
