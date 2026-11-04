# Standalone CNN-BiLSTM (`cnn_lstm`) — Nguyen Cong Tiep

This document describes the standalone frame-level **CNN-BiLSTM** (`FallCNNBiLSTM`) model implemented under the shared modeling protocol (`configs/modeling/protocol.yaml` and `configs/modeling/splits.json`), completely independent of the 3-layer LightGBM pipeline.

## Files

| File | Purpose |
|---|---|
| `src/uwb_falltrack/models/cnn_lstm.py` | `FallCNNBiLSTM` architecture and `masked_bce` loss |
| `src/uwb_falltrack/model_configs/cnn_lstm.py` | Model hyperparameters and RTX 4060 training config |
| `src/uwb_falltrack/models/cnn_lstm_workflow.py` | 13-fold CV training, threshold tuning, OOF aggregation and inference |
| `scripts/cnn_lstm/train.py` | CLI entry point for single-fold / all-folds training and OOF aggregation |
| `scripts/cnn_lstm/predict.py` | CLI entry point for held-out train, val, or test inference |
| `tests/test_cnn_lstm.py` | Unit tests for model shapes, padding isolation, and workflow |

## Architecture (`FallCNNBiLSTM`)

- **Input**: `(B, 6, 1280, 88)` at 50 Hz (25.6 s windows, 6 radar channels `diff_r0..2, ema_r0..2`, 88 range bins), normalized strictly using statistics fitted on the 10 fit streams of the active fold.
- **Stage 1 — Spatial Range-Channel Stem**:
  - Concatenates the `6 × 88 = 528` channel-range values per frame and projects them to `cnn_channels = 96` with `LayerNorm`, `GELU`, and dropout (`0.15`).
- **Stage 2 — Multi-Scale Residual Dilated 1D-CNN Backbone**:
  - Three mask-aware `ResidualDilatedConv1d` blocks (`kernel_size = 5`, dilations `1, 2, 4`) extract multi-scale local temporal patterns (sharp impact spikes at 0.1 s, rapid fall descent at 0.2 s, and posture transition at 0.4 s) at full 50 Hz frame resolution.
  - Pre-activation `LayerNorm` and explicit valid-frame masking prevent padded tail frames from leaking across convolution boundaries.
- **Stage 3 — Packed 2-Layer Bidirectional LSTM (`BiLSTM`)**:
  - A 2-layer bidirectional LSTM (`hidden_size = 64` per direction, `128` total) models long-range bidirectional temporal context across the 25.6 s window (distinguishing pre-fall walking/ADL, impact, and post-fall stillness).
  - Uses `pack_padded_sequence` / `pad_packed_sequence` so padded frames never enter the recurrence or affect backward hidden states.
- **Stage 4 — Dual-Path Fusion & Frame Head**:
  - Concatenates fine-grained local CNN features (`96` dims) with global BiLSTM context (`128` dims) into a `224`-dim representation, followed by `LayerNorm -> Linear(224, 96) -> GELU -> Dropout -> Linear(96, 1)` to output exact frame-level logits `(B, 1280)`.

## RTX 4060 GPU Optimizations

1. **TensorFloat-32 (TF32) & Mixed Precision (AMP FP16)**:
   - Enables Ada Lovelace Tensor Core acceleration (`allow_tf32 = True`) and `torch.autocast(device_type="cuda", dtype=torch.float16)` with `GradScaler` during training and stream inference.
2. **Fused CUDA AdamW & Cosine Annealing LR**:
   - Uses `torch.optim.AdamW(..., fused=True)` on CUDA to execute weight updates in a single fused kernel, paired with `CosineAnnealingLR`.
3. **Pinned Memory & Non-Blocking Transfers**:
   - `DataLoader(..., pin_memory=True)` combined with `.to(device, non_blocking=True)` and contiguous CuDNN LSTM weights (`flatten_parameters()`).

## Commands

Run from the project root with `.venv` active:

```powershell
# 1. Run unit tests
.\.venv\Scripts\python.exe -m pytest tests/test_cnn_lstm.py -q

# 2. Smoke test on fold 0 (2 epochs)
.\.venv\Scripts\python.exe scripts/cnn_lstm/train.py --fold 0 --epochs 2 --device cuda --run-dir experiments/cnn_lstm/smoke_01

# 3. Train a single fold (full 20 epochs with patience 5)
.\.venv\Scripts\python.exe scripts/cnn_lstm/train.py --fold 0 --device cuda --run-dir experiments/cnn_lstm/run_01

# 4. Train all 13 folds and automatically compute pooled OOF F1 report
.\.venv\Scripts\python.exe scripts/cnn_lstm/train.py --all-folds --device cuda --run-dir experiments/cnn_lstm/run_01

# 5. Aggregate OOF only (if folds were trained separately)
.\.venv\Scripts\python.exe scripts/cnn_lstm/train.py --aggregate-only --run-dir experiments/cnn_lstm/run_01

# 6. Predict on validation split using a fold checkpoint
.\.venv\Scripts\python.exe scripts/cnn_lstm/predict.py --fold-dir experiments/cnn_lstm/run_01/fold_00 --split val --out submissions/cnn_lstm_val.csv --device cuda
```
