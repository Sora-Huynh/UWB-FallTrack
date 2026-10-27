"""Full-stream GRU inference and official event scoring on TRAIN subsets.

Threshold selection is a tuning operation. The caller must pass only its tune
streams to select_threshold, never its held-out test stream. These helpers
reject validation IDs, but cannot infer the caller's fit/tune/test roles.
"""
from __future__ import annotations

import csv
from dataclasses import asdict
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import torch
from abc2027.evaluate import evaluate as official_evaluate

from uwb_falltrack.config import DATA_ROOT
from uwb_falltrack.io import RATE_HZ
from uwb_falltrack.modeling import require_train_id, validate_raw_stream
from uwb_falltrack.postprocess import events_from_probs
from uwb_falltrack.submission import Prediction
from uwb_falltrack.windows import StreamData, get_window, sliding_starts, stitch


def _positive_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _window_options(protocol: dict) -> tuple[int, int]:
    try:
        length = _positive_int(protocol["window"]["length_frames"], "length_frames")
        stride = _positive_int(protocol["window"]["stride_frames"], "stride_frames")
    except (KeyError, TypeError) as exc:
        raise ValueError("protocol must provide window length_frames and stride_frames") from exc
    if stride > length:
        raise ValueError("stride_frames must not exceed length_frames")
    return length, stride


def _postprocess_options(protocol: dict) -> dict:
    try:
        rate = protocol["rate_hz"]
        post = protocol["postprocess"]
        options = {
            "smooth": post["smooth_frames"],
            "lo_ratio": post["lo_ratio"],
            "merge_gap_s": post["merge_gap_s"],
            "min_len_s": post["min_len_s"],
            "rate_hz": rate,
        }
    except (KeyError, TypeError) as exc:
        raise ValueError("protocol must provide rate_hz and all postprocess settings") from exc
    if isinstance(rate, (bool, np.bool_)) or not isinstance(rate, Real) or rate != RATE_HZ:
        raise ValueError(f"official evaluation requires rate_hz={RATE_HZ}")
    return options


def _threshold(value) -> float:
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or not 0 < value <= 1):
        raise ValueError("threshold must be a finite number in (0,1]")
    return float(value)


def predict_stream_probs(
    model: torch.nn.Module,
    stream: StreamData,
    stats: dict,
    protocol: dict,
    *,
    batch_size: int = 4,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Infer all T frames with independent windows and centre ownership.

    Input caches have shape (6,T,88). A window is normalized before padding,
    transposed to (L,528), and passed to a stateless forward such as FrameGRU.
    FrameGRU starts its hidden state at zero for every batch element on every
    forward call; hidden states are never carried between windows. The model
    is moved to device, and its original training/evaluation mode is restored
    even if inference fails. Padding predictions are discarded by stitching.
    """
    if not isinstance(stream, StreamData):
        raise TypeError("stream must be a StreamData instance")
    require_train_id(stream.stream_id)
    if stream.features.shape[0] != 6 or stream.features.shape[2] != 88:
        raise ValueError("GRU inference requires features with shape (6,T,88)")
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    batch_size = _positive_int(batch_size, "batch_size")
    length, stride = _window_options(protocol)
    starts = sliding_starts(stream.n_frames, length, stride)
    was_training = model.training
    windows = []
    try:
        model.to(device)
        model.eval()
        with torch.inference_mode():
            for offset in range(0, len(starts), batch_size):
                batch_starts = starts[offset:offset + batch_size]
                features = []
                for start in batch_starts:
                    window, _ = get_window(stream, start, stats, length)
                    features.append(window.transpose(1, 0, 2).reshape(length, 528))
                inputs = torch.from_numpy(np.stack(features)).to(device)
                logits = model(inputs)
                if (not isinstance(logits, torch.Tensor) or not logits.is_floating_point()
                        or tuple(logits.shape) != (len(batch_starts), length)):
                    raise ValueError("model must return floating logits with shape (batch,length)")
                if not torch.isfinite(logits).all():
                    raise ValueError("model returned non-finite logits")
                windows.append(torch.sigmoid(logits).to(device="cpu", dtype=torch.float32).numpy())
    finally:
        model.train(was_training)
    result = stitch(stream.n_frames, starts, np.concatenate(windows), length, stride)
    if result.shape != (stream.n_frames,) or not np.isfinite(result).all():
        raise ValueError("stitched probabilities must be finite and cover every stream frame")
    if np.any((result < 0) | (result > 1)):
        raise ValueError("stitched probabilities must be in [0,1]")
    return result


def _subset_ground_truth(root: Path, durations: dict[str, float]) -> list[dict]:
    """Filter stream IDs BEFORE parsing any annotation values."""
    ground = []
    path = root / "streams_events.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"stream_id", "t_start", "t_end", "quality", "needs_review", "ignore"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("streams_events.csv is missing required annotation columns")
        for number, row in enumerate(reader, start=2):
            sid = row["stream_id"]
            if sid not in durations:
                continue
            try:
                start, end = float(row["t_start"]), float(row["t_end"])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{sid}: invalid annotation times at CSV row {number}") from exc
            if not (np.isfinite(start) and np.isfinite(end) and 0 <= start < end
                    and end <= durations[sid] + 1e-6):
                raise ValueError(f"{sid}: invalid annotation interval [{start}, {end}]")
            # Match official load_ground_truth(ignore_flagged=True) exactly:
            # explicit ignore OR quality=low OR needs_review.
            flagged = (
                str(row["ignore"]).strip().lower() in {"1", "true", "yes"}
                or str(row["quality"]).strip().lower() == "low"
                or str(row["needs_review"]).strip().lower() in {"1", "true", "yes"}
            )
            ground.append({"stream_id": sid, "t_start": start, "t_end": end, "ignore": flagged})
    return ground


def _evaluation_inputs(probabilities: dict, protocol: dict, root: Path):
    if not isinstance(probabilities, dict) or not probabilities:
        raise ValueError("probabilities must be a nonempty dictionary of TRAIN stream arrays")
    # Check ALL IDs before any annotation/header access, including mixed inputs.
    for sid in probabilities:
        require_train_id(sid)
    arrays = {}
    for sid in sorted(probabilities):
        values = np.asarray(probabilities[sid])
        if values.ndim != 1 or not values.size or values.dtype.kind not in "fiu":
            raise ValueError(f"{sid}: probabilities must be a nonempty real array with shape (T,)")
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError(f"{sid}: probabilities must be finite scores in [0,1]")
        arrays[sid] = values
    options = _postprocess_options(protocol)
    # Validate shared postprocessing settings before accessing the dataset.
    events_from_probs(np.empty(0), 0.5, **options)
    durations = {}
    for sid, values in arrays.items():
        n_frames = validate_raw_stream(sid, root)
        if values.shape != (n_frames,):
            raise ValueError(f"{sid}: probabilities have {len(values)} frames; HDF5 header has {n_frames}")
        durations[sid] = n_frames / RATE_HZ
    return arrays, _subset_ground_truth(root, durations), durations, options


def _score_arrays(arrays: dict, hi: float, ground: list[dict], durations: dict, options: dict):
    predictions = [
        Prediction(stream_id=sid, **event)
        for sid, values in arrays.items()
        for event in events_from_probs(values, hi, **options)
    ]
    report = official_evaluate(ground, [asdict(prediction) for prediction in predictions], durations)
    return report, predictions


def evaluate_stream_probs(
    probabilities: dict[str, np.ndarray],
    hi: float,
    protocol: dict,
    *,
    root: Path = DATA_ROOT,
) -> tuple[dict, list[Prediction]]:
    """Score exactly the supplied TRAIN streams, including streams with no alarms.

    Only HDF5 shapes are inspected; no CIR/timestamp data or validation file is
    read. Array lengths must match the original clock. Unmatched predictions
    overlapping flagged falls expanded by 2 s are ignored by the official
    evaluator, while matches to valid falls retain TP priority.
    """
    hi = _threshold(hi)
    arrays, ground, durations, options = _evaluation_inputs(probabilities, protocol, Path(root))
    return _score_arrays(arrays, hi, ground, durations, options)


def select_threshold(
    probabilities: dict[str, np.ndarray],
    protocol: dict,
    thresholds,
    *,
    root: Path = DATA_ROOT,
) -> dict:
    """Choose hi on caller-supplied TUNE streams only, never on held-out test.

    Maximize official pooled event F1 averaged over tIoU .1/.3/.5. Tuning ties
    prefer fewer FP at .3, then higher hi (a deterministic tuning convention).
    This tie rule is not the competition's start-error ranking tie-break.
    Headers and the filtered ground-truth subset are prepared once per sweep.
    """
    try:
        candidates = [_threshold(value) for value in thresholds]
    except TypeError as exc:
        raise ValueError("thresholds must be a nonempty iterable of thresholds") from exc
    if not candidates:
        raise ValueError("thresholds must be a nonempty iterable of thresholds")
    arrays, ground, durations, options = _evaluation_inputs(probabilities, protocol, Path(root))
    trials, best_key, best_report, best_hi = [], None, None, None
    for hi in candidates:
        report, _ = _score_arrays(arrays, hi, ground, durations, options)
        primary = report["by_theta"]["0.3"]
        mean_f1 = float(report["ranking_score"]["f1_mean"])
        trial = {
            "threshold": hi, "f1_mean": mean_f1,
            "tp": int(primary["tp"]), "fp": int(primary["fp"]), "fn": int(primary["fn"]),
        }
        trials.append(trial)
        key = (mean_f1, -trial["fp"], hi)
        if best_key is None or key > best_key:
            best_key, best_report, best_hi = key, report, hi
    return {"threshold": best_hi, "report": best_report, "trials": trials}
