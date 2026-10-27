"""Train one fresh GRU on 10 fit streams; select only on two tune streams.

The held-out stream is recorded in provenance but is never prepared, loaded or
scored here. A capped run is a smoke experiment: tune inference still covers
both complete streams, while the fit windows are a label-independent subset.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import platform
import random
import sys
import time
from numbers import Real
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from uwb_falltrack.models.gru.evaluation import (
    evaluate_stream_probs, predict_stream_probs, select_threshold,
)
from uwb_falltrack.config import DATA_ROOT, PROCESSED_DIR
from uwb_falltrack.modeling import (
    ModelFold, fit_norm_stats, load_fold_stream,
    prepare_stream_cache, require_train_id, save_norm_stats, validate_frame_scores,
)
from uwb_falltrack.models.gru import FrameGRU, masked_bce_with_logits
from uwb_falltrack.submission import write_submission
from uwb_falltrack.windows import StreamData, get_window, sliding_starts


def _positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def resolve_device(value: str | torch.device) -> torch.device:
    """Resolve auto/cpu/cuda/cuda:0 without allocating tensors or reading data.

    An explicit GPU request never silently falls back to CPU. Only the first
    CUDA device is supported by this single-GPU training entry point.
    """
    if not isinstance(value, (str, torch.device)):
        raise ValueError("device must be auto, cpu, cuda or cuda:0")
    name = str(value).strip().lower()
    if name == "cpu":
        return torch.device("cpu")
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if name in {"cuda", "cuda:0"}:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was explicitly requested but is unavailable. Install a CUDA-enabled "
                "PyTorch runtime and check the GPU driver, or select device=cpu."
            )
        return torch.device("cuda:0")
    raise ValueError("device must be auto, cpu, cuda or cuda:0")


def _effective_config(config: dict, protocol: dict) -> dict:
    if not isinstance(config, dict) or not isinstance(protocol, dict):
        raise ValueError("config and protocol must be dictionaries")
    try:
        length = _positive_int(protocol["window"]["length_frames"], "length_frames")
        stride = _positive_int(protocol["window"]["stride_frames"], "stride_frames")
        if stride > length:
            raise ValueError("stride_frames must not exceed length_frames")
        if protocol["rate_hz"] != 50:
            raise ValueError("GRU training requires the original 50 Hz time axis")
        if len(protocol["feature"]["channels"]) != 6 or protocol["feature"]["n_bins"] != 88:
            raise ValueError("GRU training requires six channels and 88 range bins")
        model = {"input_size": 528, "projection_size": 64, "hidden_size": 32}
        model.update(config.get("model", {}))
        if set(model) != {"input_size", "projection_size", "hidden_size"}:
            raise ValueError("Unknown GRU model setting")
        for name, value in model.items():
            _positive_int(value, name)
        if model["input_size"] != 528:
            raise ValueError("input_size must be 528 for the common six-channel cache")
        training = {
            "epochs": 2, "batch_size": 4, "learning_rate": 0.001,
            "max_windows_per_stream": 4, "num_threads": 4, "device": "auto",
        }
        training.update(config.get("training", {}))
        expected = {"epochs", "batch_size", "learning_rate", "max_windows_per_stream", "num_threads", "device"}
        if set(training) != expected:
            raise ValueError("Unknown GRU training setting")
        for name in ("epochs", "batch_size", "num_threads"):
            _positive_int(training[name], name)
        if not isinstance(training["device"], str):
            raise ValueError("device must be auto, cpu, cuda or cuda:0")
        training["device"] = training["device"].strip().lower()
        if training["device"] not in {"auto", "cpu", "cuda", "cuda:0"}:
            raise ValueError("device must be auto, cpu, cuda or cuda:0")
        cap = training["max_windows_per_stream"]
        if cap is not None:
            _positive_int(cap, "max_windows_per_stream")
        lr = training["learning_rate"]
        if isinstance(lr, bool) or not isinstance(lr, Real) or not math.isfinite(lr) or lr <= 0:
            raise ValueError("learning_rate must be positive and finite")
        training["learning_rate"] = float(lr)
        seed = config.get("seed", 42)
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        thresholds = config.get("thresholds", [i / 20 for i in range(1, 20)])
        if not isinstance(thresholds, (list, tuple)) or not thresholds:
            raise ValueError("thresholds must be a nonempty list")
        if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
               or not 0 < v <= 1 for v in thresholds):
            raise ValueError("Every threshold must be finite and in (0,1]")
        thresholds = [float(v) for v in thresholds]
        if len(set(thresholds)) != len(thresholds):
            raise ValueError("thresholds must be unique")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid GRU config or protocol: {exc}") from exc
    return {"seed": seed, "model": model, "training": training, "thresholds": thresholds}


def count_fit_labels(streams: Sequence[StreamData]) -> dict:
    """Count each original fit frame once, before overlapping window extraction."""
    ids = [require_train_id(stream.stream_id) for stream in streams]
    if len(set(ids)) != len(ids):
        raise ValueError("Fit streams must have unique IDs; repeated streams duplicate frame counts")
    counts = {"n_valid_negative": 0, "n_valid_positive": 0, "n_ignored": 0, "n_total": 0}
    for stream in streams:
        counts["n_valid_negative"] += int(np.count_nonzero(stream.labels == 0))
        counts["n_valid_positive"] += int(np.count_nonzero(stream.labels == 1))
        counts["n_ignored"] += int(np.count_nonzero(stream.labels == -1))
        counts["n_total"] += stream.n_frames
    if not counts["n_valid_positive"] or not counts["n_valid_negative"]:
        raise ValueError("Fit labels must include at least one valid positive and one valid negative frame")
    counts["pos_weight"] = counts["n_valid_negative"] / counts["n_valid_positive"]
    return counts


class FitWindowDataset(Dataset):
    """Evenly select starts without labels, then omit windows containing only -1.

    Positive and negative windows are both retained. Omitted all-ignore windows
    are not replaced using label-dependent sampling. Normalization and padding
    are delegated to get_window; the GRU receives (time, channels * bins).
    """

    def __init__(
        self, streams: Sequence[StreamData], stats: dict, *, length: int,
        stride: int, max_windows_per_stream: int | None = None,
    ) -> None:
        self.length = _positive_int(length, "length")
        self.stride = _positive_int(stride, "stride")
        if self.stride > self.length:
            raise ValueError("stride must not exceed length")
        if max_windows_per_stream is not None:
            _positive_int(max_windows_per_stream, "max_windows_per_stream")
        self.streams = list(streams)
        self.stats = stats
        ids = [require_train_id(stream.stream_id) for stream in self.streams]
        if len(set(ids)) != len(ids):
            raise ValueError("Dataset stream IDs must be unique")
        self.indices: list[tuple[int, int]] = []
        self.window_counts: dict[str, dict] = {}
        self.label_occurrences: dict[str, dict] = {}
        for index, stream in enumerate(self.streams):
            starts = sliding_starts(stream.n_frames, self.length, self.stride)
            available = len(starts)
            if max_windows_per_stream is not None and len(starts) > max_windows_per_stream:
                chosen = np.linspace(0, len(starts) - 1, max_windows_per_stream, dtype=int)
                starts = [starts[int(i)] for i in chosen]
            ignored = 0
            label_counts = {"0": 0, "1": 0, "-1": 0, "padding_-1": 0}
            for start in starts:
                labels = stream.labels[start:start + self.length]
                if np.any(labels != -1):
                    self.indices.append((index, start))
                    for label in (0, 1, -1):
                        label_counts[str(label)] += int(np.count_nonzero(labels == label))
                    padding = self.length - labels.size
                    label_counts["-1"] += padding
                    label_counts["padding_-1"] += padding
                else:
                    ignored += 1
            self.window_counts[stream.stream_id] = {
                "available": available, "selected_before_ignore_filter": len(starts),
                "skipped_all_ignore": ignored, "used": len(starts) - ignored,
            }
            self.label_occurrences[stream.stream_id] = label_counts
        if not self.indices:
            raise ValueError("No fit windows with valid labels remain")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        stream_index, start = self.indices[index]
        features, labels = get_window(self.streams[stream_index], start, self.stats, self.length)
        sequence = np.ascontiguousarray(features.transpose(1, 0, 2).reshape(self.length, -1))
        return torch.from_numpy(sequence), torch.from_numpy(labels)


def _report_values(report: dict) -> tuple[float, int, int, int]:
    try:
        f1_mean = float(report["ranking_score"]["f1_mean"])
        row = report["by_theta"]["0.3"]
        tp, fp, fn = (row[key] for key in ("tp", "fp", "fn"))
        if not math.isfinite(f1_mean) or not 0 <= f1_mean <= 1:
            raise ValueError("Official F1 mean must be finite and in [0,1]")
        if any(type(value) is not int or value < 0 for value in (tp, fp, fn)):
            raise ValueError("Official TP/FP/FN counts must be nonnegative integers")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Malformed official tune report: {exc}") from exc
    return f1_mean, tp, fp, fn


def _write_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _backend_precision_metadata() -> dict[str, str | None]:
    """Record optional backend policies without changing PyTorch defaults."""
    result = {}
    for name in ("cuda.matmul.fp32_precision", "cudnn.rnn.fp32_precision"):
        try:
            value = torch.backends
            for component in name.split("."):
                value = getattr(value, component)
            result[name] = str(value)
        except (AttributeError, RuntimeError):
            result[name] = None
    return result


def run_training(
    fold: ModelFold, protocol: dict, config: dict, out_dir: Path, *,
    processed_dir: Path = PROCESSED_DIR, root: Path = DATA_ROOT,
) -> dict:
    """Train/select one fold and return the same provenance written to run.json.

    This function does not evaluate the outer test stream. It refuses an
    existing nonempty output directory instead of deleting or resuming files.
    """
    if not isinstance(fold, ModelFold):
        raise ValueError("fold must be a validated ModelFold")
    effective = _effective_config(config, protocol)
    device = resolve_device(effective["training"]["device"])
    use_cuda = device.type == "cuda"
    if use_cuda:
        # Availability alone does not initialize the allocator/context required
        # by reset_peak_memory_stats on the first CUDA run in this process.
        torch.cuda.init()
    out_dir, processed_dir, root = Path(out_dir), Path(processed_dir), Path(root)
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError(f"Output directory must be new or empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    seed = effective["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
    training = effective["training"]
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(training["num_threads"])
    try:
        print(f"[device] {device}; precision=float32", file=sys.stderr, flush=True)
        selected_ids = fold.fit_stream_ids + fold.tune_stream_ids
        for index, sid in enumerate(selected_ids, start=1):
            print(f"[cache {index}/{len(selected_ids)}] {sid}", file=sys.stderr, flush=True)
            prepare_stream_cache(sid, processed_dir, root=root, overwrite=False)
        print("[normalization] Fit statistics on the 10 fit streams only", file=sys.stderr, flush=True)
        stats = fit_norm_stats(fold, processed_dir=processed_dir, root=root)
        save_norm_stats(stats, out_dir / "norm_stats.npz")
        fit_streams = [load_fold_stream(fold, sid, stats, role="fit", processed_dir=processed_dir, root=root)
                       for sid in fold.fit_stream_ids]
        tune_streams = [load_fold_stream(fold, sid, stats, role="tune", processed_dir=processed_dir, root=root)
                        for sid in fold.tune_stream_ids]
        if any(stream.features.shape[0] != 6 or stream.features.shape[2] != 88
               for stream in fit_streams + tune_streams):
            raise ValueError("Every GRU stream must use the common (6,T,88) cache")
        counts = count_fit_labels(fit_streams)
        dataset = FitWindowDataset(
            fit_streams, stats, length=protocol["window"]["length_frames"],
            stride=protocol["window"]["stride_frames"],
            max_windows_per_stream=training["max_windows_per_stream"],
        )
        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(dataset, batch_size=training["batch_size"], shuffle=True,
                            num_workers=0, generator=generator, drop_last=False, pin_memory=use_cuda)
        model = FrameGRU(**effective["model"]).float().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
        history = []
        best_key = None
        best = None
        best_probs = None
        for epoch in range(1, training["epochs"] + 1):
            print(f"[epoch {epoch}/{training['epochs']}] Training fit windows", file=sys.stderr, flush=True)
            epoch_started = time.perf_counter()
            model.train()
            loss_total, valid_total, batches, skipped = 0.0, 0, 0, 0
            last_progress = time.perf_counter()
            for batch_index, (features, labels) in enumerate(loader, start=1):
                valid_count = int((labels != -1).sum().item())
                if valid_count == 0:
                    skipped += 1
                    continue
                features = features.to(device=device, dtype=torch.float32, non_blocking=use_cuda)
                labels = labels.to(device=device, non_blocking=use_cuda)
                optimizer.zero_grad(set_to_none=True)
                loss = masked_bce_with_logits(model(features), labels, pos_weight=counts["pos_weight"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("GRU loss is not finite")
                loss.backward()
                if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                       for parameter in model.parameters()):
                    raise FloatingPointError("GRU gradients contain NaN or infinity")
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
                optimizer.step()
                if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
                    raise FloatingPointError("GRU parameters contain NaN or infinity")
                loss_total += float(loss.detach().item()) * valid_count
                valid_total += valid_count
                batches += 1
                if batch_index % 50 == 0 or time.perf_counter() - last_progress >= 20:
                    print(
                        f"[epoch {epoch}/{training['epochs']}] batch {batch_index}/{len(loader)} "
                        f"loss={loss_total / valid_total:.6f} device={device}",
                        file=sys.stderr, flush=True,
                    )
                    last_progress = time.perf_counter()
            if valid_total == 0:
                raise ValueError("Training epoch contains no valid labeled frames")
            model.eval()
            with torch.inference_mode():
                probabilities = {
                    stream.stream_id: validate_frame_scores(
                        predict_stream_probs(model, stream, stats, protocol,
                                             batch_size=training["batch_size"], device=device),
                        stream.n_frames,
                    )
                    for stream in tune_streams
                }
            selection = select_threshold(probabilities, protocol, effective["thresholds"], root=root)
            threshold = float(selection["threshold"])
            if threshold not in effective["thresholds"]:
                raise ValueError("Selected threshold is outside the configured grid")
            f1_mean, tp, fp, fn = _report_values(selection["report"])
            key = (f1_mean, -fp, -epoch)
            improved = best_key is None or key > best_key
            if improved:
                best_key = key
                best = {"epoch": epoch, "threshold": threshold,
                        "report": copy.deepcopy(selection["report"]),
                        "trials": copy.deepcopy(selection["trials"])}
                best_probs = {sid: values.copy() for sid, values in probabilities.items()}
                torch.save({
                    "state_dict": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
                    "model_config": dict(effective["model"]), "fold_id": fold.fold_id,
                    "epoch": epoch, "threshold": threshold, "pos_weight": counts["pos_weight"],
                }, out_dir / "best.pt")
            history.append({
                "epoch": epoch, "train_loss": loss_total / valid_total,
                "train_valid_frames_seen": valid_total, "num_batches": batches,
                "skipped_all_ignore_batches": skipped, "threshold": threshold,
                "tune_f1_mean": f1_mean, "tune_tp": tp, "tune_fp": fp, "tune_fn": fn,
                "checkpoint_improved": improved, "runtime_seconds": time.perf_counter() - epoch_started,
            })
            print(
                f"[epoch {epoch}/{training['epochs']}] loss={loss_total / valid_total:.6f} "
                f"tune_F1_mean={f1_mean:.6f} FP@0.3={fp} threshold={threshold:g} "
                f"checkpoint_improved={improved} best_epoch={best['epoch']} "
                f"best_tune_F1_mean={best_key[0]:.6f} best_threshold={best['threshold']:g}",
                file=sys.stderr, flush=True,
            )
        assert best is not None and best_probs is not None
        report, predictions = evaluate_stream_probs(best_probs, best["threshold"], protocol, root=root)
        if _report_values(report) != _report_values(best["report"]):
            raise ValueError("Recomputed best tune metrics disagree with threshold selection")
        write_submission(predictions, out_dir / "predictions_tune.csv")
        _write_json(out_dir / "tune_report.json", report)
        _write_json(out_dir / "threshold_trials.json", best["trials"])
        np.savez_compressed(out_dir / "tune_scores.npz", **best_probs)
        for row in history:
            row["selected_checkpoint"] = row["epoch"] == best["epoch"]
        with (out_dir / "history.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        artifact_names = ["best.pt", "norm_stats.npz", "history.csv", "run.json", "predictions_tune.csv",
                          "tune_report.json", "threshold_trials.json", "tune_scores.npz"]
        if use_cuda:
            torch.cuda.synchronize(device)
        elapsed_seconds = time.perf_counter() - started
        summary = {
            "analysis_mode": "single_fold_gru_fit_tune", "fold_id": fold.fold_id,
            "roles": fold.to_dict(), "effective_config": effective, "protocol": copy.deepcopy(protocol),
            "class_counts": counts, "window_counts": dataset.window_counts,
            "selected_window_label_occurrences": {
                "scope": "Used fit windows after all-ignore filtering; overlaps counted for each window",
                "minus1_includes_padding": True,
                "by_stream": dataset.label_occurrences,
                "totals": {label: sum(row[label] for row in dataset.label_occurrences.values())
                           for label in ("0", "1", "-1", "padding_-1")},
            },
            "normalization_provenance": {
                **{key: copy.deepcopy(value) for key, value in stats.items() if key not in {"mean", "std"}},
                "mean": np.asarray(stats["mean"]).tolist(), "std": np.asarray(stats["std"]).tolist(),
            },
            "n_fit_windows": len(dataset), "best_epoch": best["epoch"], "threshold": best["threshold"],
            "tune_metrics": report, "selection_metric": "official event F1 mean at tIoU 0.1, 0.3, 0.5",
            "checkpoint_tie_break": "higher F1 mean, fewer FP at 0.3, earlier epoch",
            "smoke_limit": {"max_windows_per_stream": training["max_windows_per_stream"],
                            "is_capped": training["max_windows_per_stream"] is not None,
                            "tune_inference": "both complete tune streams"},
            "data_guard": {"train_only": True, "outer_test_accessed": False, "validation_accessed": False},
            "processed_dir": str(processed_dir.resolve()), "data_root": str(root.resolve()),
            "artifacts": {name: str((out_dir / name).resolve()) for name in artifact_names},
            "runtime": {"seconds": elapsed_seconds, "device": str(device),
                        "requested_device": training["device"], "precision": "float32", "pin_memory": use_cuda,
                        "num_threads": training["num_threads"], "python_version": platform.python_version(),
                        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
                        "backend_precision": _backend_precision_metadata(),
                        "cuda_version": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
                        "gpu_name": torch.cuda.get_device_name(device) if use_cuda else None,
                        "gpu_total_memory_bytes": (int(torch.cuda.get_device_properties(device).total_memory)
                                                   if use_cuda else None),
                        "peak_cuda_memory_allocated_bytes": (int(torch.cuda.max_memory_allocated(device))
                                                             if use_cuda else None),
                        "peak_cuda_memory_reserved_bytes": (int(torch.cuda.max_memory_reserved(device))
                                                            if use_cuda else None),
                        "platform": platform.platform()},
        }
        _write_json(out_dir / "run.json", summary)
        return summary
    finally:
        torch.set_num_threads(previous_threads)
