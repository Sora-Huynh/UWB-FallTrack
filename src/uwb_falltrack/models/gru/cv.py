"""Validate and pool the thirteen frozen outer-test predictions of a GRU run.

Aggregation never fits a threshold. Every held-out stream keeps its own
checkpoint and tune-selected threshold. Only TRAIN HDF5 shapes are inspected;
CSV ground truth is filtered by TRAIN IDs before annotation values are parsed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from abc2027.evaluate import evaluate, validate_predictions

from uwb_falltrack.models.gru.evaluation import _postprocess_options, _subset_ground_truth, _threshold
from uwb_falltrack.models.gru.training import _effective_config
from uwb_falltrack.config import DATA_ROOT
from uwb_falltrack.io import RATE_HZ
from uwb_falltrack.modeling import (
    TRAIN_STREAM_IDS, get_fold, load_norm_stats, validate_frame_scores, validate_raw_stream,
)
from uwb_falltrack.postprocess import events_from_probs
from uwb_falltrack.submission import Prediction, write_submission

N_FOLDS = 13
THRESHOLD_SOURCE = "best.pt; selected using tune streams only"


def _read_json(path: Path, expected_type=dict):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, expected_type):
        raise ValueError(f"{path.name}: expected {expected_type.__name__}")
    return value


def _same_path(value, expected: Path, field: str) -> None:
    if not isinstance(value, str) or Path(value).resolve() != expected.resolve():
        raise ValueError(f"{field}: artifact path does not identify {expected}")


def _selection_values(row: dict, *, history: bool = False) -> tuple[float, int, int, int]:
    prefix = "tune_" if history else ""
    try:
        f1 = float(row[prefix + "f1_mean"])
        counts = tuple(int(row[prefix + key]) for key in ("tp", "fp", "fn"))
        if not math.isfinite(f1) or not 0 <= f1 <= 1 or any(value < 0 for value in counts):
            raise ValueError
        if not history and any(type(row[key]) is not int for key in ("tp", "fp", "fn")):
            raise ValueError
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid selection F1 or TP/FP/FN metadata") from exc
    return f1, *counts


def _validate_tune_selection(folder: Path, run: dict, checkpoint: dict, n_epochs: int) -> float:
    """Verify saved tuning decisions without reading tune/test labels or scores."""
    hi = _threshold(run.get("threshold"))
    if _threshold(checkpoint.get("threshold")) != hi:
        raise ValueError(f"{folder.name}: checkpoint threshold disagrees with run.json")
    epoch = run.get("best_epoch")
    if type(epoch) is not int or not 1 <= epoch <= n_epochs or checkpoint.get("epoch") != epoch:
        raise ValueError(f"{folder.name}: invalid or mismatched selected checkpoint epoch")
    with (folder / "history.csv").open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    try:
        epochs = [int(row["epoch"]) for row in history]
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"{folder.name}: invalid history epochs") from exc
    if epochs != list(range(1, n_epochs + 1)):
        raise ValueError(f"{folder.name}: history must cover all configured epochs")
    winner = max(history, key=lambda row: (_selection_values(row, history=True)[0],
                                          -_selection_values(row, history=True)[2], -int(row["epoch"])))
    if int(winner["epoch"]) != epoch or _threshold(float(winner["threshold"])) != hi:
        raise ValueError(f"{folder.name}: checkpoint is not the saved tune-selected epoch")
    if [int(row["epoch"]) for row in history if row.get("selected_checkpoint") == "True"] != [epoch]:
        raise ValueError(f"{folder.name}: selected_checkpoint flags disagree")
    grid = run["effective_config"]["thresholds"]
    if any(_threshold(float(row["threshold"])) not in grid for row in history):
        raise ValueError(f"{folder.name}: history threshold lies outside the configured grid")
    trials = _read_json(folder / "threshold_trials.json", list)
    trial_thresholds = [_threshold(row.get("threshold")) for row in trials]
    if len(trial_thresholds) != len(grid) or set(trial_thresholds) != set(grid):
        raise ValueError(f"{folder.name}: threshold trials must cover the configured grid exactly once")
    selected = max(trials, key=lambda row: (_selection_values(row)[0],
                                          -_selection_values(row)[2], row["threshold"]))
    if selected["threshold"] != hi:
        raise ValueError(f"{folder.name}: threshold does not follow the frozen tune selection")
    tune_report = run.get("tune_metrics", {})
    try:
        primary = tune_report["by_theta"]["0.3"]
        values = (float(tune_report["ranking_score"]["f1_mean"]),
                  primary["tp"], primary["fp"], primary["fn"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{folder.name}: missing official tune-selection metrics") from exc
    if values != _selection_values(selected) or values != _selection_values(winner, history=True):
        raise ValueError(f"{folder.name}: tune report, history and winning threshold trial disagree")
    return hi


def _validate_fold(folder: Path, index: int) -> tuple[dict, dict, dict, np.ndarray, float]:
    fold = get_fold(index)
    sid = fold.test_stream_id
    run = _read_json(folder / "run.json")
    manifest = _read_json(folder / "test_manifest.json")
    report = _read_json(folder / "test_report.json")
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    expected_checkpoint = {"state_dict", "model_config", "fold_id", "epoch", "threshold", "pos_weight"}
    if not isinstance(checkpoint, dict) or set(checkpoint) != expected_checkpoint:
        raise ValueError(f"{folder.name}: invalid checkpoint fields")
    if (run.get("fold_id") != index or checkpoint["fold_id"] != index
            or manifest.get("fold_id") != index or run.get("roles") != fold.to_dict()):
        raise ValueError(f"{folder.name}: fold identity or 10/2/1 roles disagree")
    if run.get("analysis_mode") != "single_fold_gru_fit_tune":
        raise ValueError(f"{folder.name}: unexpected training analysis_mode")
    guard = run.get("data_guard", {})
    if guard != {"train_only": True, "outer_test_accessed": False, "validation_accessed": False}:
        raise ValueError(f"{folder.name}: training data guard is missing or incompatible")
    protocol = run.get("protocol")
    config = run.get("effective_config")
    if _effective_config(config, protocol) != config:
        raise ValueError(f"{folder.name}: configuration must be a validated effective configuration")
    training = config["training"]
    if training["max_windows_per_stream"] is not None:
        raise ValueError(f"{folder.name}: OOF requires all fit windows without a cap")
    resolved = run.get("runtime", {}).get("device")
    expected_device = {"cpu": "cpu", "cuda": "cuda:0", "cuda:0": "cuda:0"}.get(training["device"])
    if resolved not in {"cpu", "cuda:0"} or expected_device is not None and resolved != expected_device:
        raise ValueError(f"{folder.name}: resolved device disagrees with the requested device")
    if (run.get("smoke_limit", {}).get("is_capped") is not False
            or run.get("smoke_limit", {}).get("max_windows_per_stream") is not None):
        raise ValueError(f"{folder.name}: capped smoke output cannot enter full OOF")
    if checkpoint["model_config"] != config["model"]:
        raise ValueError(f"{folder.name}: checkpoint model configuration disagrees")
    if manifest.get("role") != "test" or manifest.get("stream_ids") != [sid]:
        raise ValueError(f"{folder.name}: test manifest must identify only {sid}")
    if manifest.get("protocol") != protocol:
        raise ValueError(f"{folder.name}: prediction protocol disagrees with training")
    hi = _validate_tune_selection(folder, run, checkpoint, training["epochs"])
    if (manifest.get("threshold") != hi or manifest.get("threshold_source") != THRESHOLD_SOURCE
            or manifest.get("checkpoint_epoch") != run["best_epoch"]):
        raise ValueError(f"{folder.name}: test threshold/checkpoint was not frozen from tune")
    _same_path(manifest.get("checkpoint"), folder / "best.pt", "checkpoint")
    _same_path(manifest.get("normalization"), folder / "norm_stats.npz", "normalization")
    for key, filename in (("predictions", "predictions_test.csv"), ("report", "test_report.json"),
                          ("scores", "test_scores.npz"), ("manifest", "test_manifest.json")):
        _same_path(manifest.get("artifacts", {}).get(key), folder / filename, key)
    stats = load_norm_stats(folder / "norm_stats.npz", fold=fold)
    if protocol["feature"]["channels"] != stats["channels"]:
        raise ValueError(f"{folder.name}: normalization channel order disagrees with the protocol")
    provenance = run.get("normalization_provenance", {})
    for key, value in stats.items():
        if key in {"mean", "std"}:
            if not np.array_equal(value, provenance.get(key)):
                raise ValueError(f"{folder.name}: normalization {key} disagrees with run.json")
        elif value != provenance.get(key):
            raise ValueError(f"{folder.name}: normalization provenance disagrees for {key}")
    with np.load(folder / "test_scores.npz", allow_pickle=False) as saved:
        if saved.files != [sid]:
            raise ValueError(f"{folder.name}: scores must contain exactly its one held-out stream")
        values = saved[sid]
    if values.ndim != 1 or not values.size:
        raise ValueError(f"{folder.name}: score array must have nonempty shape (T,)")
    values = validate_frame_scores(values, len(values))
    if manifest.get("n_frames") != {sid: len(values)}:
        raise ValueError(f"{folder.name}: score length disagrees with test manifest")
    return run, manifest, report, values, hi


def _rounded_events(sid: str, scores: np.ndarray, hi: float, protocol: dict) -> list[dict]:
    """Match the existing submission writer's precision, without choosing hi."""
    return [
        {"stream_id": sid,
         "t_start": float(f"{event['t_start']:.3f}"),
         "t_end": float(f"{event['t_end']:.3f}"),
         "score": float(f"{event['score']:.6f}"),
         "t_alarm": float(f"{event['t_start']:.3f}")}
        for event in events_from_probs(scores, hi, **_postprocess_options(protocol))
    ]


def _check_report(saved: dict, actual: dict, context: str) -> None:
    """CSV rounding may perturb errors slightly, but must not alter counts/F1."""
    try:
        if set(saved["by_theta"]) != set(actual["by_theta"]):
            raise ValueError("tIoU levels differ")
        for theta, row in actual["by_theta"].items():
            previous = saved["by_theta"][theta]
            for key in ("tp", "fp", "fn", "n_ignored_ground_truth", "n_ignored_predictions"):
                if type(previous[key]) is not int or previous[key] != row[key]:
                    raise ValueError(f"CSV roundtrip changed {key} at tIoU {theta}")
            for key in ("precision", "recall", "f1", "false_alarms_per_hour"):
                if not math.isclose(previous[key], row[key], rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(f"CSV roundtrip changed {key} at tIoU {theta}")
        if not math.isclose(saved["ranking_score"]["f1_mean"], actual["ranking_score"]["f1_mean"],
                            rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("CSV roundtrip changed mean F1")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{context}: official report is inconsistent: {exc}") from exc


def _check_cv_manifest(out_dir: Path, protocol: dict, config: dict, resolved_device: str) -> dict | None:
    path = out_dir / "cv_run.json"
    if not path.exists():
        return None
    cv = _read_json(path)
    if (cv.get("epochs") != config["training"]["epochs"] or cv.get("fold_ids") != list(range(N_FOLDS))
            or cv.get("protocol") != protocol or cv.get("config") != config):
        raise ValueError("cv_run.json configuration/protocol/fold list disagrees with fold artifacts")
    if "resolved_device" in cv and cv["resolved_device"] != resolved_device:
        raise ValueError("cv_run.json resolved_device disagrees with fold artifacts")
    rows = cv.get("folds", [])
    if len(rows) != N_FOLDS or {row.get("fold_id") for row in rows} != set(range(N_FOLDS)):
        raise ValueError("cv_run.json must identify every fold exactly once")
    for row in rows:
        index = row["fold_id"]
        if row.get("roles") != get_fold(index).to_dict() or row.get("status") != "completed":
            raise ValueError("cv_run.json contains incomplete or mismatched fold roles")
        _same_path(row.get("run_dir"), out_dir / f"fold_{index:02d}", "run_dir")
    return cv


def aggregate_oof(out_dir: Path, *, root: Path = DATA_ROOT) -> dict:
    """Validate thirteen folds with identical configuration/device and pool OOF.

    Header-only stream validation proves scores cover the original 50 Hz clock.
    CSVs must reproduce their frozen scores/thresholds at submission precision.
    Each CSV is rescored independently before pooling; any changed event count
    or F1 aborts aggregation. Zero-event streams remain in durations/manifest.
    """
    out_dir, root = Path(out_dir), Path(root)
    expected = {f"fold_{i:02d}" for i in range(N_FOLDS)}
    found = {path.name for path in out_dir.glob("fold_*") if path.is_dir()}
    if found != expected:
        raise ValueError(f"OOF requires exactly thirteen fold folders; missing={sorted(expected-found)}, "
                         f"unexpected={sorted(found-expected)}")
    payloads, arrays, durations = [], {}, {}
    common_protocol = common_config = common_device = None
    for index in range(N_FOLDS):
        folder = out_dir / f"fold_{index:02d}"
        run, manifest, report, values, hi = _validate_fold(folder, index)
        if common_protocol is None:
            common_protocol, common_config = run["protocol"], run["effective_config"]
            common_device = run["runtime"]["device"]
        elif run["protocol"] != common_protocol or run["effective_config"] != common_config:
            raise ValueError(f"{folder.name}: every fold must use identical protocol and configuration")
        if run["runtime"]["device"] != common_device:
            raise ValueError(f"{folder.name}: every fold must use the same resolved device")
        sid = get_fold(index).test_stream_id
        if sid in arrays:
            raise ValueError(f"{folder.name}: duplicate held-out stream {sid}")
        n_frames = validate_raw_stream(sid, root)
        if len(values) != n_frames:
            raise ValueError(f"{folder.name}: scores do not cover the full original HDF5 frame count")
        arrays[sid], durations[sid] = values, n_frames / RATE_HZ
        payloads.append((folder, run, manifest, report, hi))
    if set(arrays) != set(TRAIN_STREAM_IDS):
        raise ValueError("OOF stream IDs must equal train_00 through train_12")
    cv = _check_cv_manifest(out_dir, common_protocol, common_config, common_device)
    # Shared implementation preserves official flagged semantics and filters IDs
    # before parsing annotation values; it never opens a validation HDF5 file.
    ground = _subset_ground_truth(root, durations)
    predictions, fold_rows, fold_reports = [], [], []
    for index, (folder, run, manifest, saved_report, hi) in enumerate(payloads):
        sid = get_fold(index).test_stream_id
        preds = validate_predictions(folder / "predictions_test.csv", {sid: durations[sid]})
        if preds != _rounded_events(sid, arrays[sid], hi, common_protocol):
            raise ValueError(f"{folder.name}: prediction CSV disagrees with frozen scores/threshold")
        if manifest.get("n_predictions") != len(preds):
            raise ValueError(f"{folder.name}: n_predictions disagrees with CSV")
        subset_gt = [event for event in ground if event["stream_id"] == sid]
        report = evaluate(subset_gt, preds, {sid: durations[sid]})
        _check_report(saved_report, report, folder.name)
        predictions.extend(preds)
        fold_reports.append(report)
        primary = report["by_theta"]["0.3"]
        fold_rows.append({
            "fold_id": index, "stream_id": sid, "best_epoch": run["best_epoch"], "threshold": hi,
            "n_frames": len(arrays[sid]), "n_predictions": len(preds), "hours": durations[sid] / 3600,
            "f1_mean": report["ranking_score"]["f1_mean"],
            **{key: primary[key] for key in ("tp", "fp", "fn", "precision", "recall", "f1",
                                            "false_alarms_per_hour", "n_ignored_predictions")},
            "checkpoint_sha256": hashlib.sha256((folder / "best.pt").read_bytes()).hexdigest(),
            "csv_roundtrip_verified": True,
        })
    report = evaluate(ground, predictions, durations)
    pooled_counts = {}
    for theta, result in report["by_theta"].items():
        totals = {key: sum(fold["by_theta"][theta][key] for fold in fold_reports)
                  for key in ("tp", "fp", "fn", "n_ignored_ground_truth", "n_ignored_predictions")}
        if any(result[key] != total for key, total in totals.items()):
            raise ValueError(f"Pooled evaluator and sum of fold counts disagree at tIoU {theta}")
        denominator = 2 * totals["tp"] + totals["fp"] + totals["fn"]
        expected_f1 = 2 * totals["tp"] / denominator if denominator else 0.0
        if not math.isclose(result["f1"], expected_f1, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Pooled F1 is not derived from pooled TP/FP/FN at tIoU {theta}")
        pooled_counts[theta] = {**totals, "f1": expected_f1}
    files = {name: out_dir / name for name in (
        "oof_report.json", "oof_predictions.csv", "oof_scores.npz", "oof_manifest.json", "fold_summary.csv",
    )}
    manifest = {
        "schema_version": 1, "analysis_mode": "gru_train_only_oof", "n_folds": N_FOLDS,
        "epochs": common_config["training"]["epochs"],
        "stream_ids": list(TRAIN_STREAM_IDS), "n_frames": {sid: len(arrays[sid]) for sid in TRAIN_STREAM_IDS},
        "n_predictions": len(predictions), "thresholds": {row["stream_id"]: row["threshold"] for row in fold_rows},
        "threshold_source": "Frozen separately within each fold using only its two tune streams",
        "aggregation": "Official pooled event counts; F1 is not the arithmetic mean of thirteen fold F1s",
        "protocol": common_protocol, "config": common_config, "resolved_device": common_device,
        "folds": fold_rows, "pooled_counts": pooled_counts,
        "data_guard": {"train_only": True, "validation_accessed": False, "oof_threshold_tuning": False},
        "data_root": str(root.resolve()), "source_provenance": cv.get("source_provenance") if cv else None,
        "artifacts": {name: str(path.resolve()) for name, path in files.items()},
    }
    # Write only after every fold has passed, so incomplete/invalid runs cannot
    # leave newly generated OOF reports looking like a completed experiment.
    write_submission([Prediction(**pred) for pred in predictions], files["oof_predictions.csv"])
    np.savez_compressed(files["oof_scores.npz"], **arrays)
    files["oof_report.json"].write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                                        encoding="utf-8")
    with files["fold_summary.csv"].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fold_rows[0]))
        writer.writeheader()
        writer.writerows(fold_rows)
    files["oof_manifest.json"].write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False),
                                          encoding="utf-8")
    return {**manifest, "report": report}
