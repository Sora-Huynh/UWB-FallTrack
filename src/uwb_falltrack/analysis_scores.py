"""Stage 01: reproducible offline fall-likeness and false-alarm analysis.

Run ``python -m uwb_falltrack.analysis_scores`` for TRAIN-only LOSO analysis.
Scores use ALL 368 signed CIR values: interpolate repeated frames, difference
successive float32 frames, sum squares over radars/range in float64, then apply
a centred 25-frame moving average (SciPy ``reflect`` boundaries). Neither the
cropped/logged/normalised feature cache nor composition labels enter the score.

Each of 13 folds fits its threshold on 12 training streams and evaluates only
the held-out training stream. No validation stream or legacy validation cache
is opened. The separate all-13-stream threshold is for handoff only, not OOF
evaluation. Grouping uses the merged shared Duy module exactly as implemented;
this module neither replaces nor modifies the teammate's grouping algorithm.
Interpolation and centred smoothing use future samples; alarms are offline
intervals, and ``t_alarm=t_start`` is not measured real-time detection latency.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import inspect
import json
import time
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import roc_auc_score

from uwb_falltrack.config import EXPERIMENTS_DIR
from uwb_falltrack.io import DATA_ROOT, RATE_HZ, FallEvent, frame_labels, list_streams, stream_path
from uwb_falltrack.preprocess import fill_repeated_frames
import uwb_falltrack.preprocess as preprocessing

CONFIG = {
    "version": 2, "analysis_mode": "train_only_loso", "rate_hz": RATE_HZ, "smooth_frames": 25,
    "smooth_mode": "reflect", "target_frame_recall": 0.9,
    "threshold_quantile": 0.1, "quantile_method": "lower",
    "comparison": ">=", "merge_gap_frames_strictly_less_than": 40,
    "minimum_merged_frames": 30, "primary_tiou": 0.3,
    "ignore_margin_s": 2.0, "sample_seed": 2027,
}
TRAIN_STREAM_IDS = tuple(f"train_{i:02d}" for i in range(13))
DEFAULT_OUT = EXPERIMENTS_DIR / "fall_likeness_train_only"


def _require_train_id(stream_id: str) -> None:
    if stream_id not in TRAIN_STREAM_IDS:
        raise ValueError(f"TRAIN-only analysis accepts train_00..train_12; got {stream_id!r}")


def _require_training_streams(streams) -> None:
    if set(streams) != set(TRAIN_STREAM_IDS) or len(streams) != 13:
        raise ValueError("LOSO requires exactly the 13 training streams train_00..train_12")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_grouping_provider(out_dir: Path | None = None):
    """Use the merged shared module as-is; never import a legacy snapshot."""
    try:
        module = importlib.import_module("uwb_falltrack.analysis")
    except ModuleNotFoundError as exc:
        if exc.name != "uwb_falltrack.analysis":
            raise
        raise RuntimeError("Shared uwb_falltrack.analysis is required; merge Duy's stage00 dependency first") from exc
    path = Path(module.__file__)
    metadata = {"provider": "shared_analysis_module", "source_path": str(path), "sha256": _sha256(path),
                "implementation_policy": "use shared grouping as-is, including chronological join painting"}
    names = list(module.GROUPS)
    if len(names) != len(set(names)) or not {"fall", "fall_flagged"}.issubset(names):
        raise ValueError("Invalid GROUPS from grouping dependency")
    metadata["group_names"] = names
    return module, metadata


def frame_targets(groups: np.ndarray, group_names: list[str]) -> np.ndarray:
    """1 = evaluable fall, 0 = negative, -1 = flagged (never a negative)."""
    labels = np.zeros(len(groups), dtype=np.int8)
    labels[groups == group_names.index("fall_flagged")] = -1
    labels[groups == group_names.index("fall")] = 1
    return labels


def score_stream(cir: np.ndarray, chunk_frames: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Return raw energy and smoothed score; avoid a full float64 CIR cube."""
    if cir.ndim != 3 or cir.shape[0] != 3 or cir.shape[2] != 368 or cir.shape[1] < 1:
        raise ValueError("Expected nonempty (3, T, 368) CIR")
    if not np.isfinite(cir).all():
        raise ValueError("CIR contains nonfinite values")
    filled = fill_repeated_frames(cir)
    energy = np.zeros(filled.shape[1], dtype=np.float64)
    for start in range(1, filled.shape[1], chunk_frames):
        stop = min(filled.shape[1], start + chunk_frames)
        delta = filled[:, start:stop] - filled[:, start - 1:stop - 1]
        energy[start:stop] = np.einsum("rtb,rtb->t", delta, delta, dtype=np.float64)
    scores = uniform_filter1d(energy, CONFIG["smooth_frames"], mode=CONFIG["smooth_mode"])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite fall-likeness scores")
    return energy, scores


def fit_threshold(train_scores: np.ndarray, train_labels: np.ndarray) -> dict:
    """Fit evaluable TRAIN fall frames; lower quantile and >= guarantee >=90%."""
    positive = np.asarray(train_scores)[np.asarray(train_labels) == 1]
    if not len(positive) or not np.isfinite(positive).all():
        raise ValueError("Need finite evaluable training fall scores")
    value = float(np.quantile(positive, CONFIG["threshold_quantile"], method=CONFIG["quantile_method"]))
    return {"value": value, "target_recall": 0.9, "quantile": 0.1,
            "quantile_method": CONFIG["quantile_method"], "comparison": ">=",
            "actual_train_frame_recall": float(np.mean(positive >= value)),
            "n_training_fall_frames": len(positive)}


def fit_loso_thresholds(streams: dict) -> dict[str, dict]:
    """Fit 13 independent fold thresholds; a held-out stream never contributes."""
    _require_training_streams(streams)
    positives = {sid: np.asarray(streams[sid]["scores"])[np.asarray(streams[sid]["labels"]) == 1]
                 for sid in TRAIN_STREAM_IDS}
    folds = {}
    for held_out in TRAIN_STREAM_IDS:
        fit_ids = [sid for sid in TRAIN_STREAM_IDS if sid != held_out]
        assert held_out not in fit_ids and len(fit_ids) == 12
        fit_scores = np.concatenate([positives[sid] for sid in fit_ids])
        info = fit_threshold(fit_scores, np.ones(len(fit_scores), dtype=np.int8))
        folds[held_out] = {"held_out_stream_id": held_out, "fit_stream_ids": fit_ids,
                           "threshold": info["value"], "threshold_info": info,
                           "training_frame_recall": info["actual_train_frame_recall"],
                           "n_training_fall_frames": info["n_training_fall_frames"],
                           "held_out_frame_recall": _recall(streams[held_out]["scores"], streams[held_out]["labels"], info["value"])}
    return folds


def alarms_from_scores(scores: np.ndarray, threshold: float) -> list[dict]:
    """Merge gaps with <40 missing frames, then retain intervals >=30 frames."""
    active = np.asarray(scores) >= threshold
    transitions = np.diff(np.r_[False, active, False].astype(np.int8))
    starts, stops = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
    merged = []
    for start, stop in zip(starts, stops):
        if merged and int(start) - merged[-1][1] < CONFIG["merge_gap_frames_strictly_less_than"]:
            merged[-1][1] = int(stop)
        else:
            merged.append([int(start), int(stop)])
    events = []
    for start, stop in merged:
        if stop - start < CONFIG["minimum_merged_frames"]:
            continue
        peak = start + int(np.argmax(scores[start:stop]))  # earliest peak breaks ties
        events.append({"t_start": start / RATE_HZ, "t_end": stop / RATE_HZ,
                       "score": float(scores[peak]), "t_alarm": start / RATE_HZ,
                       "peak_frame": peak})
    return events


def classify_alarms(ground: list[dict], predictions: list[dict], theta: float = 0.3) -> list[dict]:
    """Independent official-rule matching, preserving one result per prediction.

    This does not call the evaluator's private matcher. Every aggregate is later
    reconciled against its public ``evaluate`` report before files are delivered.
    """
    scored = [event for event in ground if not event["ignore"]]
    ignored = [event for event in ground if event["ignore"]]
    used = set()
    result = [{"status": "fp", "matched_gt_start": None,
               "matched_gt_end": None, "tiou": None} for _ in predictions]
    for index in sorted(range(len(predictions)), key=lambda i: predictions[i]["score"], reverse=True):
        pred = predictions[index]
        best, best_iou = None, -1.0
        for gt_index, event in enumerate(scored):
            if gt_index in used:
                continue
            overlap = max(0.0, min(pred["t_end"], event["t_end"]) - max(pred["t_start"], event["t_start"]))
            union = pred["t_end"] - pred["t_start"] + event["t_end"] - event["t_start"] - overlap
            iou = overlap / union
            if iou >= theta and iou > best_iou:
                best, best_iou = gt_index, iou
        if best is not None:
            used.add(best)
            event = scored[best]
            result[index] = {"status": "tp", "matched_gt_start": event["t_start"],
                             "matched_gt_end": event["t_end"], "tiou": best_iou}
    for pred, row in zip(predictions, result):
        if row["status"] != "tp" and any(
            min(pred["t_end"], e["t_end"] + 2.0) > max(pred["t_start"], e["t_start"] - 2.0)
            for e in ignored
        ):
            row["status"] = "ignored"
        row["overlaps_evaluable_fall"] = any(
            min(pred["t_end"], e["t_end"]) > max(pred["t_start"], e["t_start"])
            for e in scored
        )
    return result


def _auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    keep = labels >= 0
    if len(np.unique(labels[keep])) < 2:
        return None
    return float(roc_auc_score(labels[keep], scores[keep]))


def _recall(scores: np.ndarray, labels: np.ndarray, threshold: float) -> float | None:
    positive = labels == 1
    return float(np.mean(scores[positive] >= threshold)) if positive.any() else None


def _fingerprint(root: Path, stream_id: str, grouping_metadata: dict) -> tuple[str, dict]:
    _require_train_id(stream_id)  # Reject val/test before stat, cache access or HDF5 IO.
    path = stream_path(stream_id, root)
    stat = path.stat()
    identity = {
        "stream_id": stream_id, "hdf5": {"path": str(path.resolve()), "size": stat.st_size,
                                          "mtime_ns": stat.st_mtime_ns},
        "csv_sha256": {n: _sha256(root / n) for n in ("streams_events.csv", "streams_composition.csv")},
        "preprocessing_sha256": _sha256(Path(preprocessing.__file__)),
        "analysis_sha256": _sha256(Path(__file__)), "config": CONFIG,
        "grouping": grouping_metadata,
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return digest, identity


def _cached_stream(root: Path, out_dir: Path, stream_id: str, provider, metadata: dict,
                   events: list, force: bool) -> dict:
    _require_train_id(stream_id)
    digest, identity = _fingerprint(root, stream_id, metadata)
    cache_path = out_dir / "cache" / f"{stream_id}.npz"
    if cache_path.exists() and not force:
        with np.load(cache_path, allow_pickle=False) as handle:
            old = json.loads(str(handle["metadata_json"].item()))
            if old.get("fingerprint") == digest:
                data = {key: handle[key].copy() for key in ("energy", "scores", "groups", "labels")}
                data["metadata"] = old
                return data
    with h5py.File(stream_path(stream_id, root), "r") as handle:
        n_frames = handle["cir"].shape[1]
        cir = handle["cir"][:]
    stream_events = [event for event in events if event.stream_id == stream_id]
    duration = n_frames / RATE_HZ
    if not all(0 <= e.t_start < e.t_end <= duration + 1e-6 for e in stream_events):
        raise ValueError(f"{stream_id}: invalid annotated event bounds")
    kwargs = {"root": root} if "root" in inspect.signature(provider.frame_groups).parameters else {}
    if not kwargs and root.resolve() != DATA_ROOT.resolve():
        raise ValueError("Grouping dependency does not support the requested dataset root")
    groups = np.asarray(provider.frame_groups(stream_id, **kwargs))
    names = metadata["group_names"]
    if groups.shape != (n_frames,) or not np.issubdtype(groups.dtype, np.integer):
        raise ValueError(f"{stream_id}: invalid grouping shape or dtype")
    if np.any((groups < 0) | (groups >= len(names))):
        raise ValueError(f"{stream_id}: not every frame has exactly one valid group")
    groups = groups.astype(np.int16)
    labels = frame_targets(groups, names)
    # Independently ensure grouping cannot reclassify a flagged fall as negative.
    good = frame_labels([e for e in stream_events if not e.flagged], n_frames).astype(bool)
    bad = frame_labels([e for e in stream_events if e.flagged], n_frames).astype(bool)
    if not np.array_equal(labels == 1, good) or not np.array_equal(labels == -1, bad & ~good):
        raise ValueError(f"{stream_id}: grouping and independent event masks disagree")
    energy, scores = score_stream(cir)
    del cir
    meta = {"fingerprint": digest, "inputs": identity, "n_frames": n_frames,
            "group_counts": np.bincount(groups, minlength=len(names)).tolist()}
    np.savez_compressed(cache_path, energy=energy, scores=scores, groups=groups, labels=labels,
                        metadata_json=json.dumps(meta, ensure_ascii=False))
    return {"energy": energy, "scores": scores, "groups": groups, "labels": labels, "metadata": meta}


def _group_rows(split: str, streams: dict, names: list[str], composition: list[dict],
                alarms: list[dict], thresholds: dict[str, float], hours: float, samples: dict) -> list[dict]:
    rows = []
    rng = np.random.default_rng(CONFIG["sample_seed"])
    for index, name in enumerate(names):
        parts, source_segments, recordings, stream_ids = [], set(), set(), set()
        exceeds = 0
        for sid, data in streams.items():
            selected = data["groups"] == index
            if selected.any():
                parts.append(data["scores"][selected])
                exceeds += int(np.count_nonzero(data["scores"][selected] >= thresholds[sid]))
                stream_ids.add(sid)
            for piece in composition:
                if piece["stream_id"] != sid:
                    continue
                start = max(0, round(float(piece["t_start"]) * RATE_HZ))
                stop = min(len(selected), round(float(piece["t_end"]) * RATE_HZ))
                if selected[start:stop].any():
                    source_segments.add(piece["segment_id"])
                    recordings.add(piece["path"])
        values = np.concatenate(parts) if parts else np.array([], dtype=np.float64)
        count = len(values)
        q = np.quantile(values, [0, .1, .25, .5, .75, .9, .95, .99, 1]) if count else [None] * 9
        fp = sum(a["status"] == "fp" and a["peak_group"] == name for a in alarms)
        exposure_h = count / RATE_HZ / 3600
        row = {"split": split, "group": name, "n_frames": count,
               "seconds": count / RATE_HZ, "hours": exposure_h,
               "n_source_segments": len(source_segments), "n_source_recordings": len(recordings),
               "n_streams": len(stream_ids), "n_exceed": exceeds,
               "exceed_fraction": exceeds / count if count else None,
               "exceed_pct": 100 * exceeds / count if count else None,
               **dict(zip(("score_min", "p10", "p25", "median", "p75", "p90", "p95", "p99", "score_max"),
                          [float(v) if v is not None else None for v in q])),
               "fp_count": fp, "fp_per_group_hour": fp / exposure_h if exposure_h else None,
               "fp_per_split_hour": fp / hours,
               "is_negative_group": name not in {"fall", "fall_flagged"},
               "rank_nonfall_fp_per_group_hour": None}
        rows.append(row)
        sample = values if count <= 3000 else values[rng.choice(count, 3000, replace=False)]
        samples[f"{split}__{index}"] = sample
    ranked = sorted((r for r in rows if r["is_negative_group"] and r["n_frames"]),
                    key=lambda r: (-r["fp_per_group_hour"], -r["fp_count"], r["group"]))
    for rank, row in enumerate(ranked, 1):
        row["rank_nonfall_fp_per_group_hour"] = rank
    return rows


def _train_metadata(root: Path) -> tuple[list[dict], list[FallEvent]]:
    """Filter shared metadata rows before parsing any held-out validation values."""
    with (root / "streams_composition.csv").open(encoding="utf-8", newline="") as handle:
        composition = [row for row in csv.DictReader(handle) if row["stream_id"] in TRAIN_STREAM_IDS]
    events = []
    truthy = {"1", "true", "yes"}
    with (root / "streams_events.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["stream_id"] not in TRAIN_STREAM_IDS:
                continue
            events.append(FallEvent(
                stream_id=row["stream_id"], event_id=row["event_id"],
                t_start=float(row["t_start"]), t_end=float(row["t_end"]),
                fall_type=row["fall_type"], quality=row["quality"],
                needs_review=row["needs_review"].strip().lower() in truthy,
                ignore=row["ignore"].strip().lower() in truthy,
            ))
    return composition, events


def evaluate_loso(streams: dict, folds: dict, ground: list[dict], group_names: list[str],
                  out_dir: Path) -> tuple[dict, list[dict], list[dict]]:
    """Evaluate held-stream predictions and reconcile every TP/FP/ignored label."""
    from abc2027.evaluate import evaluate, validate_predictions

    _require_training_streams(streams)
    _require_training_streams(folds)
    if any(event["stream_id"] not in TRAIN_STREAM_IDS for event in ground):
        raise ValueError("OOF ground truth must contain training streams only")
    durations = {sid: len(streams[sid]["scores"]) / RATE_HZ for sid in TRAIN_STREAM_IDS}
    candidates, predictions = {}, []
    for sid in TRAIN_STREAM_IDS:
        fold = folds[sid]
        if fold["held_out_stream_id"] != sid or set(fold["fit_stream_ids"]) != set(TRAIN_STREAM_IDS) - {sid}:
            raise ValueError(f"{sid}: invalid or leaking LOSO fold")
        candidates[sid] = alarms_from_scores(streams[sid]["scores"], fold["threshold"])
        predictions.extend({"stream_id": sid, **{k: p[k] for k in ("t_start", "t_end", "score", "t_alarm")}}
                           for p in candidates[sid])
    prediction_path = out_dir / "predictions_train_oof.csv"
    _write_csv(prediction_path, predictions, ["stream_id", "t_start", "t_end", "score", "t_alarm"])
    official_predictions = validate_predictions(prediction_path, durations)
    report = evaluate(ground, official_predictions, durations, .3)
    _write_json(out_dir / "official_report_train_oof.json", report)
    fold_rows, alarm_rows = [], []
    for sid in TRAIN_STREAM_IDS:
        data, fold = streams[sid], folds[sid]
        local_gt = [event for event in ground if event["stream_id"] == sid]
        local_preds = [p for p in official_predictions if p["stream_id"] == sid]
        classes = classify_alarms(local_gt, local_preds)
        counts = Counter(row["status"] for row in classes)
        local_report = evaluate(ground, local_preds, {sid: durations[sid]}, .3)
        main = local_report["primary"]
        for status, field in (("tp", "tp"), ("fp", "fp"), ("ignored", "n_ignored_predictions")):
            if counts[status] != main[field]:
                raise AssertionError(f"{sid}: independent matching differs from official {field}")
        for index, (pred, candidate, classification) in enumerate(zip(local_preds, candidates[sid], classes)):
            peak = candidate["peak_frame"]
            alarm_rows.append({"split": "train_oof", "stream_id": sid, "event_index": index,
                               **{k: pred[k] for k in ("t_start", "t_end", "score", "t_alarm")},
                               "peak_frame": peak, "peak_time": peak / RATE_HZ,
                               "peak_group": group_names[int(data["groups"][peak])], **classification})
        fold_rows.append({
            "stream_id": sid, "threshold": fold["threshold"],
            "training_frame_recall": fold["training_frame_recall"],
            "n_training_fall_frames": fold["n_training_fall_frames"],
            "n_fall_frames": int(np.sum(data["labels"] == 1)),
            "frame_auc": _auc(data["scores"], data["labels"]),
            "frame_recall": _recall(data["scores"], data["labels"], fold["threshold"]),
            "n_predictions": len(local_preds), "tp": main["tp"], "fp": main["fp"],
            "fn": main["fn"], "ignored_predictions": main["n_ignored_predictions"],
            "precision": main["precision"], "recall": main["recall"], "f1": main["f1"],
            "f1_mean": local_report["ranking_score"]["f1_mean"],
            "false_alarms_per_hour": main["false_alarms_per_hour"],
            "hours": durations[sid] / 3600, "n_frames": len(data["scores"]),
        })
    return report, fold_rows, alarm_rows


def run_analysis(root: Path = DATA_ROOT, out_dir: Path = DEFAULT_OUT, force: bool = False) -> dict:
    """Run all 13 TRAIN folds. Never read validation HDF5 or any legacy cache."""
    root, out_dir = Path(root).resolve(), Path(out_dir).resolve()
    legacy_out = EXPERIMENTS_DIR / "fall_likeness"
    if out_dir == legacy_out.resolve():
        raise ValueError("Use a fresh TRAIN-only output directory, not the legacy train+validation output")
    ids = list_streams("train", root)
    _require_training_streams(ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cache").mkdir(exist_ok=True)
    provider, grouping_metadata = load_grouping_provider()
    names = grouping_metadata["group_names"]
    composition, events = _train_metadata(root)
    ground = [{"stream_id": e.stream_id, "t_start": e.t_start, "t_end": e.t_end, "ignore": e.flagged}
              for e in events]
    streams = {}
    for sid in TRAIN_STREAM_IDS:
        started = time.perf_counter()
        streams[sid] = _cached_stream(root, out_dir, sid, provider, grouping_metadata, events, force)
        print(f"{sid}: {len(streams[sid]['scores'])} frames, {time.perf_counter() - started:.1f}s", flush=True)
    folds = fit_loso_thresholds(streams)
    report, fold_rows, alarm_rows = evaluate_loso(streams, folds, ground, names, out_dir)
    thresholds = {sid: folds[sid]["threshold"] for sid in TRAIN_STREAM_IDS}
    samples = {}
    hours = sum(len(data["scores"]) for data in streams.values()) / RATE_HZ / 3600
    group_rows = _group_rows("train_oof", streams, names, composition, alarm_rows, thresholds, hours, samples)
    if sum(row["n_frames"] for row in group_rows) != sum(len(data["scores"]) for data in streams.values()):
        raise AssertionError("Group exposures do not cover all training frames")
    if sum(row["fp_count"] for row in group_rows) != report["primary"]["fp"]:
        raise AssertionError("Attributed OOF FP counts differ from official FP count")
    if not np.isclose(sum(row["fp_per_split_hour"] for row in group_rows), report["primary"]["false_alarms_per_hour"]):
        raise AssertionError("OOF FP split-hour contributions do not reconcile")
    scores = np.concatenate([streams[sid]["scores"] for sid in TRAIN_STREAM_IDS])
    labels = np.concatenate([streams[sid]["labels"] for sid in TRAIN_STREAM_IDS])
    n_positive = int(np.count_nonzero(labels == 1))
    caught_positive = sum(int(np.count_nonzero((data["labels"] == 1) & (data["scores"] >= thresholds[sid])))
                          for sid, data in streams.items())
    main = report["primary"]
    oof_metrics = {
        "n_streams": 13, "n_frames": len(scores), "duration_seconds": len(scores) / RATE_HZ,
        "hours": hours, "n_fall_frames": n_positive,
        "n_flagged_frames": int(np.count_nonzero(labels == -1)),
        "frame_auc": _auc(scores, labels), "frame_auc_kind": "pooled_raw_descriptive",
        "frame_recall": caught_positive / n_positive if n_positive else None,
        "n_predictions": len(alarm_rows), "f1_mean": report["ranking_score"]["f1_mean"],
        **{key: main[key] for key in ("tp", "fp", "fn", "precision", "recall", "f1", "false_alarms_per_hour", "n_ignored_predictions")},
        "event_report": report,
    }
    handoff = fit_threshold(scores, labels)
    handoff.update({"purpose": "handoff_only", "fit_stream_ids": list(TRAIN_STREAM_IDS),
                    "used_for_oof_evaluation": False})
    _write_csv(out_dir / "group_metrics.csv", group_rows)
    _write_csv(out_dir / "fold_metrics.csv", fold_rows)
    _write_csv(out_dir / "stream_metrics.csv", fold_rows)
    alarm_fields = ["split", "stream_id", "event_index", "t_start", "t_end", "score", "t_alarm",
                    "peak_frame", "peak_time", "peak_group", "status", "matched_gt_start",
                    "matched_gt_end", "tiou", "overlaps_evaluable_fall"]
    _write_csv(out_dir / "alarm_events.csv", alarm_rows, alarm_fields)
    np.savez_compressed(out_dir / "plot_distributions.npz", **samples)
    summary = {
        "analysis_mode": "train_only_loso", "config": CONFIG,
        "training_stream_ids": list(TRAIN_STREAM_IDS), "dataset_root": str(root), "output_dir": str(out_dir),
        "group_names": names, "grouping_provider": grouping_metadata,
        "score_definition": "sum over 3 radars and all 368 values of squared float32 frame differences after repeated-frame interpolation; float64 sum; centred uniform_filter1d(size=25,mode=reflect)",
        "threshold": handoff, "oof_metrics": oof_metrics,
        "cross_validation": {"method": "leave_one_stream_out", "n_folds": 13,
                             "folds": [folds[sid] for sid in TRAIN_STREAM_IDS]},
        "scope": {"loaded_stream_ids": list(streams), "validation_hdf5_reads": 0,
                  "validation_cache_files_loaded": 0, "shared_grouping_modified": False},
        "interpretation": {
            "protocol": "Every OOF alarm and group exceedance uses its held-out stream's threshold, fitted only on positive frames of the other 12 TRAIN streams. The all-13 threshold is handoff-only and never substitutes for a fold threshold.",
            "frame_auc": "Pooled raw-score AUC is descriptive separability of these training recordings, not a tuned OOF classifier or independent validation estimate.",
            "generalisation": "LOSO holds out a stream, not a person or original recording. Synthetic streams can reuse activity recording paths, so folds are not subject-independent. These results do not restore the independence of previously inspected validation data.",
            "offline": "Interpolation uses future real frames; centred smoothing looks ahead 12 frames (0.24s). t_alarm=start is an offline convention, not measured causal latency.",
            "labels": "Frame AUC excludes fall_flagged intervals, never treating them as negatives. Evaluated falls win if labels overlap.",
            "grouping": "Use the merged shared Duy grouping as-is; chronological overlapping join assignment is preserved, not patched here.",
            "fp_attribution": "One official FP is attributed once to the group at its earliest maximum score in the full merged interval. An FP peaking in fall is a localisation/duplicate error, not an ADL confusion.",
            "denominators": "fp_per_group_hour uses full assigned group exposure; expanded ignore zones are not subtracted. fp_per_split_hour uses all TRAIN OOF time, matching official FP/h. Contributions sum to official FP/h; per-group rates must not be summed.",
            "source_counts": "Distinct composition segments/recording paths overlapping at least one assigned frame of the group; crossfades can contribute to both source pieces. Report these counts for small groups.",
            "cache_fingerprint": "Only train_00..train_12 caches may be loaded. HDF5 absolute path/size/mtime_ns; SHA256 of shared metadata CSVs and preprocessing/analysis/shared grouping sources plus settings. HDF5 content is not rehashed in full.",
            "samples": "plot_distributions.npz contains deterministic <=3000 raw scores/group under train_oof__index; no common OOF threshold exists. Exact quantiles/exposures use all frames.",
        },
        "outputs": {name: str(out_dir / name) for name in (
            "summary.json", "group_metrics.csv", "fold_metrics.csv", "stream_metrics.csv", "alarm_events.csv",
            "plot_distributions.npz", "predictions_train_oof.csv", "official_report_train_oof.json")},
    }
    _write_json(out_dir / "summary.json", summary)
    print(f"TRAIN LOSO: pooled raw AUC={oof_metrics['frame_auc']:.4f}, "
          f"OOF frame recall={oof_metrics['frame_recall']:.4f}, "
          f"OOF event F1 mean={oof_metrics['f1_mean']:.4f}, FP={main['fp']}", flush=True)
    print(f"All-13 threshold={handoff['value']:.9g} (handoff only, not OOF evaluation)", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true", help="Recompute cached TRAIN stream scores")
    args = parser.parse_args(argv)
    run_analysis(root=args.root, out_dir=args.out, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
