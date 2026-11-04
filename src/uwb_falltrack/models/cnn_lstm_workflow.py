# Train and predict CNN-BiLSTM using the shared protocol, optimized for RTX 4060 GPU.
from __future__ import annotations

import copy
import csv
import hashlib
import json
import platform
import random
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from uwb_falltrack.config import DATA_ROOT, PROCESSED_DIR, ROOT, raw_root
from uwb_falltrack.model_configs.cnn_lstm import CONFIG
from uwb_falltrack.modeling import (
    CACHE_KIND,
    CHANNEL_NAMES,
    N_FEATURE_BINS,
    PREPROCESS_PARAMS,
    PREPROCESS_SHA256,
    TRAIN_STREAM_IDS,
    _source_identity,
    fit_norm_stats,
    get_fold,
    load_fold_stream,
    load_norm_stats,
    load_protocol,
    save_norm_stats,
    validate_frame_scores,
    validate_raw_stream,
)
from uwb_falltrack.models.cnn_lstm import FallCNNBiLSTM, masked_bce
from uwb_falltrack.postprocess import events_from_probs
from uwb_falltrack.submission import Prediction, read_submission, write_submission
from uwb_falltrack.windows import StreamData, get_window, sliding_starts, stitch


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; choose --device cpu explicitly if needed")
    return torch.device(name)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Enable Ada Lovelace / RTX 4060 TensorFloat-32 acceleration while keeping deterministic seeds
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def ensure_train_cache_metadata(processed_dir=PROCESSED_DIR, root=DATA_ROOT):
    """Ensure sidecar .json metadata exists when valid .npy caches from preprocess.py are present."""
    processed_dir = Path(processed_dir)
    root = Path(root)
    for sid in TRAIN_STREAM_IDS:
        npy_path = processed_dir / f"{sid}.npy"
        json_path = npy_path.with_suffix(".json")
        if npy_path.is_file() and not json_path.is_file():
            try:
                n_frames = validate_raw_stream(sid, root)
                arr = np.load(npy_path, mmap_mode="r", allow_pickle=False)
                if arr.shape == (6, n_frames, N_FEATURE_BINS) and arr.dtype == np.float32:
                    meta = {
                        "schema_version": 1,
                        "stream_id": sid,
                        "cache_kind": CACHE_KIND,
                        "channels": CHANNEL_NAMES,
                        "preprocess": PREPROCESS_PARAMS,
                        "source": _source_identity(sid, root),
                        "preprocess_sha256": PREPROCESS_SHA256,
                        "shape": list(arr.shape),
                    }
                    write_json(json_path, meta)
            except (OSError, ValueError):
                pass


class WindowDataset(Dataset):
    def __init__(self, streams, stats, protocol):
        self.streams, self.stats = streams, stats
        self.length = protocol["window"]["length_frames"]
        stride = protocol["window"]["stride_frames"]
        self.indices = [
            (i, start)
            for i, stream in enumerate(streams)
            for start in sliding_starts(stream.n_frames, self.length, stride)
        ]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i, start = self.indices[index]
        stream = self.streams[i]
        x, y = get_window(stream, start, self.stats, self.length)
        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            min(self.length, stream.n_frames - start),
        )


@torch.inference_mode()
def predict_stream(model, stream, stats, protocol, device, batch_size):
    # Predict every frame in one stream, including the end.
    model.eval()
    length = protocol["window"]["length_frames"]
    stride = protocol["window"]["stride_frames"]
    starts = sliding_starts(stream.n_frames, length, stride)
    rows = []
    use_cuda = device.type == "cuda"
    for offset in range(0, len(starts), batch_size):
        part = starts[offset : offset + batch_size]
        x = np.stack([get_window(stream, s, stats, length)[0] for s in part])
        xb = torch.from_numpy(x).to(device, non_blocking=use_cuda)
        lengths = torch.tensor([min(length, stream.n_frames - s) for s in part], device=device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_cuda):
            logits = model(xb, lengths)
        rows.append(torch.sigmoid(logits.float()).cpu().numpy())
    result = stitch(stream.n_frames, starts, np.concatenate(rows), length, stride)
    return validate_frame_scores(result, stream.n_frames)


def event_predictions(scores, threshold, protocol):
    post = protocol["postprocess"]
    return [
        Prediction(stream_id=sid, **event)
        for sid, values in scores.items()
        for event in events_from_probs(
            values,
            hi=threshold,
            lo_ratio=post["lo_ratio"],
            smooth=post["smooth_frames"],
            merge_gap_s=post["merge_gap_s"],
            min_len_s=post["min_len_s"],
            rate_hz=protocol["rate_hz"],
        )
    ]


class OfficialScorer:
    # Score only the selected streams, including streams with no predictions.
    def __init__(self, stream_ids, root=DATA_ROOT):
        from abc2027.evaluate import load_ground_truth, stream_durations

        self.ids = tuple(stream_ids)
        splits = {sid.rsplit("_", 1)[0] for sid in self.ids}
        if len(splits) != 1:
            raise ValueError("Scoring streams must belong to one split")
        all_durations = stream_durations(Path(root) / "streams" / next(iter(splits)))
        self.durations = {sid: all_durations[sid] for sid in self.ids}
        with (Path(root) / "streams_events.csv").open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            fields = reader.fieldnames
            selected = [row for row in reader if row["stream_id"] in self.ids]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(selected)
            self.ground = load_ground_truth(path, ignore_flagged=True)

    def score(self, predictions):
        from abc2027.evaluate import evaluate, validate_predictions

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            write_submission(predictions, path)
            checked = validate_predictions(path, self.durations)
        report = evaluate(self.ground, checked, self.durations, 0.3)
        value = float(report["ranking_score"]["f1_mean"])
        if not np.isfinite(value):
            raise ValueError("Official ranking score is not finite")
        return report


def select_threshold(scores, thresholds, protocol, scorer):
    candidates = []
    for threshold in thresholds:
        report = scorer.score(event_predictions(scores, threshold, protocol))
        candidates.append((float(report["ranking_score"]["f1_mean"]), threshold, report))
    # If F1 is tied, choose the higher threshold.
    score, threshold, report = max(candidates, key=lambda row: (row[0], row[1]))
    return score, threshold, report


def provenance():
    files = [
        ROOT / "configs/modeling/protocol.yaml",
        ROOT / "configs/modeling/splits.json",
        ROOT / "src/uwb_falltrack/preprocess.py",
        Path(__file__),
        Path(__file__).with_name("cnn_lstm.py"),
        ROOT / "src/uwb_falltrack/model_configs/cnn_lstm.py",
    ]
    files.extend(
        ROOT / "src/uwb_falltrack" / name
        for name in ["modeling.py", "windows.py", "postprocess.py", "submission.py", "io.py", "config.py"]
    )
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unknown"
    return {
        "git_commit": revision,
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files
        },
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "platform": platform.platform(),
    }


def train_fold(fold_id, run_dir, device, epochs=None, batch_size=None):
    fold, protocol = get_fold(fold_id), load_protocol()
    cfg = copy.deepcopy(CONFIG)
    if epochs is not None:
        cfg["epochs"] = epochs
    if batch_size is not None:
        cfg["batch_size"] = batch_size
    if cfg["epochs"] < 1 or cfg["batch_size"] < 1:
        raise ValueError("epochs and batch size must be positive")
    directory = Path(run_dir) / f"fold_{fold_id:02d}"
    directory.mkdir(parents=True, exist_ok=False)
    seed_all(protocol["seed"])
    start_time = time.perf_counter()
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    ensure_train_cache_metadata()
    print(f"fold={fold_id} fitting normalization from {list(fold.fit_stream_ids)}", flush=True)
    stats = fit_norm_stats(fold)
    save_norm_stats(stats, directory / "norm.npz")
    fit_streams = [load_fold_stream(fold, sid, stats, role="fit") for sid in fold.fit_stream_ids]
    tune_streams = [load_fold_stream(fold, sid, stats, role="tune") for sid in fold.tune_stream_ids]
    # Calculate class weights from fit labels only.
    positive = sum(int(np.count_nonzero(s.labels == 1)) for s in fit_streams)
    negative = sum(int(np.count_nonzero(s.labels == 0)) for s in fit_streams)
    if not positive or not negative:
        raise ValueError("Fit streams must contain both valid classes")
    pos_weight = min(negative / positive, cfg["max_pos_weight"])
    dataset = WindowDataset(fit_streams, stats, protocol)
    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=use_cuda,
        generator=torch.Generator().manual_seed(protocol["seed"]),
    )
    model = FallCNNBiLSTM(window_frames=protocol["window"]["length_frames"], **cfg["architecture"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        fused=use_cuda,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg["epochs"], 1), eta_min=cfg["learning_rate"] * 0.1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    scorer = OfficialScorer(fold.tune_stream_ids)
    meta = {
        "fold": fold.to_dict(),
        "protocol": protocol,
        "config": cfg,
        "seed": protocol["seed"],
        "pos_weight": pos_weight,
        "class_counts_fit": {"positive": positive, "negative": negative},
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if use_cuda else None,
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "selection": "pooled official event F1 on the two tune streams only",
        "offline": True,
        "provenance": provenance(),
    }
    write_json(directory / "manifest.json", meta)
    history, best, stale = [], -1.0, 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total_loss, valid_count = 0.0, 0
        epoch_start = time.perf_counter()
        for step, (x, y, lengths) in enumerate(loader, 1):
            x = x.to(device, non_blocking=use_cuda)
            y = y.to(device, non_blocking=use_cuda)
            lengths = lengths.to(device, non_blocking=use_cuda)
            count = int((y >= 0).sum().item())
            if not count:
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_cuda):
                logits = model(x, lengths)
                loss = masked_bce(logits, y, pos_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss; run again in a NEW directory with --device cpu to diagnose")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["grad_clip"], error_if_nonfinite=not use_cuda
            )
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * count
            valid_count += count
            if step == 1 or step % 25 == 0:
                print(
                    f"fold={fold_id} epoch={epoch} batch={step}/{len(loader)} loss={loss.item():.5f}",
                    flush=True,
                )
        scheduler.step()
        tune_scores = {
            s.stream_id: predict_stream(model, s, stats, protocol, device, cfg["batch_size"])
            for s in tune_streams
        }
        score, threshold, tune_report = select_threshold(tune_scores, cfg["thresholds"], protocol, scorer)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(valid_count, 1),
            "tune_f1_mean": score,
            "threshold": threshold,
            "epoch_seconds": time.perf_counter() - epoch_start,
        }
        history.append(row)
        write_json(directory / "history.json", history)
        print(
            f"fold={fold_id} epoch={epoch} tune_F1={score:.4f} threshold={threshold:.2f} "
            f"time={row['epoch_seconds']:.1f}s",
            flush=True,
        )
        # If F1 is tied, keep the earlier checkpoint.
        if score > best:
            best, stale = score, 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "architecture": cfg["architecture"],
                    "window_frames": protocol["window"]["length_frames"],
                    "epoch": epoch,
                    "threshold": threshold,
                    "fold_id": fold_id,
                    "protocol": protocol,
                    "provenance": meta["provenance"],
                },
                directory / "best.pt",
            )
            write_json(directory / "best_tune_report.json", tune_report)
            write_submission(
                event_predictions(tune_scores, threshold, protocol), directory / "predictions_tune.csv"
            )
        else:
            stale += 1
        if stale >= cfg["patience"]:
            break
    fit_seconds = time.perf_counter() - start_time
    # Load the held-out stream after selecting the model and threshold.
    checkpoint = torch.load(directory / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    held = load_fold_stream(fold, fold.test_stream_id, stats, role="test")
    infer_start = time.perf_counter()
    scores = predict_stream(model, held, stats, protocol, device, cfg["batch_size"])
    if use_cuda:
        torch.cuda.synchronize()
    infer_seconds = time.perf_counter() - infer_start
    np.save(directory / f"scores_{held.stream_id}.npy", scores.astype(np.float32))
    predictions = event_predictions({held.stream_id: scores}, checkpoint["threshold"], protocol)
    write_submission(predictions, directory / "predictions_test.csv")
    report = OfficialScorer([held.stream_id]).score(predictions)
    write_json(directory / "official_report.json", report)
    import psutil

    try:
        rss_mb = psutil.Process().memory_info().rss / 2**20
    except (psutil.Error, OSError):
        rss_mb = None
    meta.update(
        {
            "completed": True,
            "completed_stream_ids": [held.stream_id],
            "best_epoch": checkpoint["epoch"],
            "threshold": checkpoint["threshold"],
            "fit_and_tune_seconds": fit_seconds,
            "heldout_inference_seconds": infer_seconds,
            "process_rss_end_mb": rss_mb,
            "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated(device) / 2**20 if use_cuda else 0,
            "heldout_f1_mean": float(report["ranking_score"]["f1_mean"]),
        }
    )
    write_json(directory / "manifest.json", meta)
    print(f"DONE fold={fold_id} heldout_F1={meta['heldout_f1_mean']:.4f} -> {directory}", flush=True)


def aggregate_oof(run_dir):
    run_dir = Path(run_dir)
    predictions, completed = [], []
    signature = None
    for i in range(13):
        directory = run_dir / f"fold_{i:02d}"
        meta = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        fold = get_fold(i)
        if (
            not meta.get("completed")
            or meta["fold"] != fold.to_dict()
            or meta["completed_stream_ids"] != [fold.test_stream_id]
        ):
            raise ValueError(f"Incomplete or incompatible fold {i}")
        current = (meta["config"], meta["protocol"], meta["provenance"]["source_sha256"])
        if signature is not None and current != signature:
            raise ValueError("Fold configurations/protocol/source differ; do not pool them")
        signature = current
        rows = read_submission(directory / "predictions_test.csv")
        if any(p.stream_id != fold.test_stream_id for p in rows):
            raise ValueError(f"Wrong prediction streams in fold {i}")
        predictions.extend(rows)
        completed.append(fold.test_stream_id)
    write_submission(predictions, run_dir / "predictions_train_oof.csv")
    write_json(run_dir / "completed_streams.json", completed)
    report = OfficialScorer(completed).score(predictions)
    write_json(run_dir / "official_report_oof.json", report)
    print(f"OOF F1 mean={report['ranking_score']['f1_mean']:.4f}", flush=True)


def infer_checkpoint(fold_dir, split, output, device, batch_size=16):
    # Predict using a model trained on one fold.
    fold_dir = Path(fold_dir)
    checkpoint = torch.load(fold_dir / "best.pt", map_location=device, weights_only=True)
    fold = get_fold(checkpoint["fold_id"])
    protocol = checkpoint["protocol"]
    if protocol != load_protocol():
        raise ValueError("Shared protocol differs from the checkpoint")
    preprocessing_hash = hashlib.sha256((ROOT / "src/uwb_falltrack/preprocess.py").read_bytes()).hexdigest()
    source_hashes = {
        key.replace("\\", "/"): value for key, value in checkpoint["provenance"]["source_sha256"].items()
    }
    if preprocessing_hash != source_hashes["src/uwb_falltrack/preprocess.py"]:
        raise ValueError("Preprocessing source differs from training")
    stats = load_norm_stats(fold_dir / "norm.npz", fold=fold)
    model = FallCNNBiLSTM(
        window_frames=checkpoint["window_frames"], **checkpoint["architecture"]
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    predictions, completed = [], []
    if split == "train":
        ensure_train_cache_metadata()
        stream = load_fold_stream(fold, fold.test_stream_id, stats, role="test")
        scores = predict_stream(model, stream, stats, protocol, device, batch_size)
        predictions.extend(event_predictions({stream.stream_id: scores}, checkpoint["threshold"], protocol))
        completed.append(stream.stream_id)
    else:
        from uwb_falltrack.io import load_stream
        from uwb_falltrack.preprocess import preprocess_stream

        root = raw_root(split)
        paths = sorted((root / "streams" / split).glob("stream_*.h5"))
        if not paths:
            raise FileNotFoundError(f"No files in {root / 'streams' / split}")
        for path in paths:
            sid = f"{split}_{path.stem.split('_')[-1]}"
            cir, _ = load_stream(sid, root=root)
            features = preprocess_stream(cir)
            del cir
            stream = StreamData(sid, features, np.zeros(features.shape[1], dtype=np.int8))
            scores = predict_stream(model, stream, stats, protocol, device, batch_size)
            predictions.extend(event_predictions({sid: scores}, checkpoint["threshold"], protocol))
            completed.append(sid)
            print(f"predicted {sid}", flush=True)
            del stream, features, scores
    write_submission(predictions, output)
    write_json(
        Path(output).with_suffix(".metadata.json"),
        {
            "completed_stream_ids": completed,
            "fold_id": fold.fold_id,
            "threshold": checkpoint["threshold"],
            "offline": True,
            "t_alarm_note": "CSV defaults to interval start; not measured real-time latency",
            "model_scope": "fold model fitted on 10 train streams, not final all-train model",
        },
    )
