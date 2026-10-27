"""Predict only the requested tune or test role with a frozen GRU checkpoint.

The checkpoint's threshold is reused without a threshold search. Output includes
a stream manifest so streams with zero predicted events remain explicit.
"""
from __future__ import annotations

import argparse
import json
import math
from numbers import Real
from pathlib import Path
import sys

import numpy as np
import torch

from uwb_falltrack.models.gru.evaluation import evaluate_stream_probs, predict_stream_probs
from uwb_falltrack.models.gru.training import resolve_device
from uwb_falltrack.config import DATA_ROOT, PROCESSED_DIR
from uwb_falltrack.modeling import (
    get_fold, load_fold_stream, load_norm_stats,
    load_protocol, prepare_stream_cache, validate_frame_scores,
)
from uwb_falltrack.models.gru import FrameGRU
from uwb_falltrack.submission import write_submission


def _positive_int(value, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _read_run(run_dir: Path) -> tuple[dict, dict, object]:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    if not isinstance(run, dict) or not isinstance(checkpoint, dict):
        raise ValueError("run.json and best.pt must contain mappings")
    expected = {"state_dict", "model_config", "fold_id", "epoch", "threshold", "pos_weight"}
    if set(checkpoint) != expected:
        raise ValueError("Unexpected checkpoint fields")
    fold = get_fold(checkpoint["fold_id"])
    if run.get("fold_id") != fold.fold_id or run.get("roles") != fold.to_dict():
        raise ValueError("Checkpoint and run.json fold roles disagree")
    config = checkpoint["model_config"]
    if not isinstance(config, dict) or set(config) != {"input_size", "projection_size", "hidden_size"}:
        raise ValueError("Invalid checkpoint model_config")
    for name, value in config.items():
        _positive_int(value, name)
    if config["input_size"] != 528:
        raise ValueError("Checkpoint input_size must be 528")
    _positive_int(checkpoint["epoch"], "checkpoint epoch")
    for name in ("threshold", "pos_weight"):
        value = checkpoint[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Checkpoint {name} must be positive and finite")
    if checkpoint["threshold"] > 1:
        raise ValueError("Checkpoint threshold must be in (0,1]")
    if run.get("threshold") != checkpoint["threshold"] or run.get("best_epoch") != checkpoint["epoch"]:
        raise ValueError("Checkpoint selection and run.json disagree")
    if run.get("effective_config", {}).get("model") != config:
        raise ValueError("Checkpoint model and run.json disagree")
    protocol = run.get("protocol")
    if protocol != load_protocol():
        raise ValueError("Saved protocol differs from the current common protocol; restore the matching protocol first")
    training = run["effective_config"]["training"]
    _positive_int(training["batch_size"], "batch_size")
    _positive_int(training["num_threads"], "num_threads")
    return run, checkpoint, fold


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--role", choices=("tune", "test"), required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Inference device; auto prefers an available CUDA GPU.")
    args = parser.parse_args(argv)

    previous_threads = torch.get_num_threads()
    try:
        device = resolve_device(args.device)
        # Validate the saved selection and normalization before preparing any cache.
        run, checkpoint, fold = _read_run(args.run_dir)
        stats_path = args.run_dir / "norm_stats.npz"
        stats = load_norm_stats(stats_path, fold=fold)
        model = FrameGRU(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        protocol = run["protocol"]
        training = run["effective_config"]["training"]
        torch.set_num_threads(training["num_threads"])
        stream_ids = fold.stream_ids(args.role)
        probabilities = {}
        for index, sid in enumerate(stream_ids, start=1):
            print(f"[{args.role} {index}/{len(stream_ids)}] {sid}", file=sys.stderr, flush=True)
            prepare_stream_cache(sid, args.processed_dir, root=args.data_root, overwrite=False)
            stream = load_fold_stream(fold, sid, stats, role=args.role,
                                      processed_dir=args.processed_dir, root=args.data_root)
            probabilities[sid] = validate_frame_scores(
                predict_stream_probs(model, stream, stats, protocol,
                                     batch_size=training["batch_size"], device=device),
                stream.n_frames,
            )
        threshold = float(checkpoint["threshold"])
        report, predictions = evaluate_stream_probs(probabilities, threshold, protocol, root=args.data_root)
        prefix = args.run_dir
        paths = {
            "predictions": prefix / f"predictions_{args.role}.csv",
            "report": prefix / f"{args.role}_report.json",
            "scores": prefix / f"{args.role}_scores.npz",
            "manifest": prefix / f"{args.role}_manifest.json",
        }
        manifest = {
            "schema_version": 1, "fold_id": fold.fold_id, "role": args.role,
            "stream_ids": list(stream_ids), "n_frames": {sid: len(p) for sid, p in probabilities.items()},
            "n_predictions": len(predictions), "threshold": threshold,
            "threshold_source": "best.pt; selected using tune streams only",
            "checkpoint_epoch": checkpoint["epoch"], "checkpoint": str((prefix / "best.pt").resolve()),
            "normalization": str(stats_path.resolve()), "protocol": protocol,
            "device": str(device), "device_requested": args.device,
            "data_root": str(args.data_root.resolve()), "processed_dir": str(args.processed_dir.resolve()),
            "score_kind": "per-frame sigmoid probability before event postprocessing",
            "artifacts": {name: str(path.resolve()) for name, path in paths.items()},
        }
        write_submission(predictions, paths["predictions"])
        paths["report"].write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        np.savez_compressed(paths["scores"], **probabilities)
        paths["manifest"].write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps(manifest, ensure_ascii=True, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        print(f"GRU prediction failed: {exc}", file=sys.stderr)
        return 2
    finally:
        torch.set_num_threads(previous_threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
