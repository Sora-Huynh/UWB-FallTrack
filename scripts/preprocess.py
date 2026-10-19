"""Compute cached features for every stream and the normalisation statistics.

Writes into ``data/processed/``:
    <stream_id>.npy   (6, T, 88) float32 log-amplitude features, not normalised
    norm_stats.npz    per-channel mean/std fitted on TRAIN streams only
    params.json       the settings used, so cached files can be traced back

    python scripts/preprocess.py
    python scripts/preprocess.py --overwrite          # recompute everything
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from uwb_falltrack.io import list_streams, load_stream
from uwb_falltrack.preprocess import (
    CHANNEL_NAMES, LOG_EPS, RANGE_KEEP, RunningStats, preprocess_stream,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "processed")
    parser.add_argument("--tau", type=float, default=1.0, help="EMA time constant in seconds")
    parser.add_argument("--pool", type=int, default=2, help="range bins averaged together")
    parser.add_argument("--overwrite", action="store_true", help="recompute streams already on disk")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    stats = RunningStats()

    for split in ("train", "val"):
        for stream_id in list_streams(split):
            path = args.out / f"{stream_id}.npy"
            start = time.time()
            if path.exists() and not args.overwrite:
                features = np.load(path)
                status = "cached"
            else:
                cir, _ = load_stream(stream_id)
                features = preprocess_stream(cir, tau_s=args.tau, pool=args.pool)
                np.save(path, features)
                status = "saved"
            if split == "train":                       # normalisation statistics: TRAIN only
                stats.update(features)
            print(f"{stream_id}: {features.shape} {status} in {time.time() - start:.1f}s", flush=True)

    result = stats.result()
    np.savez(args.out / "norm_stats.npz", **result)
    params = {
        "tau_s": args.tau,
        "pool": args.pool,
        "log_eps": LOG_EPS,
        "range_keep": [RANGE_KEEP.start, RANGE_KEEP.stop],
        "channels": CHANNEL_NAMES,
    }
    (args.out / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    print("mean:", result["mean"].round(2))
    print("std :", result["std"].round(2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())