"""All preprocessing in one command: raw streams -> processed channels -> model features.

    python scripts/run_preprocessing.py                # train, val and test (test only if unpacked)
    python scripts/run_preprocessing.py --overwrite    # recompute everything

1. ``config.PROCESSED_DIR``: ``<stream>.npy`` (6, T, 88) float32 log amplitudes (repeated-frame
   interpolation, frame difference and EMA residual, I/Q amplitude, range crop and pooling, log),
   ``norm_stats.npz`` per-channel mean/std fitted on the TRAIN streams only, ``params.json``.
2. ``config.FEATURES_DIR``: posture-change curves, LightGBM features v3 and the layer-2 curves of
   every stream (``uwb_falltrack.features.store``).

Nothing else is fitted, so validation and test streams are processed exactly like train. Streams
already on disk are skipped unless ``--overwrite``.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from uwb_falltrack import config as C
from uwb_falltrack.features import store
from uwb_falltrack.io import list_streams, load_stream
from uwb_falltrack.preprocess import CHANNEL_NAMES, RunningStats, preprocess_stream


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--overwrite", action="store_true", help="recompute streams already on disk")
    args = parser.parse_args(argv)

    splits = [s for s in C.SPLITS if list_streams(s, C.raw_root(s))]
    print("splits:", splits, flush=True)
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. processed channels; normalisation statistics from TRAIN only
    stats = RunningStats()
    for split in splits:
        for sid in list_streams(split, C.raw_root(split)):
            path = C.PROCESSED_DIR / f"{sid}.npy"
            start = time.time()
            if path.exists() and not args.overwrite:
                x, status = np.load(path), "cached"
            else:
                cir, _ = load_stream(sid, C.raw_root(split))
                x, status = preprocess_stream(cir), "saved"
                np.save(path, x)
                del cir
            if split == "train":
                stats.update(x)
            print(f"[1/2] {sid}: {x.shape} {status} in {time.time() - start:.1f}s", flush=True)
    result = stats.result()
    np.savez(C.PROCESSED_DIR / "norm_stats.npz", **result)
    params = {"tau_s": C.EMA_TAU_S, "pool": C.RANGE_POOL, "log_eps": C.LOG_EPS,
              "range_keep": [C.RANGE_KEEP.start, C.RANGE_KEEP.stop], "channels": CHANNEL_NAMES}
    (C.PROCESSED_DIR / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

    # 2. model features
    for split in splits:
        for sid in list_streams(split, C.raw_root(split)):
            start = time.time()
            done = all((d / f"{sid}.npy").exists() for d in (C.POSTURE_DIR, C.GBM_FEATURES_DIR, C.CNN_CURVES_DIR))
            if done and not args.overwrite:
                print(f"[2/2] {sid}: cached", flush=True)
                continue
            cir, _ = load_stream(sid, C.raw_root(split))
            store.build(sid, cir, result, overwrite=True)
            del cir
            print(f"[2/2] {sid}: features saved in {time.time() - start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
