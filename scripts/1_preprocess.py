"""Step 1. Preprocess the labelled streams (and the test streams, when unpacked) into cached model inputs.

    python scripts/1_preprocess.py                # train, val and test (test only if unpacked)
    python scripts/1_preprocess.py --overwrite    # recompute everything

1. ``config.PROCESSED_DIR``: ``<stream>.npy`` (6, T, 88) float32 log amplitudes (repeated-frame
   interpolation, frame difference and EMA residual, I/Q amplitude, range crop and pooling, log),
   ``norm_stats.npz`` per-channel mean/std fitted on the TRAIN streams only, ``params.json``.
2. ``data/features/lightgbm_3layer/``: posture-change curves, LightGBM features v3 and the layer-2
   curves of every stream (``uwb_falltrack.features.store``).

Nothing else is fitted, so validation and test streams are processed exactly like train. Streams
already on disk are skipped unless ``--overwrite``. Steps 2 and 3 read this cache; step 4 does not
need it (it computes the same inputs from any folder of ``.h5`` streams).
"""
from __future__ import annotations

import argparse
import inspect
import json
import time

import numpy as np

from uwb_falltrack.config import PROCESSED_DIR, raw_root
from uwb_falltrack.features import store
from uwb_falltrack.io import list_streams, load_stream
from uwb_falltrack.preprocess import CHANNEL_NAMES, LOG_EPS, RANGE_KEEP, RunningStats, preprocess_stream

SPLITS = ("train", "val", "test")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--overwrite", action="store_true", help="recompute streams already on disk")
    args = parser.parse_args(argv)

    splits = [s for s in SPLITS if list_streams(s, raw_root(s))]
    print("splits:", splits, flush=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. processed channels; normalisation statistics from TRAIN only
    stats = RunningStats()
    for split in splits:
        for sid in list_streams(split, raw_root(split)):
            path = PROCESSED_DIR / f"{sid}.npy"
            start = time.time()
            if path.exists() and not args.overwrite:
                x, status = np.load(path), "cached"
            else:
                cir, _ = load_stream(sid, raw_root(split))
                x, status = preprocess_stream(cir), "saved"
                np.save(path, x)
                del cir
            if split == "train":
                stats.update(x)
            print(f"[1/2] {sid}: {x.shape} {status} in {time.time() - start:.1f}s", flush=True)
    result = stats.result()
    np.savez(PROCESSED_DIR / "norm_stats.npz", **result)
    defaults = inspect.signature(preprocess_stream).parameters
    params = {"tau_s": defaults["tau_s"].default, "pool": defaults["pool"].default, "log_eps": LOG_EPS,
              "range_keep": [RANGE_KEEP.start, RANGE_KEEP.stop], "channels": CHANNEL_NAMES}
    (PROCESSED_DIR / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

    # 2. model inputs
    for split in splits:
        for sid in list_streams(split, raw_root(split)):
            start = time.time()
            if store.cached(sid) and not args.overwrite:
                print(f"[2/2] {sid}: cached", flush=True)
                continue
            cir, _ = load_stream(sid, raw_root(split))
            store.build(sid, cir, result)
            del cir
            print(f"[2/2] {sid}: features saved in {time.time() - start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
