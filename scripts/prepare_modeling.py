"""Prepare unnormalized feature caches for explicitly selected TRAIN streams.

This command never enumerates validation streams or writes global normalization
statistics. Existing compatible caches are reused unless --overwrite is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from uwb_falltrack.io import DATA_ROOT
from uwb_falltrack.modeling import (
    DEFAULT_PROCESSED_DIR,
    TRAIN_STREAM_IDS,
    prepare_stream_cache,
    require_train_id,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--streams", nargs="+", metavar="TRAIN_ID", help="Explicit TRAIN stream IDs.")
    selection.add_argument("--all-train", action="store_true", help="Prepare train_00 through train_12.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--overwrite", action="store_true", help="Recompute existing caches.")
    args = parser.parse_args(argv)

    try:
        # Check the entire selection before the first prepare call or write.
        requested = TRAIN_STREAM_IDS if args.all_train else args.streams
        stream_ids = [require_train_id(sid) for sid in requested]
        if len(set(stream_ids)) != len(stream_ids):
            raise ValueError("Stream IDs must be unique.")
        outputs = []
        for index, stream_id in enumerate(stream_ids, start=1):
            print(f"[{index}/{len(stream_ids)}] Preparing {stream_id}", file=sys.stderr, flush=True)
            path = prepare_stream_cache(
                stream_id,
                args.processed_dir,
                root=args.data_root,
                overwrite=args.overwrite,
            )
            outputs.append({"stream_id": stream_id, "cache_path": str(path)})
        print(json.dumps({"streams": outputs, "normalization_fitted": False}, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        print(f"Modeling cache preparation failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
