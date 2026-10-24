"""Check the modeling split and TRAIN HDF5 headers without loading signal arrays.

Missing feature caches are reported without making this metadata check fail.
This command does not fit normalization statistics or certify training readiness.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from yaml import YAMLError

from uwb_falltrack.io import DATA_ROOT, N_BINS, N_RADARS, stream_path
from uwb_falltrack.modeling import (
    DEFAULT_PROCESSED_DIR,
    TRAIN_STREAM_IDS,
    get_fold,
    load_protocol,
    require_train_id,
    validate_raw_stream,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fold", type=int, default=0, help="Outer fold to describe (0..12).")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args(argv)

    try:
        # Validate the protocol and identifiers before touching raw/cache paths.
        load_protocol()
        fold = get_fold(args.fold)
        stream_ids = [require_train_id(sid) for sid in TRAIN_STREAM_IDS]
        rows = []
        missing = []
        missing_metadata = []
        for stream_id in stream_ids:
            n_frames = validate_raw_stream(stream_id, root=args.data_root)
            cache_path = args.processed_dir / f"{stream_id}.npy"
            metadata_path = cache_path.with_suffix(".json")
            cache_present = cache_path.is_file()
            metadata_present = metadata_path.is_file()
            if not cache_present:
                missing.append(stream_id)
            if not metadata_present:
                missing_metadata.append(stream_id)
            rows.append({
                "stream_id": stream_id,
                "path": str(stream_path(stream_id, root=args.data_root)),
                "shape": [N_RADARS, n_frames, N_BINS],
                "n_frames": n_frames,
                "cache_path": str(cache_path),
                "cache_present": cache_present,
                "cache_metadata_present": metadata_present,
            })
        result = {
            "mode": "metadata_only",
            "protocol_valid": True,
            "fold": fold.to_dict(),
            "raw_streams": rows,
            "missing_caches": missing,
            "missing_cache_metadata": missing_metadata,
            "ready_for_training": False,
            "readiness_note": (
                "This check reads TRAIN HDF5 headers and checks cache file presence only. "
                "Cache contents/provenance and fold normalization are not validated; "
                "training readiness is not certified."
            ),
        }
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ValueError, OSError, KeyError, YAMLError) as exc:
        print(f"Modeling protocol check failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
