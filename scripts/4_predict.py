"""Step 4. Detect falls in any folder of streams with an exported model and write a submission CSV.

    python scripts/4_predict.py                                   # test streams, refit model -> submissions/final.csv
    python scripts/4_predict.py --streams path/to/streams/test --model-dir saved_models/lightgbm_3layer_refit \\
        --out submissions/final.csv

``--streams`` is any folder of ``stream_XX.h5`` files (``cir`` of shape (3, T, 368) at 50 Hz); stream ids
are ``<folder name>_XX``, so ``.../streams/test`` gives ``test_00``, ``test_01``, ... Each stream is
preprocessed here with the normalisation statistics saved with the model, so neither the training
data nor the cache of step 1 is needed. Nothing is fitted. The CSV is checked with the official
validator before the command ends.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from abc2027.evaluate import stream_durations, validate_predictions

from uwb_falltrack.config import TEST_ROOT
from uwb_falltrack.features import store
from uwb_falltrack.io import RATE_HZ, load_stream_file, streams_in
from uwb_falltrack.model_configs import lightgbm_3layer as C
from uwb_falltrack.models import lightgbm_3layer as T
from uwb_falltrack.submission import Prediction, write_submission


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--streams", type=Path, default=TEST_ROOT / "streams" / "test", help="folder of stream_XX.h5 files")
    ap.add_argument("--model-dir", type=Path, default=C.REFIT_DIR)
    ap.add_argument("--out", type=Path, default=C.FINAL_SUBMISSION)
    args = ap.parse_args()

    model = T.ThreeLayerModel.load(args.model_dir)
    files = streams_in(args.streams)
    if not files:
        raise SystemExit(f"no stream_XX.h5 files in {args.streams}")
    events = {}
    for sid, path in files.items():
        start = time.time()
        cir, _ = load_stream_file(path)
        feat = store.compute(cir, model.stats)
        del cir
        prob = model.layer1_probs(feat)
        events[sid] = model.detect_stream(feat, prob)
        print(f"{sid}: {len(prob) / RATE_HZ / 60:.1f} min, {len(events[sid])} falls ({time.time() - start:.0f} s)",
              flush=True)
    write_submission([Prediction(s, e["t_start"], e["t_end"], e["score"]) for s in files for e in events[s]], args.out)
    validate_predictions(args.out, stream_durations(args.streams))
    print(f"wrote {args.out} ({sum(map(len, events.values()))} events), official validator OK")


if __name__ == "__main__":
    main()
