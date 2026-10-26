"""Run the exported model on the unlabeled test streams and write a submission.

    python scripts/lightgbm_3layer/run_preprocessing.py     # computes the test features too, once the test package is unpacked
    python scripts/lightgbm_3layer/predict.py [--model-dir saved_models/lightgbm_3layer] [--out submissions/lightgbm_3layer_test.csv]

Loads the model written by ``scripts/lightgbm_3layer/train.py`` (nothing is fitted here). The CSV is checked with
the official validator before the command ends.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from abc2027.evaluate import stream_durations, validate_predictions

from uwb_falltrack.config import TEST_ROOT
from uwb_falltrack.model_configs import lightgbm_3layer as C
from uwb_falltrack.io import RATE_HZ, list_streams
from uwb_falltrack.models import lightgbm_3layer as T
from uwb_falltrack.submission import Prediction, write_submission


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", type=Path, default=C.MODEL_DIR)
    ap.add_argument("--out", type=Path, default=C.DIRS.submission("test"))
    args = ap.parse_args()

    model = T.ThreeLayerModel.load(args.model_dir)
    ids = list_streams("test", TEST_ROOT)
    if not ids:
        raise SystemExit(f"no test streams in {TEST_ROOT}")
    probs = {}
    for s in ids:
        probs[s] = model.layer1_probs(s)
        print(f"{s}: {len(probs[s]) / RATE_HZ / 60:.1f} min, layer-1 max {probs[s].max():.3f}", flush=True)
    events = model.detect(probs)
    write_submission([Prediction(s, e["t_start"], e["t_end"], e["score"]) for s in ids for e in events[s]], args.out)
    durations = stream_durations(TEST_ROOT / "streams" / "test")
    validate_predictions(args.out, durations)
    print(f"wrote {args.out} ({sum(map(len, events.values()))} events), official validator OK")
    for s in ids:
        print(f"  {s}: {len(events[s])} falls, {len(events[s]) / (durations[s] / 3600):.1f} per hour")


if __name__ == "__main__":
    main()
