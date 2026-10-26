"""Run the exported model on the unlabeled test streams and write a submission.

    python scripts/run_preprocessing.py     # computes the test features too, once the test package is unpacked
    python scripts/predict.py [--model-dir saved_models/main] [--out submissions/test_main.csv]

Loads the model written by ``scripts/train.py`` (nothing is fitted here). The CSV is checked with
the official validator before the command ends.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from abc2027.evaluate import stream_durations, validate_predictions

from uwb_falltrack import config as C
from uwb_falltrack.io import RATE_HZ, list_streams
from uwb_falltrack.models import three_layer as T
from uwb_falltrack.submission import Prediction, write_submission


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", type=Path, default=C.MODEL_DIR)
    ap.add_argument("--out", type=Path, default=C.SUBMISSIONS_DIR / "test_main.csv")
    args = ap.parse_args()

    model = T.ThreeLayerModel.load(args.model_dir)
    ids = list_streams("test", C.TEST_ROOT)
    if not ids:
        raise SystemExit(f"no test streams in {C.TEST_ROOT}")
    probs = {}
    for s in ids:
        probs[s] = model.layer1_probs(s)
        print(f"{s}: {len(probs[s]) / RATE_HZ / 60:.1f} min, layer-1 max {probs[s].max():.3f}", flush=True)
    events = model.detect(probs)
    write_submission([Prediction(s, e["t_start"], e["t_end"], e["score"]) for s in ids for e in events[s]], args.out)
    durations = stream_durations(C.TEST_ROOT / "streams" / "test")
    validate_predictions(args.out, durations)
    print(f"wrote {args.out} ({sum(map(len, events.values()))} events), official validator OK")
    for s in ids:
        print(f"  {s}: {len(events[s])} falls, {len(events[s]) / (durations[s] / 3600):.1f} per hour")


if __name__ == "__main__":
    main()
