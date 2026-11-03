"""Step 3. Score an exported model on the 5 validation streams with the official evaluator.

    python scripts/3_validate.py [--model-dir saved_models/lightgbm_3layer]

Loads the model written by ``scripts/2_train.py`` (nothing is fitted here), runs it on the cached
inputs of the validation streams (step 1) and scores the events with the official evaluator, flagged
falls ignored as on the test set. Outputs: ``experiments/lightgbm_3layer/val_report.json`` and the
events as a submission file ``submissions/lightgbm_3layer_val.csv``.

Only the 13-stream model has a validation score: the refit model was trained on these streams.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from uwb_falltrack.features import store
from uwb_falltrack.io import RATE_HZ, list_streams
from uwb_falltrack.model_configs import lightgbm_3layer as C
from uwb_falltrack.models import lightgbm_3layer as T
from uwb_falltrack.postprocess import events_from_probs, ground_truth, score, summary
from uwb_falltrack.submission import Prediction, write_submission


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", type=Path, default=C.MODEL_DIR)
    args = ap.parse_args()

    model = T.ThreeLayerModel.load(args.model_dir)
    ids = list_streams("val")
    feats = {s: store.load(s) for s in ids}
    probs = {s: model.layer1_probs(feats[s]) for s in ids}
    events = {s: model.detect_stream(feats[s], probs[s]) for s in ids}
    ground = ground_truth("val")
    dur = {s: len(p) / RATE_HZ for s, p in probs.items()}
    falls, _ = T.falls_of("val")
    rows = {f"layer 1 alone ({model.layer1_threshold:.2f})":
            {s: events_from_probs(p, model.layer1_threshold) for s, p in probs.items()},
            "layer 1 + 2 + 3": events}
    report = {name: {**summary(score(ev, ground, dur)), "recall_by_type@0.3": T.recall_by_type(ev, falls)}
              for name, ev in rows.items()}
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / "val_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_submission([Prediction(s, e["t_start"], e["t_end"], e["score"]) for s in ids for e in events[s]],
                     C.DIRS.submission("val"))
    print(f"VALIDATION ({sum(map(len, falls.values()))} evaluated falls)")
    for name, v in report.items():
        T.print_report(name, v)


if __name__ == "__main__":
    main()
