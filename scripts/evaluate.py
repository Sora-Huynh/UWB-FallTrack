"""Score a submission with the official ABC2027 evaluator, restricted to one split.

The command in the challenge README passes ``--streams streams``, which scores train
and val together and counts every train fall as missed. This wrapper scores only the
requested split and applies ``--ignore-flagged`` by default, as on the official test.
The test streams have no annotations, so only train and val can be scored.

    python scripts/evaluate.py --pred submissions/lightgbm_3layer_val.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from abc2027.evaluate import evaluate, load_ground_truth, stream_durations, validate_predictions

from uwb_falltrack.config import DATA_ROOT, EXPERIMENTS_DIR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--no-ignore-flagged", action="store_true", help="Score low-quality and needs_review falls too.")
    parser.add_argument("--out", type=Path, help="Report JSON (default: experiments/<pred name>_report.json).")
    args = parser.parse_args(argv)

    durations = stream_durations(DATA_ROOT / "streams" / args.split)
    predictions = validate_predictions(args.pred, durations)
    ground_truth = load_ground_truth(DATA_ROOT / "streams_events.csv", ignore_flagged=not args.no_ignore_flagged)
    report = evaluate(ground_truth, predictions, durations, 0.3)

    out = args.out or EXPERIMENTS_DIR / f"{args.pred.stem}_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    score = report["ranking_score"]
    print(f"split={args.split} streams={len(durations)} predictions={len(predictions)}")
    print(f"ranking F1 mean = {score['f1_mean']:.4f}")
    for theta, row in report["by_theta"].items():
        print(
            f"  theta={float(theta):.1f}  F1={row['f1']:.3f}  P={row['precision']:.3f}  R={row['recall']:.3f}"
            f"  tp={row['tp']} fp={row['fp']} fn={row['fn']}  FA/h={row['false_alarms_per_hour']:.1f}"
        )
    print(f"report -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
