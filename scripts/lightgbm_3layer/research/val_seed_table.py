"""Validation F1 of the final models over several seeds: mean +- standard deviation.

    python scripts/lightgbm_3layer/research/val_seed_table.py

For each seed, every layer was trained on the 13 training streams with that seed and its thresholds
were chosen on that seed's train cross-validation (``cv_gbm.py final --seed``, ``layer2_cv.py
--seed --val-only`` and ``--reuse-layer2 --score mean``). The validation predictions are scored with
the official evaluator at tIoU 0.1, 0.3, 0.5 and 0.7; "F1 TB" is the ranking score (mean of
0.1/0.3/0.5). Output: ``experiments/val_seed_table.csv`` (one row per model and seed).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from uwb_falltrack.config import EXPERIMENTS_DIR
from uwb_falltrack.io import RATE_HZ
from uwb_falltrack.postprocess import events_from_probs, ground_truth, score

EXP = EXPERIMENTS_DIR
SEEDS = (0, 1, 2)
THETAS = ("0.1", "0.3", "0.5", "0.7")


def suffix(seed: int) -> str:
    return f"_s{seed}" if seed else ""


def layer1_alone(run: str, seed: int) -> dict:
    d = EXP / "cv" / f"{run}{suffix(seed)}"
    probs = dict(np.load(d / "final" / "val_probs.npz"))
    hi = json.loads((d / "summary.json").read_text())["threshold"]
    return {s: events_from_probs(p, hi, 0.5) for s, p in probs.items()}


def from_run(seed: int, key: str) -> dict:
    events = json.loads((EXP / f"layer2_R8_posture{suffix(seed)}_scoremean" / "val_events_all.json").read_text())
    return events[next(k for k in events if key in k)]


MODELS = {
    "R4 (LightGBM một lớp, mốc)": lambda s: layer1_alone("R4", s),
    "R8 (LightGBM một lớp)": lambda s: layer1_alone("R8", s),
    "R8 + lớp biên (dự phòng)": lambda s: from_run(s, "+ layer 3"),
    "3 lớp: R8 → CNN (điểm TB) → lớp biên (CHÍNH)": lambda s: from_run(s, "+ 2 + 3"),
}


def main() -> None:
    ground = ground_truth("val")
    probs0 = dict(np.load(EXP / "cv" / "R8" / "final" / "val_probs.npz"))
    durations = {s: len(p) / RATE_HZ for s, p in probs0.items()}
    rows = []
    for name, get in MODELS.items():
        for seed in SEEDS:
            rep = score(get(seed), ground, durations)
            by = rep["by_theta"]
            rows.append({"mô hình": name, "seed": seed, "F1 TB": rep["ranking_score"]["f1_mean"],
                         **{f"F1@{t}": by[t]["f1"] for t in THETAS},
                         "TP@0.3": by["0.3"]["tp"], "FP@0.3": by["0.3"]["fp"], "FN@0.3": by["0.3"]["fn"]})
    D = pd.DataFrame(rows)
    D.to_csv(EXP / "val_seed_table.csv", index=False)
    cols = ["F1 TB"] + [f"F1@{t}" for t in THETAS]
    g = D.groupby("mô hình", sort=False)[cols]
    mean, std = g.mean(), g.std(ddof=1)
    table = mean.round(3).astype(str) + " ± " + std.round(3).astype(str)
    pd.set_option("display.width", 250)
    print(f"Val, {len(SEEDS)} seed: trung bình ± độ lệch chuẩn")
    print(table.to_string())
    print()
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
