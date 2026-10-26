"""Compare configurations over several seeds and with a paired bootstrap over training streams.

    python scripts/lightgbm_3layer/research/compare_seeds.py

Reads ``train_cv_events.json`` of the train-only cross-validation runs of ``layer2_cv.py`` (seed 0
and ``--seed N``). For each configuration: mean F1 over seeds, and spread between seeds. Then a
paired bootstrap: the 13 training streams are resampled with replacement (``B`` times); every
configuration is scored on the same resample (events of all seeds pooled by averaging the score), and
the share of resamples where one configuration beats another is reported. Validation is not read.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from uwb_falltrack.config import EXPERIMENTS_DIR
from uwb_falltrack.io import RATE_HZ, list_streams
from uwb_falltrack.postprocess import ground_truth, score

EXP = EXPERIMENTS_DIR
SEEDS = (0, 1, 2)
B = 500
RUNS = {   # configuration: (run directory prefix, position in train_cv_events.json)
    "R4 + layer 3": ("layer2", 1),
    "R8 + layer 3": ("layer2_R8_posture", 1),
    "3 layers (R4)": ("layer2", 3),
    "3 layers (R8 + posture)": ("layer2_R8_posture", 3),
    "R4": ("layer2", 0),
    "R8": ("layer2_R8_posture", 0),
}


def load_events(prefix: str, pos: int, seed: int) -> dict:
    d = EXP / (prefix + (f"_s{seed}" if seed else "")) / "train_cv_events.json"
    return list(json.loads(d.read_text()).values())[pos]


def f1_on(events: dict, streams: list[str], ground: list[dict], dur: dict) -> float:
    """Mean F1 on a resample of streams (a stream drawn twice counts twice)."""
    ev, gr, du = {}, [], {}
    for k, s in enumerate(streams):
        name = f"{s}#{k}"
        ev[name] = events.get(s, [])
        gr += [{**g, "stream_id": name} for g in ground if g["stream_id"] == s]
        du[name] = dur[s]
    return score(ev, gr, du)["ranking_score"]["f1_mean"]


def main() -> None:
    ids = list_streams("train")
    ground = ground_truth("train")
    dur = {s: len(np.load(EXP / "cv" / "R4" / "oof_probs.npz")[s]) / RATE_HZ for s in ids}
    ev = {c: [load_events(p, i, s) for s in SEEDS] for c, (p, i) in RUNS.items()}
    rows = []
    for c, per_seed in ev.items():
        f = [f1_on(e, ids, ground, dur) for e in per_seed]
        rows.append({"config": c, **{f"seed {s}": v for s, v in zip(SEEDS, f)}, "mean": np.mean(f), "spread": np.ptp(f)})
    table = pd.DataFrame(rows).set_index("config")
    print(table.round(3).to_string())

    rng = np.random.default_rng(0)
    boot = {c: [] for c in ev}
    for _ in range(B):
        sample = list(rng.choice(ids, size=len(ids), replace=True))
        for c, per_seed in ev.items():
            boot[c].append(np.mean([f1_on(e, sample, ground, dur) for e in per_seed]))
    boot = pd.DataFrame(boot)
    pairs = [("R8 + layer 3", "R4 + layer 3"), ("3 layers (R4)", "R4 + layer 3"), ("3 layers (R8 + posture)", "R8 + layer 3"),
             ("3 layers (R8 + posture)", "3 layers (R4)"), ("3 layers (R4)", "R8 + layer 3"), ("R8", "R4")]
    out = []
    for a, b in pairs:
        d = boot[a] - boot[b]
        out.append({"A": a, "B": b, "mean diff A-B": d.mean(), "95% low": d.quantile(0.025), "95% high": d.quantile(0.975),
                    "P(A > B)": (d > 0).mean()})
    out = pd.DataFrame(out)
    print()
    print(out.round(3).to_string(index=False))
    (EXP / "seed_comparison").mkdir(exist_ok=True)
    table.to_csv(EXP / "seed_comparison" / "per_seed.csv")
    out.to_csv(EXP / "seed_comparison" / "bootstrap_pairs.csv", index=False)


if __name__ == "__main__":
    main()
