"""Compare ways of placing fall boundaries on the R4 model.

    python scripts/tune_boundaries.py

Each method and its parameters are tuned on the pooled out-of-fold predictions of the 13 training
streams (``experiments/cv/R4/oof_probs.npz``, 186 evaluated falls). The best method is then applied
once to the validation predictions of the final R4 model, with the training-chosen parameters.
Detection (high threshold from cross-validation) is the same for every method.
Results: ``experiments/boundaries/results.json``.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from uwb_falltrack.models import boundaries as B
from uwb_falltrack.io import RATE_HZ
from uwb_falltrack.postprocess import events_from_probs, ground_truth, score, summary

ROOT = Path(__file__).resolve().parents[1]
CV = ROOT / "experiments" / "cv" / "R4"
FEAT = ROOT / "experiments" / "gbm_features_v2"
OUT = ROOT / "experiments" / "boundaries"
NAMES = json.loads((FEAT / "names.json").read_text())
E_COL = NAMES.index("diff_energy_area0.5s")

GRIDS = {
    "M0 hiện tại": [{}],
    "M1 chỉnh hai ngưỡng": [dict(lo_ratio=r, smooth=s) for r, s in itertools.product((0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8), (1, 13, 25, 50))],
    "M2 bù độ lệch": [dict(start_s=a, end_s=b) for a, b in itertools.product(np.round(np.arange(-0.4, 0.41, 0.1), 2), repeat=2)],
    "M3 tương đối theo đỉnh xác suất": [dict(frac=f) for f in np.round(np.arange(0.3, 0.96, 0.05), 2)],
    "M4 theo năng lượng": [dict(frac=f, search_s=s) for f, s in itertools.product((0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5), (0.5, 1.0, 2.0))],
    "M5 độ dài cố định": [dict(length_s=l) for l in (1.4, 1.6, 1.8, 2.0, 2.2, 2.4)],
}


def place(method: str, p: np.ndarray, e: np.ndarray, hi: float, **kw) -> list[dict]:
    if method.startswith("M1"):
        return events_from_probs(p, hi, kw["lo_ratio"], smooth=kw["smooth"])
    ev = events_from_probs(p, hi, 0.5)
    if method.startswith("M0"):
        return ev
    if method.startswith("M2"):
        return B.shift(ev, len(p), **kw)
    if method.startswith("M3"):
        return B.relative(ev, p, **kw)
    if method.startswith("M4"):
        return B.energy(ev, e, **kw)
    if method.startswith("M5"):
        return B.fixed(ev, p, **kw)
    raise KeyError(method)


def evaluate(method, kw, probs, energies, hi, ground):
    events = {s: place(method, probs[s], energies[s], hi, **kw) for s in probs}
    return summary(score(events, ground, {s: len(p) / RATE_HZ for s, p in probs.items()}))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    hi = json.loads((CV / "summary.json").read_text())["threshold"]
    oof = dict(np.load(CV / "oof_probs.npz"))
    e_tr = {s: np.load(FEAT / f"{s}.npy", mmap_mode="r")[:, E_COL].astype(np.float64) for s in oof}
    g_tr = ground_truth("train")
    results = {}
    for method, grid in GRIDS.items():
        scored = [(kw, evaluate(method, kw, oof, e_tr, hi, g_tr)) for kw in grid]
        best_kw, best = max(scored, key=lambda x: (x[1]["f1_mean"], x[1]["f1@0.5"]))
        results[method] = {"params": {k: int(v) if k == "smooth" else float(v) for k, v in best_kw.items()}, "train_oof": best,
                           "n_tried": len(grid)}
        print(f"{method:34s} {str(results[method]['params']):40s} OOF F1 {best['f1_mean']:.3f} "
              f"(@0.1 {best['f1@0.1']:.3f} @0.3 {best['f1@0.3']:.3f} @0.5 {best['f1@0.5']:.3f}) "
              f"start {best['start_err_median']:.2f} end {best['end_err_median']:.2f}", flush=True)
    chosen = max((m for m in results if not m.startswith("M0")), key=lambda m: results[m]["train_oof"]["f1_mean"])
    vp = dict(np.load(CV / "final" / "val_probs.npz"))
    e_va = {s: np.load(FEAT / f"{s}.npy", mmap_mode="r")[:, E_COL].astype(np.float64) for s in vp}
    g_va = ground_truth("val")
    val = {m: evaluate(m, results[m]["params"], vp, e_va, hi, g_va) for m in ("M0 hiện tại", chosen)}
    out = {"threshold": hi, "chosen_on_train": chosen, "methods": results, "val_once": val}
    (OUT / "results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("\nchosen on train:", chosen)
    for m, v in val.items():
        print(f"VAL {m:34s} F1 {v['f1_mean']:.3f} (@0.1 {v['f1@0.1']:.3f} @0.3 {v['f1@0.3']:.3f} @0.5 {v['f1@0.5']:.3f}) "
              f"tp {v['tp']} fp {v['fp']} fn {v['fn']} start {v['start_err_median']:.2f} end {v['end_err_median']:.2f}")


if __name__ == "__main__":
    main()
