"""Stage 2 boundary regression on top of the R4 detector.

    python scripts/lightgbm_3layer/research/boundary_stage2.py

1. Cross-validation on the 13 training streams (leave one stream out): stage-2 regressors are
   trained on the other 12 streams (their out-of-fold stage-1 detections plus jittered true falls)
   and move the edges of the held-out stream's out-of-fold detections. Scored once on all 186
   evaluated training falls, against the same detections without stage 2.
2. Final: stage 2 trained on all 13 streams, applied to the validation detections of the final R4
   model, scored once on validation.

Inputs: ``experiments/cv/R4`` (oof_probs.npz, summary.json, final/val_probs.npz) and the LightGBM
feature cache (energy columns). Results: ``experiments/stage2/``.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from uwb_falltrack.config import EXPERIMENTS_DIR
from uwb_falltrack.model_configs.lightgbm_3layer import SEED
from uwb_falltrack.features import store
from uwb_falltrack.models.boundary_model import BoundaryModel, Signals, training_samples
from uwb_falltrack.io import RATE_HZ, list_streams, load_events
from uwb_falltrack.postprocess import events_from_probs, ground_truth, score, summary

CV = EXPERIMENTS_DIR / "cv" / "R4"
OUT = EXPERIMENTS_DIR / "stage2"
NAMES = store.gbm_names("v2")
COLS = [NAMES.index("diff_energy_area0.5s"), NAMES.index("ema_energy_area0.5s")]


def signals(stream_id: str, prob: np.ndarray) -> Signals:
    x = store.gbm(stream_id, "v2")
    return Signals.build(prob, x[:, COLS[0]], x[:, COLS[1]])


def falls_of(split: str) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list] = {}
    for e in load_events(split):
        if not e.flagged:
            out.setdefault(e.stream_id, []).append((e.t_start, e.t_end))
    return out


def scored(events: dict, ground, sigs) -> dict:
    return summary(score(events, ground, {s: sig.n / RATE_HZ for s, sig in sigs.items()}))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    hi = json.loads((CV / "summary.json").read_text())["threshold"]
    oof = dict(np.load(CV / "oof_probs.npz"))
    train_ids = list_streams("train")
    sig = {s: signals(s, oof[s]) for s in train_ids}
    det = {s: events_from_probs(oof[s], hi, 0.5) for s in train_ids}
    falls = falls_of("train")
    rng = np.random.default_rng(SEED)
    samples = {s: training_samples(sig[s], det[s], falls.get(s, []), rng=rng) for s in train_ids}
    print("training samples per stream:", {s: len(v[1]) for s, v in samples.items()}, flush=True)

    # 1. leave-one-stream-out on train
    refined = {}
    for held in train_ids:
        X = np.concatenate([samples[s][0] for s in train_ids if s != held])
        ys = np.concatenate([samples[s][1] for s in train_ids if s != held])
        ye = np.concatenate([samples[s][2] for s in train_ids if s != held])
        model = BoundaryModel.fit(X, ys, ye)
        refined[held] = model.refine(sig[held], det[held])
    g_tr = ground_truth("train")
    cv = {"stage 1 only": scored(det, g_tr, sig), "stage 1 + stage 2": scored(refined, g_tr, sig)}

    # 2. final: train on all 13, apply to validation once
    X = np.concatenate([samples[s][0] for s in train_ids])
    ys = np.concatenate([samples[s][1] for s in train_ids])
    ye = np.concatenate([samples[s][2] for s in train_ids])
    final = BoundaryModel.fit(X, ys, ye)
    final.start.booster_.save_model(str(OUT / "start_model.txt"))
    final.end.booster_.save_model(str(OUT / "end_model.txt"))
    vprob = dict(np.load(CV / "final" / "val_probs.npz"))
    vsig = {s: signals(s, vprob[s]) for s in vprob}
    vdet = {s: events_from_probs(vprob[s], hi, 0.5) for s in vprob}
    vref = {s: final.refine(vsig[s], vdet[s]) for s in vprob}
    g_va = ground_truth("val")
    val = {"stage 1 only": scored(vdet, g_va, vsig), "stage 1 + stage 2": scored(vref, g_va, vsig)}

    rows = [{"stream_id": s, "stage": k, **e} for k, evs in (("stage1", vdet), ("stage2", vref)) for s in evs for e in evs[s]]
    pd.DataFrame(rows).to_csv(OUT / "val_events.csv", index=False)
    json.dump({"threshold": hi, "n_training_samples": int(len(ys)), "train_cv": cv, "val_once": val},
              open(OUT / "results.json", "w", encoding="utf-8"), indent=2)
    for name, block in (("TRAIN CV (186 falls)", cv), ("VAL once (67 falls)", val)):
        print(name)
        for k, v in block.items():
            print(f"  {k:18s} F1 {v['f1_mean']:.3f} | @0.1 {v['f1@0.1']:.3f} @0.3 {v['f1@0.3']:.3f} @0.5 {v['f1@0.5']:.3f} "
                  f"| tp {v['tp']} fp {v['fp']} fn {v['fn']} | start {v['start_err_median']:.2f} end {v['end_err_median']:.2f} "
                  f"| mean tIoU {v['mean_tiou']:.3f}")


if __name__ == "__main__":
    main()
