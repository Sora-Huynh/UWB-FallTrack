"""Cross-validation experiments for the LightGBM detector (13 training streams, leave one stream out).

    python scripts/lightgbm_3layer/research/cv_gbm.py run R1 R2 ...          # cross-validate configurations (see RUNS)
    python scripts/lightgbm_3layer/research/cv_gbm.py importance R4           # permutation importance with the settings of a run
    python scripts/lightgbm_3layer/research/cv_gbm.py final R7                # train on all 13 streams, score validation once
    python scripts/lightgbm_3layer/research/cv_gbm.py run R4 --seed 1         # same run with another LightGBM seed -> cv/R4_s1
    python scripts/lightgbm_3layer/research/cv_gbm.py final R4 --seed 1       # final model of that seed (threshold from cv/R4_s1)

Features: the cache of ``scripts/lightgbm_3layer/run_preprocessing.py`` (``uwb_falltrack.features.store``), v2 columns;
runs listed in ``FEATURE_VERSIONS`` use all of v3 (R8: v2 + posture curves). R8 is the layer 1 of the
chosen model (``scripts/lightgbm_3layer/train.py``).
Results: ``experiments/cv/<run>/``. The validation streams are only read by ``final``, which uses the
threshold chosen on the pooled out-of-fold training predictions.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from uwb_falltrack.analysis import frame_groups
from uwb_falltrack.config import EXPERIMENTS_DIR
from uwb_falltrack.model_configs.lightgbm_3layer import LAYER1_PARAMS, SEED
from uwb_falltrack.features import store
from uwb_falltrack.models.gbm_cv import Sampling, TrainStream, cluster_features, permutation_importance_ap, run_cv, sample_weights, training_rows
from uwb_falltrack.io import RATE_HZ, list_streams, load_events
from uwb_falltrack.postprocess import events_from_probs, ground_truth, score, summary
from uwb_falltrack.windows import load_stream_data

FEATURE_VERSIONS = {r: "v3" for r in ("R8", "R8f30", "R8f40", "R8f60")}     # other runs: v2
OUT = EXPERIMENTS_DIR / "cv"
BASE = dict(subsample_freq=1, random_state=SEED, n_jobs=-1, verbose=-1)
PARAMS = {
    "default": LAYER1_PARAMS,
    "reg": dict(BASE, n_estimators=650, learning_rate=0.03, num_leaves=15, min_child_samples=400,
                subsample=0.7, colsample_bytree=0.5, reg_lambda=10.0, min_split_gain=0.01),
    "strong": dict(BASE, n_estimators=900, learning_rate=0.03, num_leaves=7, min_child_samples=1000,
                   subsample=0.6, colsample_bytree=0.4, reg_lambda=30.0, min_split_gain=0.02),
}
RUNS = {   # name: (params, sampling, feature list file or None)
    "R1": ("default", Sampling(), None),
    "R2": ("default", Sampling(exclude_near_flagged=True, hard_share=0.25), None),
    "R3": ("default", Sampling(exclude_near_flagged=True, hard_share=0.0), None),
    "R4": ("default", Sampling(exclude_near_flagged=True, hard_share=0.35), None),
    "R8": ("default", Sampling(exclude_near_flagged=True, hard_share=0.35), None),     # R4 + posture features
    # R8 with another total weight for the fall frames (hard frames stay at 35 %, normal frames get the rest)
    "R8f30": ("default", Sampling(exclude_near_flagged=True, fall_share=0.30, hard_share=0.35), None),
    "R8f40": ("default", Sampling(exclude_near_flagged=True, fall_share=0.40, hard_share=0.35), None),
    "R8f60": ("default", Sampling(exclude_near_flagged=True, fall_share=0.60, hard_share=0.35), None),
    # R5-R7 are filled in after R2-R4: the sampling of the best of R2-R4, see BEST_SAMPLING
}
BEST_SAMPLING_FILE = OUT / "best_sampling.json"


def feat_version(run: str) -> str:
    return FEATURE_VERSIONS.get(run, "v2")


def load_train(version: str = "v2") -> tuple[list[TrainStream], list[str]]:
    names = store.gbm_names(version)
    streams = [TrainStream(s, np.array(store.gbm(s, version)), load_stream_data(s).labels, frame_groups(s))
               for s in list_streams("train")]
    return streams, names


def best_sampling() -> Sampling:
    d = json.loads(BEST_SAMPLING_FILE.read_text())
    return Sampling(exclude_near_flagged=d["exclude_near_flagged"], hard_share=d["hard_share"])


def run_spec(name: str):
    if name in RUNS:
        return RUNS[name]
    sampling = best_sampling()
    if name == "R5":
        return "reg", sampling, None
    if name == "R6":
        return "strong", sampling, None
    if name == "R7":       # parameters of the best of R4-R6, features kept after permutation importance
        return json.loads((OUT / "R7_params.json").read_text())["params"], sampling, OUT / "R7_features.json"
    raise KeyError(name)


def cmd_run(names: list[str]) -> None:
    seed = 0
    if "--seed" in names:
        seed = int(names[names.index("--seed") + 1])
        names = names[:names.index("--seed")]
    ground, events = ground_truth("train"), load_events("train")
    for name in names:
        streams, feat_names = load_train(feat_version(name))
        pkey, sampling, feat_file = run_spec(name)
        params = PARAMS[pkey] if seed == 0 else dict(PARAMS[pkey], random_state=SEED + seed)
        cols = None
        if feat_file is not None:
            keep = json.loads(Path(feat_file).read_text())
            cols = [feat_names.index(f) for f in keep]
        t0 = time.perf_counter()
        print(f"== {name}: params={pkey} sampling={sampling} features={'all' if cols is None else len(cols)}", flush=True)
        res = run_cv(streams, params, sampling, cols, ground, events, verbose=False)
        out = OUT / (name + (f"_s{seed}" if seed else ""))
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "oof_probs.npz", **res.oof)
        res.table.to_csv(out / "oof_threshold_sweep.csv", index=False)
        s = {"run": name, "params": pkey, "sampling": sampling.__dict__ | {"hard_groups": list(sampling.hard_groups)},
             "n_features": len(feat_names) if cols is None else len(cols), "threshold": res.threshold,
             "oof_frame_ap": res.oof_ap, "train_frame_ap_fold1": res.train_ap, "oof": res.summary,
             "oof_recall_by_fall_type": res.recall_by_type, "seconds": time.perf_counter() - t0}
        (out / "summary.json").write_text(json.dumps(s, indent=2))
        v = res.summary
        print(f"   OOF AP {res.oof_ap:.3f} (train AP {res.train_ap:.3f}) | F1 mean {v['f1_mean']:.3f} "
              f"(band median {v['f1_mean_band_median']:.3f}) | @0.1 {v['f1@0.1']:.3f} @0.3 {v['f1@0.3']:.3f} "
              f"@0.5 {v['f1@0.5']:.3f} | tp {v['tp']} fp {v['fp']} fn {v['fn']} | FA/h {v['fa_per_hour']:.2f} "
              f"| thr {res.threshold} | by type {res.recall_by_type} | {s['seconds']:.0f}s", flush=True)


def cmd_importance(name: str) -> None:
    streams, feat_names = load_train()
    pkey, sampling, _ = run_spec(name)
    imp = permutation_importance_ap(streams, PARAMS[pkey], sampling, feat_names, verbose=False)
    imp.to_csv(OUT / f"permutation_importance_{name}.csv", index=False)
    X = np.concatenate([s.X[::25] for s in streams])
    keep = cluster_features(X, feat_names, imp.set_index("feature").ap_drop, 0.9)
    keep = [f for f in keep if imp.set_index("feature").ap_drop[f] > 0]       # drop features that do not help
    (OUT / "R7_features.json").write_text(json.dumps(keep, indent=1))
    print(f"kept {len(keep)} of {len(feat_names)} features; top 10 by AP drop:")
    print(imp.head(10).to_string(index=False))


def cmd_final(name: str, seed: int = 0) -> None:
    """Train ``name``'s configuration on all 13 streams and score the 5 validation streams once.

    ``seed`` > 0: LightGBM seed of ``run NAME --seed N``; threshold and outputs in ``cv/NAME_sN``."""
    streams, feat_names = load_train(feat_version(name))
    pkey, sampling, feat_file = run_spec(name)
    params = PARAMS[pkey] if seed == 0 else dict(PARAMS[pkey], random_state=SEED + seed)
    run_dir = OUT / (name + (f"_s{seed}" if seed else ""))
    cols = slice(None) if feat_file is None else [feat_names.index(f) for f in json.loads(Path(feat_file).read_text())]
    rows = [training_rows(s, sampling) for s in streams]
    X = np.concatenate([s.X[r[0]][:, cols] for s, r in zip(streams, rows)])
    y = np.concatenate([r[1] for r in rows])
    kind = np.concatenate([r[2] for r in rows])
    model = lgb.LGBMClassifier(**params).fit(X, y, sample_weight=sample_weights(y, kind, sampling))
    hi = json.loads((run_dir / "summary.json").read_text())["threshold"]      # chosen on training OOF
    version = feat_version(name)
    probs = {s: model.predict_proba(np.array(store.gbm(s, version))[:, cols])[:, 1] for s in list_streams("val")}
    ground = ground_truth("val")
    durations = {s: len(p) / RATE_HZ for s, p in probs.items()}
    report = summary(score({s: events_from_probs(p, hi, 0.5) for s, p in probs.items()}, ground, durations))
    from abc2027.evaluate import temporal_iou
    rec = {}
    for e in load_events("val"):
        if not e.flagged:
            ev = events_from_probs(probs[e.stream_id], hi, 0.5)
            rec.setdefault(e.fall_type, []).append(max([temporal_iou(x["t_start"], x["t_end"], e.t_start, e.t_end) for x in ev] or [0]) >= 0.3)
    out = run_dir / "final"
    out.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(out / "model.txt"))
    np.savez_compressed(out / "val_probs.npz", **probs)
    result = {"run": name, "threshold_from_training_oof": hi, "val": report,
              "val_recall_by_fall_type": {k: float(np.mean(v)) for k, v in sorted(rec.items())}}
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    OUT.mkdir(parents=True, exist_ok=True)
    {"run": cmd_run, "importance": lambda a: cmd_importance(a[0]), "final": lambda a: cmd_final(a[0], int(a[a.index("--seed") + 1]) if "--seed" in a else 0)}[cmd](args)
