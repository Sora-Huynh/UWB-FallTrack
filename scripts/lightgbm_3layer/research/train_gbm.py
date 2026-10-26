"""Train the first LightGBM fall detector and score it on the validation streams.

    python scripts/lightgbm_3layer/research/train_gbm.py [--features v1|v2] [--params default|reg] [--out DIR] [--force-features]

Data rule: the model is trained on the 13 training streams; the 5 validation streams are used to
validate it (early stopping, threshold choice, scores). Features: ``uwb_falltrack.features.gbm_features``.
Events: ``uwb_falltrack.postprocess`` (hysteresis, official evaluator, flagged falls ignored).

Outputs in ``--out``: model, validation probabilities, threshold sweep, summary, per-stream scores,
false alarms by frame group on validation, feature importance, and the energy-score reference.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import h5py
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from uwb_falltrack.analysis import GROUPS, frame_groups
from uwb_falltrack.analysis_scores import alarms_from_scores, classify_alarms, score_stream
from uwb_falltrack.features.gbm_features import stream_features
from uwb_falltrack.config import EXPERIMENTS_DIR
from uwb_falltrack.model_configs.lightgbm_3layer import SEED, THRESHOLD_GRID
from uwb_falltrack.io import DATA_ROOT, RATE_HZ, list_streams, stream_path
from uwb_falltrack.postprocess import choose_plateau, events_from_probs, ground_truth, score, summary, sweep
from uwb_falltrack.windows import load_norm_stats, load_stream_data

STEP = 5                                     # training and early-stopping samples at 10 Hz
LO_RATIO = 0.5
THRESHOLDS = THRESHOLD_GRID
ENERGY_THRESHOLD_TRAIN = 4.55563616e-06      # step 01: Q10 of evaluated train fall frames, all 13 streams
PARAM_SETS = {
    "default": dict(n_estimators=3000, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                    random_state=SEED, n_jobs=-1, verbose=-1),
    # stronger regularisation: the default model fits the training streams perfectly (frame AUC 1.0)
    "reg": dict(n_estimators=3000, learning_rate=0.03, num_leaves=15, min_child_samples=400,
                subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=10.0, min_split_gain=0.01,
                random_state=SEED, n_jobs=-1, verbose=-1),
}


def features_for(sid: str, cache_dir: Path, stats: dict, force: bool, version: str) -> tuple[np.ndarray, list[str]]:
    cache = cache_dir / f"{sid}.npy"
    names_path = cache_dir / "names.json"
    if cache.exists() and names_path.exists() and not force:
        return np.load(cache), json.loads(names_path.read_text())
    data = load_stream_data(sid)
    X, names = stream_features(data.features, stats, version)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, X)
    names_path.write_text(json.dumps(names))
    return X, names


def sampled(X: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(0, len(labels), STEP)
    idx = idx[labels[idx] >= 0]                                      # flagged frames are left out
    return X[idx], labels[idx].astype(np.int8)


def per_stream_scores(probs, ground, hi) -> pd.DataFrame:
    rows = []
    for sid, p in probs.items():
        ev = {sid: events_from_probs(p, hi, LO_RATIO)}
        s = summary(score(ev, ground, {sid: len(p) / RATE_HZ}))
        rows.append({"stream_id": sid, **s})
    return pd.DataFrame(rows)


def false_alarms_by_group(probs, ground, hi) -> pd.DataFrame:
    """Each official false alarm at tIoU 0.3 is attributed to the frame group at its probability peak."""
    counts, exposure = Counter(), Counter()
    for sid, p in probs.items():
        g = frame_groups(sid, allow_validation=True)                 # analysis of validation errors only
        exposure.update({GROUPS[k]: int(v) for k, v in zip(*np.unique(g, return_counts=True))})
        ev = events_from_probs(p, hi, LO_RATIO)
        local = [e for e in ground if e["stream_id"] == sid]
        for e, c in zip(ev, classify_alarms(local, ev, 0.3)):
            if c["status"] == "fp":
                a, b = int(round(e["t_start"] * RATE_HZ)), int(round(e["t_end"] * RATE_HZ))
                counts[GROUPS[g[a + int(np.argmax(p[a:b]))]]] += 1
    hours = {k: v / RATE_HZ / 3600 for k, v in exposure.items()}
    t = pd.DataFrame({"fp": pd.Series(counts), "hours": pd.Series(hours)}).fillna(0)
    t["fp_per_group_hour"] = t["fp"] / t["hours"].replace(0, np.nan)
    return t.sort_values("fp", ascending=False)


def recall_by_fall_type(probs, hi) -> dict:
    """Share of evaluated validation falls matched at tIoU >= 0.3, by fall type."""
    from abc2027.evaluate import temporal_iou
    from uwb_falltrack.io import load_events
    hits = {}
    for e in load_events("val"):
        if e.flagged:
            continue
        ev = events_from_probs(probs[e.stream_id], hi, LO_RATIO)
        best = max([temporal_iou(x["t_start"], x["t_end"], e.t_start, e.t_end) for x in ev] or [0])
        hits.setdefault(e.fall_type, []).append(best >= 0.3)
    return {k: float(np.mean(v)) for k, v in sorted(hits.items())}


def energy_reference(val_ids, ground) -> dict:
    """Step-01 energy score on validation, threshold fitted on the training streams only."""
    events, durations = {}, {}
    for sid in val_ids:
        with h5py.File(stream_path(sid, DATA_ROOT), "r") as h:
            cir = h["cir"][:]
        _, s = score_stream(cir)
        durations[sid] = len(s) / RATE_HZ
        events[sid] = [{**a, "t_alarm": None} for a in alarms_from_scores(s, ENERGY_THRESHOLD_TRAIN)]
    return summary(score(events, ground, durations))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=["v1", "v2"], default="v1")
    ap.add_argument("--params", choices=list(PARAM_SETS), default="default")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--force-features", action="store_true")
    args = ap.parse_args()
    params = PARAM_SETS[args.params]
    out = args.out or EXPERIMENTS_DIR / f"gbm_{args.features}_{args.params}"
    cache_dir = EXPERIMENTS_DIR / f"gbm_features_{args.features}"
    out.mkdir(parents=True, exist_ok=True)
    stats = load_norm_stats()
    train_ids, val_ids = list_streams("train"), list_streams("val")

    t0 = time.perf_counter()
    Xtr, ytr, Xva_s, yva_s, Xva_full, labels_va = [], [], [], [], {}, {}
    for sid in train_ids + val_ids:
        X, names = features_for(sid, cache_dir, stats, args.force_features, args.features)
        labels = load_stream_data(sid).labels
        xs, ys = sampled(X, labels)
        if sid in train_ids:
            Xtr.append(xs); ytr.append(ys)
        else:
            Xva_s.append(xs); yva_s.append(ys); Xva_full[sid] = X; labels_va[sid] = labels
        print(f"{sid}: {X.shape[0]} frames, {X.shape[1]} features", flush=True)
    Xtr, ytr, Xva_s, yva_s = np.concatenate(Xtr), np.concatenate(ytr), np.concatenate(Xva_s), np.concatenate(yva_s)
    print(f"features ready in {time.perf_counter() - t0:.0f}s; train {Xtr.shape}, positives {ytr.sum()}")

    model = lgb.LGBMClassifier(**params, scale_pos_weight=float((ytr == 0).sum() / ytr.sum()))
    model.fit(Xtr, ytr, eval_set=[(Xva_s, yva_s)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
    model.booster_.save_model(str(out / "model.txt"))
    best_iter = model.best_iteration_
    print("best iteration", best_iter)

    probs = {sid: model.predict_proba(X)[:, 1].astype(np.float32) for sid, X in Xva_full.items()}
    np.savez_compressed(out / "val_probs.npz", **probs)
    y_all = np.concatenate([labels_va[s] for s in val_ids])
    p_all = np.concatenate([probs[s] for s in val_ids])
    keep = y_all >= 0
    frame = {"val_frame_auc": float(roc_auc_score(y_all[keep], p_all[keep])),
             "val_frame_ap": float(average_precision_score(y_all[keep], p_all[keep])),
             "val_fall_share": float(y_all[keep].mean())}

    ground = ground_truth("val")
    table = sweep(probs, ground, THRESHOLDS, LO_RATIO)
    table.to_csv(out / "val_threshold_sweep.csv", index=False)
    hi = choose_plateau(table)
    durations = {sid: len(p) / RATE_HZ for sid, p in probs.items()}
    report = score({sid: events_from_probs(p, hi, LO_RATIO) for sid, p in probs.items()}, ground, durations)
    (out / "val_official_report.json").write_text(json.dumps(report, indent=2))
    per_stream_scores(probs, ground, hi).to_csv(out / "val_per_stream.csv", index=False)
    false_alarms_by_group(probs, ground, hi).to_csv(out / "val_fp_by_group.csv")
    imp = pd.DataFrame({"feature": names, "gain": model.booster_.feature_importance("gain")})
    imp.sort_values("gain", ascending=False).to_csv(out / "feature_importance.csv", index=False)

    result = {"model": "lightgbm", "features": args.features, "param_set": args.params, "params": params, "best_iteration": best_iter, "lo_ratio": LO_RATIO,
              "threshold": hi, "n_train_samples": int(len(ytr)), "n_train_positive": int(ytr.sum()),
              "n_features": len(names), **frame, "val": summary(report),
              "val_recall_by_fall_type": recall_by_fall_type(probs, hi),
              "energy_reference_val": energy_reference(val_ids, ground),
              "note": "threshold and early stopping chosen on validation; validation scores are optimistic"}
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("threshold", "best_iteration", "val_frame_auc", "val_frame_ap")}, indent=1))
    print("val:", json.dumps(result["val"], indent=1))
    print("energy reference on val:", json.dumps(result["energy_reference_val"], indent=1))


if __name__ == "__main__":
    main()
