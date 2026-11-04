"""Step 2. Train the three-layer model on the 13 training streams (or, with --refit, on all 18) and export it.

    python scripts/2_train.py                    # full 3-layer training -> saved_models/lightgbm_3layer/
    python scripts/2_train.py --reuse-layer1     # reuse cached Layer-1 OOF & train Layers 2+3 in ~2 minutes
    python scripts/2_train.py --refit            # train + val -> saved_models/lightgbm_3layer_refit/
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from uwb_falltrack.config import PROCESSED_DIR
from uwb_falltrack.features import store
from uwb_falltrack.features.store import StreamFeatures
from uwb_falltrack.frame_groups import frame_groups
from uwb_falltrack.io import RATE_HZ, list_streams, load_events, stream_labels
from uwb_falltrack.model_configs import lightgbm_3layer as C
from uwb_falltrack.models import lightgbm_3layer as T
from uwb_falltrack.models.boundary_model import training_samples
from uwb_falltrack.models.gbm_cv import Sampling, TrainStream, run_cv, sample_weights, training_rows
from uwb_falltrack.models.layer2_cnn import Normaliser
from uwb_falltrack.postprocess import choose_plateau, events_from_probs, ground_truth, score, summary


def train_layer1(ids: list[str], feats: dict[str, StreamFeatures], ground: list[dict], events: list, results_dir,
                 allow_validation: bool = False) -> tuple[lgb.Booster, dict, float]:
    """Cross-validation (out-of-fold probabilities, threshold), then the final model on all streams."""
    streams = [TrainStream(s, np.array(feats[s].gbm), stream_labels(s, len(feats[s].gbm)),
                           frame_groups(s, allow_validation=allow_validation)) for s in ids]
    sampling = Sampling(**C.LAYER1_SAMPLING)
    res = run_cv(streams, C.LAYER1_PARAMS, sampling, None, ground, events, verbose=True)
    res.table.to_csv(results_dir / "train_layer1_sweep.csv", index=False)
    rows = [training_rows(s, sampling) for s in streams]
    X = np.concatenate([s.X[r[0]] for s, r in zip(streams, rows)])
    y = np.concatenate([r[1] for r in rows])
    kind = np.concatenate([r[2] for r in rows])
    model = lgb.LGBMClassifier(**C.LAYER1_PARAMS).fit(X, y, sample_weight=sample_weights(y, kind, sampling))
    return model.booster_, res.oof, res.threshold


def choose_keep(ids: list[str], inputs: list, l2: dict, l3: dict, cands: dict, sig: dict, dur: dict, ground: list[dict],
                falls: dict, oof: dict, hi1: float, t_start: float) -> tuple[float, str]:
    """Cross-validation of layers 2 and 3 on train: select best keep mode and threshold on train-CV."""
    p_oof, l3_fold = {}, {}
    for held in ids:
        tr = [x for s in ids if s != held for x in l2[s]]
        p_oof[held] = T.score_with(T.fit_cnns(inputs, tr), inputs[ids.index(held)], cands[held])
        l3_fold[held] = T.fit_l3(l3, [s for s in ids if s != held])
        print(f"  {held}: {len(cands[held])} candidates, {time.time() - t_start:.0f} s", flush=True)

    best_f1, best_tau, best_mode, best_sweep = -1.0, 0.75, C.KEEP_SCORE, None
    modes = ("w_l2", "mean", "geo", "geo_w", "l2")
    for mode in modes:
        rows = []
        for tau in C.KEEP_GRID:
            ev = {s: T.refine(l3_fold[s], sig[s], T.keep(cands[s], p_oof[s], tau, mode=mode)) for s in ids}
            rows.append({"mode": mode, "threshold": float(tau), **summary(score(ev, ground, dur))})
        sweep = pd.DataFrame(rows)
        tau = float(choose_plateau(sweep))
        ev_sel = {s: T.refine(l3_fold[s], sig[s], T.keep(cands[s], p_oof[s], tau, mode=mode)) for s in ids}
        f1_sel = float(summary(score(ev_sel, ground, dur))["f1_mean"])
        print(f"  [mode={mode:6s}] plateau threshold={tau:.3f} -> train-CV F1={f1_sel:.4f}", flush=True)
        if f1_sel > best_f1:
            best_f1, best_tau, best_mode, best_sweep = f1_sel, tau, mode, sweep

    best_sweep.to_csv(C.RESULTS_DIR / "train_keep_sweep.csv", index=False)
    cv_events = {
        f"layer 1 alone ({hi1:.2f})": {s: events_from_probs(oof[s], hi1) for s in ids},
        "layer 1 + 2 + 3": {s: T.refine(l3_fold[s], sig[s], T.keep(cands[s], p_oof[s], best_tau, mode=best_mode)) for s in ids},
    }
    cv = {k: {**summary(score(ev, ground, dur)), "recall_by_type@0.3": T.recall_by_type(ev, falls)}
          for k, ev in cv_events.items()}
    np.savez(C.RESULTS_DIR / "train_layer2_oof.npz", **p_oof)
    json.dump({"layer1_threshold": hi1, "keep_threshold": best_tau, "keep_score": best_mode, "train_cv": cv},
              open(C.RESULTS_DIR / "train_cv.json", "w", encoding="utf-8"), indent=2)
    print(f"selected mode={best_mode} keep threshold={best_tau:.3f}\nTRAIN CV ({sum(map(len, falls.values()))} evaluated falls)")
    for k, v in cv.items():
        T.print_report(k, v)
    return best_tau, best_mode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refit", action="store_true", help="final fit on train + val with the frozen thresholds")
    ap.add_argument("--reuse-layer1", action="store_true", help="reuse existing Layer-1 OOF and booster if present")
    args = ap.parse_args()

    torch.set_num_threads(C.TORCH_THREADS)
    results_dir = C.REFIT_RESULTS_DIR if args.refit else C.RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    splits = ("train", "val") if args.refit else ("train",)
    ids = [s for split in splits for s in list_streams(split)]
    ground = [g for split in splits for g in ground_truth(split)]
    events = [e for split in splits for e in load_events(split)]

    feats = {s: store.load(s) for s in ids}
    oof_path = results_dir / "train_layer1_oof.npz"
    l1_model_path = (C.REFIT_DIR if args.refit else C.MODEL_DIR) / "layer1_lgbm.txt"
    cv_json_path = results_dir / "train_cv.json"

    if args.reuse_layer1 and not args.refit and oof_path.is_file() and l1_model_path.is_file() and cv_json_path.is_file():
        print(f"== layer 1: reusing cached OOF & model from {oof_path}", flush=True)
        oof = dict(np.load(oof_path))
        layer1 = lgb.Booster(model_file=str(l1_model_path))
        hi1 = float(json.loads(cv_json_path.read_text(encoding="utf-8"))["layer1_threshold"])
    else:
        print(f"== layer 1: cross-validation and final model ({len(ids)} streams)", flush=True)
        layer1, oof, hi1 = train_layer1(ids, feats, ground, events, results_dir, args.refit)
        np.savez_compressed(oof_path, **oof)
    print(f"layer-1 threshold {hi1}  ({time.time() - t_start:.0f} s)", flush=True)

    print("== layers 2 and 3: samples", flush=True)
    raw_inputs = [T.cnn_input(feats[s], oof[s]) for s in ids]
    norm = Normaliser.fit(raw_inputs)
    inputs = [norm.apply(i) for i in raw_inputs]
    sig = {s: T.signals(feats[s], oof[s]) for s in ids}
    dur = {s: sig[s].n / RATE_HZ for s in ids}
    falls, flagged = {}, {}
    for split in splits:
        ev, fl = T.falls_of(split)
        falls.update(ev)
        flagged.update(fl)
    cands = {s: events_from_probs(oof[s], C.PROPOSAL_HI) for s in ids}
    rng = np.random.default_rng(C.SEED)
    extra = {s: events_from_probs(oof[s], C.EXTRA_HI) for s in ids}
    l2 = {s: T.layer2_samples(k, cands[s], extra[s], feats[s].energy()[0], falls.get(s, []), flagged.get(s, []), rng)
          for k, s in enumerate(ids)}
    l3 = {s: training_samples(sig[s], cands[s], [(a, b) for a, b, _ in falls.get(s, [])], rng=rng,
                              jitter_s=C.L3_JITTER_S, win_s=C.L3_WIN_S) for s in ids}
    if args.refit:
        frozen = json.loads((C.MODEL_DIR / "model.json").read_text())
        tau, hi1 = frozen["keep_threshold"], frozen["layer1_threshold"]
        keep_mode = frozen.get("keep_score", C.KEEP_SCORE)
        print(f"frozen thresholds: mode {keep_mode}, keep {tau:.3f}, layer 1 {hi1:.3f}", flush=True)
    else:
        print("== layers 2 and 3: cross-validation", flush=True)
        tau, keep_mode = choose_keep(ids, inputs, l2, l3, cands, sig, dur, ground, falls, oof, hi1, t_start)

    print("== layers 2 and 3: final models", flush=True)
    cnns = T.fit_cnns(inputs, [x for s in ids for x in l2[s]])
    stats = dict(np.load(PROCESSED_DIR / "norm_stats.npz"))
    model = T.ThreeLayerModel(layer1, cnns, norm, T.fit_l3(l3, ids), tau, hi1, feats[ids[0]].names, stats,
                              keep_score=keep_mode)
    model_dir = C.REFIT_DIR if args.refit else C.MODEL_DIR
    model.save(model_dir)
    print(f"saved {model_dir}  ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
