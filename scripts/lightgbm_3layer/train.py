"""Train the chosen three-layer model on the 13 training streams and export it.

    python scripts/lightgbm_3layer/run_preprocessing.py     # once, before training
    python scripts/lightgbm_3layer/train.py                 # about 40 minutes on CPU

The validation streams are not read here (``scripts/lightgbm_3layer/validate.py`` scores the exported model).
Settings: ``uwb_falltrack.model_configs.lightgbm_3layer``; model: ``uwb_falltrack.models.lightgbm_3layer``.

1. Layer 1 (LightGBM): leave-one-stream-out cross-validation on the 13 training streams gives
   out-of-fold probabilities and the layer-1 threshold (plateau of mean F1); then the final model
   is trained on all 13 streams.
2. Layers 2 and 3 are trained on the out-of-fold layer-1 output (what they will see on new
   streams). Cross-validation on train (leave one stream out) gives the keep threshold of layer 2;
   then the CNNs and the boundary regressors are trained on all 13 streams.
3. Export to ``saved_models/lightgbm_3layer/``; train-CV reports go to ``experiments/lightgbm_3layer/``.
"""
from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from uwb_falltrack.model_configs import lightgbm_3layer as C
from uwb_falltrack.analysis import frame_groups
from uwb_falltrack.features import store
from uwb_falltrack.io import RATE_HZ, list_streams, load_events
from uwb_falltrack.models import lightgbm_3layer as T
from uwb_falltrack.models.boundary_model import training_samples
from uwb_falltrack.models.gbm_cv import Sampling, TrainStream, run_cv, sample_weights, training_rows
from uwb_falltrack.models.layer2_cnn import Normaliser
from uwb_falltrack.postprocess import choose_plateau, events_from_probs, ground_truth, score, summary
from uwb_falltrack.windows import load_stream_data


def train_layer1(ids: list[str], ground: list[dict]) -> tuple[lgb.Booster, dict, float]:
    """Cross-validation (out-of-fold probabilities, threshold), then the final model on all streams."""
    streams = [TrainStream(s, np.array(store.gbm(s)), load_stream_data(s).labels, frame_groups(s)) for s in ids]
    sampling = Sampling(**C.LAYER1_SAMPLING)
    res = run_cv(streams, C.LAYER1_PARAMS, sampling, None, ground, load_events("train"), verbose=True)
    res.table.to_csv(C.RESULTS_DIR / "train_layer1_sweep.csv", index=False)
    rows = [training_rows(s, sampling) for s in streams]
    X = np.concatenate([s.X[r[0]] for s, r in zip(streams, rows)])
    y = np.concatenate([r[1] for r in rows])
    kind = np.concatenate([r[2] for r in rows])
    model = lgb.LGBMClassifier(**C.LAYER1_PARAMS).fit(X, y, sample_weight=sample_weights(y, kind, sampling))
    return model.booster_, res.oof, res.threshold


def main() -> None:
    torch.set_num_threads(C.TORCH_THREADS)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    ids = list_streams("train")
    ground = ground_truth("train")

    print("== layer 1: cross-validation and final model", flush=True)
    layer1, oof, hi1 = train_layer1(ids, ground)
    np.savez_compressed(C.RESULTS_DIR / "train_layer1_oof.npz", **oof)
    print(f"layer-1 threshold {hi1}  ({time.time() - t_start:.0f} s)", flush=True)

    print("== layers 2 and 3: cross-validation", flush=True)
    raw_inputs = [T.cnn_input(s, oof[s]) for s in ids]
    norm = Normaliser.fit(raw_inputs)
    inputs = [norm.apply(i) for i in raw_inputs]
    sig = {s: T.signals(s, oof[s]) for s in ids}
    dur = {s: sig[s].n / RATE_HZ for s in ids}
    falls, flagged = T.falls_of("train")
    cands = {s: events_from_probs(oof[s], C.PROPOSAL_HI) for s in ids}
    rng = np.random.default_rng(C.SEED)
    extra = {s: events_from_probs(oof[s], C.EXTRA_HI) for s in ids}
    l2 = {s: T.layer2_samples(k, cands[s], extra[s], store.energy(s)[0], falls.get(s, []), flagged.get(s, []), rng)
          for k, s in enumerate(ids)}
    l3 = {s: training_samples(sig[s], cands[s], [(a, b) for a, b, _ in falls.get(s, [])], rng=rng,
                              jitter_s=C.L3_JITTER_S, win_s=C.L3_WIN_S) for s in ids}
    p_oof, l3_fold = {}, {}
    for held in ids:
        tr = [x for s in ids if s != held for x in l2[s]]
        p_oof[held] = T.score_with(T.fit_cnns(inputs, tr), inputs[ids.index(held)], cands[held])
        l3_fold[held] = T.fit_l3(l3, [s for s in ids if s != held])
        print(f"  {held}: {len(cands[held])} candidates, {time.time() - t_start:.0f} s", flush=True)

    rows = []
    for tau in C.KEEP_GRID:
        ev = {s: T.refine(l3_fold[s], sig[s], T.keep(cands[s], p_oof[s], tau)) for s in ids}
        rows.append({"threshold": float(tau), **summary(score(ev, ground, dur))})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(C.RESULTS_DIR / "train_keep_sweep.csv", index=False)
    tau = float(choose_plateau(sweep))
    cv_events = {
        f"layer 1 alone ({hi1:.2f})": {s: events_from_probs(oof[s], hi1) for s in ids},
        "layer 1 + 2 + 3": {s: T.refine(l3_fold[s], sig[s], T.keep(cands[s], p_oof[s], tau)) for s in ids},
    }
    cv = {k: {**summary(score(ev, ground, dur)), "recall_by_type@0.3": T.recall_by_type(ev, falls)}
          for k, ev in cv_events.items()}
    np.savez(C.RESULTS_DIR / "train_layer2_oof.npz", **p_oof)
    json.dump({"layer1_threshold": hi1, "keep_threshold": tau, "train_cv": cv},
              open(C.RESULTS_DIR / "train_cv.json", "w", encoding="utf-8"), indent=2)
    print(f"keep threshold {tau:.2f}\nTRAIN CV ({sum(map(len, falls.values()))} evaluated falls)")
    for k, v in cv.items():
        T.print_report(k, v)

    print("== layers 2 and 3: final models", flush=True)
    cnns = T.fit_cnns(inputs, [x for s in ids for x in l2[s]])
    model = T.ThreeLayerModel(layer1, cnns, norm, T.fit_l3(l3, ids), tau, hi1)
    model.save(C.MODEL_DIR)
    print(f"saved {C.MODEL_DIR}  ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
