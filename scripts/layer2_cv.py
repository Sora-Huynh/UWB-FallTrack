"""Three-layer detector: LightGBM proposals -> CNN verification -> boundary regression.

Chosen configuration (changed 2026-10-23): three layers, R8 + posture curves, candidates kept by the
MEAN of the layer-1 peak probability and the layer-2 probability:

    python scripts/layer2_cv.py --layer1 R8 --posture                              # layer-2 CNNs
    python scripts/layer2_cv.py --layer1 R8 --posture --reuse-layer2 --score mean  # chosen

This choice CONSULTED VALIDATION. On train cross-validation (3 seeds) it is level with keeping by the
layer-2 probability alone (0.921 vs 0.920); it was preferred because it was also the best of all
configurations on validation (0.877 vs 0.849, ``scripts/val_table.py``). Its validation score is
therefore optimistic and no longer an independent check. Earlier choice (train CV only): the same
without ``--score mean``. Backup: R8 + layer 3 without layer 2 (the "R8 + layer 3" row).

    python scripts/layer2_cv.py [--layer1 RUN] [--posture] [--reuse-layer2] [--chute04-boost K] [--seed N] [--train-only]

``--seed N`` (N >= 1) repeats the run with other random seeds: layer-1 probabilities from
``experiments/cv/RUN_sN`` (``cv_gbm.py run RUN --seed N``), other CNN and layer-3 seeds, results in
``..._sN``. ``--train-only`` stops after the cross-validation on train (validation is not read).
``--score MODE`` sets the score a candidate is kept by (and submitted with): ``l2`` (default) the
layer-2 probability, ``mean`` / ``geo`` the arithmetic / geometric mean of the layer-1 peak
probability and the layer-2 probability, ``min`` the smaller of the two; results go to ``..._scoreMODE``
(layer-2 scores are taken from the run without it, so combine with ``--reuse-layer2``).
``--mix P,H,E`` trains layer 2 with group weights instead of balancing positives: total weight P %
for positives, H % for hard negatives (layer-1 candidates that do not touch a fall) and E % for easy
negatives (strong-motion and random intervals). ``--hard-runs`` adds as hard negatives the non-fall
candidates (threshold ``EXTRA_HI``) of the other layer-1 cross-validation runs in ``HARD_RUNS``
(all out-of-fold on train). Results go to ``..._mixPHE[_hardruns]``.
``--val-only`` finishes a ``--train-only`` run of the same configuration: the layer-2 out-of-fold
scores saved by it are reused (same keep threshold), the final CNNs are trained on all 13 streams and
validation is scored.
``--l3-passes N`` applies layer 3 N times in a row (each pass moves the edges of the previous
pass); results go to ``..._l3xN`` (use with ``--reuse-layer2``).
``--edge-curves`` gives layer 3 the boundary curves of ``experiments/edge_curves`` (feature group B);
results then go to ``..._edgeB`` (layer-2 scores are taken from the run without it, so combine with
``--reuse-layer2``).

``--layer1 RUN`` takes the layer-1 probabilities of another LightGBM run (default R4; R8 = R4 +
posture features). ``--posture`` adds the 6 posture-change curves (``experiments/posture``) as CNN
channels. Results go to ``experiments/layer2[_RUN][_posture][_c04xK]/``.

``--reuse-layer2`` loads the layer-2 out-of-fold scores and final CNNs of a previous run (layer 2 is
not retrained; useful when only layer 3 changes). ``--chute04-boost K`` gives every training
``Chute04`` K times as many jittered positives and repeats its layer-1 candidates K times (Chute04 is
the fall type layer 2 rejects most).

1. Layer 1: R4 out-of-fold probabilities on the 13 training streams, cut at a low threshold
   (``PROPOSAL_HI``) so that most falls (including ``Chute04``) get a candidate interval.
2. Cross-validation on train (leave one stream out): the layer-2 CNN and the layer-3 boundary
   regressors are trained on the other 12 streams and applied to the held-out stream's candidates.
   The keep threshold of layer 2 is chosen on the pooled out-of-fold scores (plateau of mean F1).
3. Final: layers 2 and 3 trained on all 13 streams, applied once to the validation candidates of the
   final R4 model.

Layer-2 labels: 1 if the candidate overlaps an evaluated fall with tIoU >= ``POS_IOU``, 0 if it does
not touch any fall; candidates touching a flagged fall (+-2 s) or overlapping a fall only a little
are left out. Every evaluated fall also gives ``N_JITTER`` positives with edges moved by up to 1 s.
Negatives besides the candidates (layer 1 alone gives only ~50): candidates of layer 1 at the very low
threshold ``EXTRA_HI``, ``N_MOTION`` intervals per stream centred on strong motion (top 10 % of the
0.5 s difference energy: activities, joins) and ``N_RANDOM`` random intervals, all at least
``NEG_MARGIN_S`` from any fall (evaluated or flagged). Interval lengths are drawn from 1-3 s.

Layer 3 is applied to the candidates layer 2 keeps. These candidates are looser than R4's (edge
error p97 about 2 s instead of 1.5 s), so layer 3 looks ``L3_WIN_S`` around each edge, moves an edge
by at most ``L3_MAX_MOVE_S`` and is trained with jitter up to ``L3_JITTER_S``.

Results: ``experiments/layer2/``.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from abc2027.evaluate import temporal_iou
from uwb_falltrack.models.boundary_model import PARAMS as BOUNDARY_PARAMS, BoundaryModel, Signals, training_samples
from uwb_falltrack.io import RATE_HZ, list_streams, load_events
from uwb_falltrack.models.layer2_cnn import CNN, Normaliser, Sample, StreamInput, predict, stream_curves, train_cnn
from uwb_falltrack.postprocess import choose_plateau, events_from_probs, ground_truth, score, summary

ROOT = Path(__file__).resolve().parents[1]
LAYER1 = sys.argv[sys.argv.index("--layer1") + 1] if "--layer1" in sys.argv else "R4"
POSTURE = "--posture" in sys.argv
SEED = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
TRAIN_ONLY = "--train-only" in sys.argv
VAL_ONLY = "--val-only" in sys.argv
EDGE_B = "--edge-curves" in sys.argv
SCORE = sys.argv[sys.argv.index("--score") + 1] if "--score" in sys.argv else "l2"
MIX = [float(v) for v in sys.argv[sys.argv.index("--mix") + 1].split(",")] if "--mix" in sys.argv else None
HARD_FROM_RUNS = "--hard-runs" in sys.argv
HARD_RUNS = ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R4_s1", "R4_s2", "R8_s1", "R8_s2")
CV = ROOT / "experiments" / "cv" / (LAYER1 + (f"_s{SEED}" if SEED else ""))
FEAT = ROOT / "experiments" / "gbm_features_v2"
PROC = ROOT / "data" / "processed"
BASE_OUT = ROOT / "experiments" / "layer2"
BOOST = int(sys.argv[sys.argv.index("--chute04-boost") + 1]) if "--chute04-boost" in sys.argv else 1
OUT = ROOT / "experiments" / ("layer2" + (f"_{LAYER1}" if LAYER1 != "R4" else "") + ("_posture" if POSTURE else "")
                              + (f"_c04x{BOOST}" if BOOST != 1 else "")
                              + ("_mix" + "".join(f"{v:g}" for v in MIX) if MIX else "")
                              + ("_hardruns" if HARD_FROM_RUNS else "") + (f"_s{SEED}" if SEED else ""))
L2_DIR = OUT                       # where layer-2 scores and CNNs live
if EDGE_B:
    OUT = OUT.with_name(OUT.name + "_edgeB")
if SCORE != "l2":
    OUT = OUT.with_name(OUT.name + f"_score{SCORE}")
L3_PASSES = int(sys.argv[sys.argv.index("--l3-passes") + 1]) if "--l3-passes" in sys.argv else 1
if L3_PASSES != 1:
    OUT = OUT.with_name(OUT.name + f"_l3x{L3_PASSES}")


def refine(model: BoundaryModel, sig: Signals, events: list) -> list:
    """Layer 3, applied ``L3_PASSES`` times."""
    for _ in range(L3_PASSES):
        events = model.refine(sig, events)
    return events
NAMES = json.loads((FEAT / "names.json").read_text())
COLS = [NAMES.index("diff_energy_area0.5s"), NAMES.index("ema_energy_area0.5s")]

PROPOSAL_HI = 0.2
POS_IOU = 0.1
N_JITTER = 5
EXTRA_HI = 0.03
N_MOTION = 100
N_RANDOM = 40
NEG_MARGIN_S = 3.0
SEEDS = tuple(3 * SEED + k for k in range(3))
EPOCHS = 20
FLAG_MARGIN_S = 2.0
L3_WIN_S = 3.0
L3_MAX_MOVE_S = 3.0
L3_JITTER_S = 2.5
KEEP_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)

torch.set_num_threads(8)


def curves(stream_id: str) -> np.ndarray:
    path = BASE_OUT / "curves" / f"{stream_id}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = np.load(PROC / f"{stream_id}.npy", mmap_mode="r")
        x = np.load(FEAT / f"{stream_id}.npy", mmap_mode="r")
        np.save(path, stream_curves(raw, dict(np.load(PROC / "norm_stats.npz")), x[:, COLS[0]], x[:, COLS[1]]))
    c = np.load(path)
    if POSTURE:
        c = np.vstack([c, np.load(ROOT / "experiments" / "posture" / f"{stream_id}.npy").T])
    return c


def signals(stream_id: str, prob: np.ndarray) -> Signals:
    x = np.load(FEAT / f"{stream_id}.npy", mmap_mode="r")
    extra = np.load(ROOT / "experiments" / "edge_curves" / f"{stream_id}.npy") if EDGE_B else None
    return Signals.build(prob, x[:, COLS[0]], x[:, COLS[1]], extra=extra)


def falls_of(split: str) -> tuple[dict, dict]:
    ev, fl = {}, {}
    for e in load_events(split):
        (fl if e.flagged else ev).setdefault(e.stream_id, []).append((e.t_start, e.t_end, e.fall_type))
    return ev, fl


def label(c: dict, falls: list, flagged: list) -> int | None:
    a, b = c["t_start"], c["t_end"]
    if any(a < t1 + FLAG_MARGIN_S and b > t0 - FLAG_MARGIN_S for t0, t1, _ in flagged):
        return None
    best = max([temporal_iou(a, b, t0, t1) for t0, t1, _ in falls] or [0.0])
    if best >= POS_IOU:
        return 1
    return 0 if best == 0 else None


def repeats(c: dict, falls: list) -> int:
    """How many times a positive candidate is used: ``BOOST`` if its best-matching fall is a Chute04."""
    best = max(falls, key=lambda f: temporal_iou(c["t_start"], c["t_end"], f[0], f[1]))
    return BOOST if best[2] == "Chute04" else 1


def layer2_samples(k: int, cands: list, extra: list, energy: np.ndarray, falls: list, flagged: list, rng) -> list[Sample]:
    out = []
    for c in cands:
        y = label(c, falls, flagged)
        if y is not None:
            out += [Sample(k, c["t_start"], c["t_end"], y, "pos" if y == 1 else "hard")] * (repeats(c, falls) if y == 1 else 1)
    for t0, t1, ft in falls:
        for _ in range(N_JITTER * (BOOST if ft == "Chute04" else 1)):
            out.append(Sample(k, t0 + rng.uniform(-1, 1), t1 + rng.uniform(-1, 1), 1, "pos"))
    out += [Sample(k, c["t_start"], c["t_end"], 0, "hard") for c in extra if label(c, falls, flagged) == 0]
    t = np.arange(len(energy)) / RATE_HZ
    free = np.ones(len(energy), bool)
    for t0, t1, _ in falls + flagged:
        free &= (t < t0 - NEG_MARGIN_S) | (t > t1 + NEG_MARGIN_S)
    free[: 5 * RATE_HZ] = free[-5 * RATE_HZ:] = False
    strong = free & (energy >= np.quantile(energy, 0.9))
    for pool, n in ((np.flatnonzero(strong), N_MOTION), (np.flatnonzero(free), N_RANDOM)):
        for c in rng.choice(pool, size=min(n, len(pool)), replace=False) / RATE_HZ:
            half = rng.uniform(0.5, 1.5)
            out.append(Sample(k, c - half, c + half, 0, "easy"))
    return out


def other_run_negatives(k: int, sid: str, have: list[Sample], falls: list, flagged: list) -> list[Sample]:
    """Non-fall candidates of the other layer-1 runs on stream ``sid`` not repeating a negative already in ``have``."""
    new = []
    for run in HARD_RUNS:
        d = ROOT / "experiments" / "cv" / run
        if d == CV or not (d / "oof_probs.npz").exists():
            continue
        for c in events_from_probs(np.load(d / "oof_probs.npz")[sid], EXTRA_HI, 0.5):
            if label(c, falls, flagged) != 0:
                continue
            if any(x.label == 0 and temporal_iou(c["t_start"], c["t_end"], x.start_s, x.end_s) > 0.5 for x in have + new):
                continue
            new.append(Sample(k, c["t_start"], c["t_end"], 0, "hard"))
    return new


def fit_ensemble(inputs, samples):
    shares = None if MIX is None else dict(zip(("pos", "hard", "easy"), MIX))
    return [train_cnn(inputs, samples, epochs=EPOCHS, seed=s, shares=shares) for s in SEEDS]


def score_with(models, inp, cands) -> np.ndarray:
    return np.mean([predict(m, inp, cands) for m in models], axis=0) if cands else np.empty(0)


def fit_l3(l3: dict, streams: list) -> BoundaryModel:
    X, ys, ye = (np.concatenate([l3[s][j] for s in streams]) for j in range(3))
    params = None if SEED == 0 else dict(BOUNDARY_PARAMS, random_state=2027 + SEED)
    return BoundaryModel.fit(X, ys, ye, params, win_s=L3_WIN_S, max_move_s=L3_MAX_MOVE_S)


COMBINE = {"l2": lambda p1, p2: p2, "mean": lambda p1, p2: (p1 + p2) / 2,
           "geo": lambda p1, p2: np.sqrt(p1 * p2), "min": lambda p1, p2: min(p1, p2)}


def keep(cands: list, p: np.ndarray, tau: float) -> list:
    """Candidates whose score (``SCORE``: layer-2 probability, possibly combined with the layer-1 peak
    probability ``c["score"]``) reaches ``tau``; the kept candidate carries that score."""
    out = []
    for c, q in zip(cands, p):
        sc = float(COMBINE[SCORE](c["score"], float(q)))
        if sc >= tau:
            out.append({**c, "score": sc})
    return out


def recall_by_type(events: dict, falls: dict, theta: float = 0.3) -> dict:
    hit, tot = {}, {}
    for sid, fs in falls.items():
        for t0, t1, ft in fs:
            tot[ft] = tot.get(ft, 0) + 1
            ok = any(temporal_iou(e["t_start"], e["t_end"], t0, t1) >= theta for e in events.get(sid, []))
            hit[ft] = hit.get(ft, 0) + int(ok)
    return {ft: f"{hit[ft]}/{tot[ft]}" for ft in sorted(tot)}


def report(events, ground, durations, falls) -> dict:
    return {**summary(score(events, ground, durations)), "recall_by_type@0.3": recall_by_type(events, falls)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    hi_r4 = json.loads((CV / "summary.json").read_text())["threshold"]
    oof = dict(np.load(CV / "oof_probs.npz"))
    ids = list_streams("train")
    raw_inputs = [StreamInput(curves(s), oof[s].astype(np.float32)) for s in ids]
    norm = Normaliser.fit(raw_inputs)
    inputs = [norm.apply(i) for i in raw_inputs]
    sig = {s: signals(s, oof[s]) for s in ids}
    dur = {s: sig[s].n / RATE_HZ for s in ids}
    falls, flagged = falls_of("train")
    cands = {s: events_from_probs(oof[s], PROPOSAL_HI, 0.5) for s in ids}
    rng = np.random.default_rng(2027 + SEED)
    extra = {s: events_from_probs(oof[s], EXTRA_HI, 0.5) for s in ids}
    energy = {s: np.asarray(np.load(FEAT / f"{s}.npy", mmap_mode="r")[:, COLS[0]]) for s in ids}
    l2 = {s: layer2_samples(k, cands[s], extra[s], energy[s], falls.get(s, []), flagged.get(s, []), rng)
          for k, s in enumerate(ids)}
    if HARD_FROM_RUNS:
        for k, s in enumerate(ids):
            l2[s] += other_run_negatives(k, s, l2[s], falls.get(s, []), flagged.get(s, []))
    by_group = {}
    for v in l2.values():
        for x in v:
            by_group[x.group] = by_group.get(x.group, 0) + 1
    print("layer-2 samples by group:", by_group, flush=True)
    l3 = {s: training_samples(sig[s], cands[s], [(a, b) for a, b, _ in falls.get(s, [])], rng=rng,
                              jitter_s=L3_JITTER_S, win_s=L3_WIN_S) for s in ids}
    reuse = "--reuse-layer2" in sys.argv
    n_pos = sum(x.label for v in l2.values() for x in v)
    print(f"candidates {sum(map(len, cands.values()))}; layer-2 samples {sum(map(len, l2.values()))} ({n_pos} positive)",
          flush=True)

    # cross-validation on train
    if (EDGE_B or SCORE != "l2") and not reuse:
        raise SystemExit("--edge-curves / --score only change layers 3 / keeping: use them with --reuse-layer2")
    if reuse and not (L2_DIR / "train_oof_layer2.npz").exists():
        raise SystemExit(f"--reuse-layer2: no previous layer-2 run in {L2_DIR}")
    if VAL_ONLY and not (OUT / "train_oof_layer2.npz").exists():
        raise SystemExit(f"--val-only: run --train-only first ({OUT})")
    p_oof = dict(np.load(L2_DIR / "train_oof_layer2.npz")) if reuse else {}
    if VAL_ONLY:
        p_oof = dict(np.load(OUT / "train_oof_layer2.npz"))
    l3_fold = {}
    for held in ids:
        if not reuse and not VAL_ONLY:
            tr = [x for s in ids if s != held for x in l2[s]]
            p_oof[held] = score_with(fit_ensemble(inputs, tr), inputs[ids.index(held)], cands[held])
        l3_fold[held] = fit_l3(l3, [s for s in ids if s != held])
        print(f"  {held}: {len(cands[held])} candidates, {time.time() - t_start:.0f} s", flush=True)
    assert all(len(p_oof[s]) == len(cands[s]) for s in ids)

    ground = ground_truth("train")
    rows = []
    for tau in KEEP_GRID:
        ev = {s: refine(l3_fold[s], sig[s], keep(cands[s], p_oof[s], tau)) for s in ids}
        rows.append({"threshold": float(tau), **summary(score(ev, ground, dur))})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(OUT / "train_keep_sweep.csv", index=False)
    tau = float(choose_plateau(sweep))
    base = {s: events_from_probs(oof[s], hi_r4, 0.5) for s in ids}
    cv_events = {
        "%s (threshold %.2f)" % (LAYER1, hi_r4): base,
        LAYER1 + " + layer 3": {s: refine(l3_fold[s], sig[s], base[s]) for s in ids},
        "layer 1 (0.2) + layer 2": {s: keep(cands[s], p_oof[s], tau) for s in ids},
        "layer 1 + 2 + 3": {s: refine(l3_fold[s], sig[s], keep(cands[s], p_oof[s], tau)) for s in ids},
    }
    cv = {k: report(ev, ground, dur, falls) for k, ev in cv_events.items()}
    np.savez(OUT / "train_oof_layer2.npz", **{s: p_oof[s] for s in ids})
    json.dump(cv_events, open(OUT / "train_cv_events.json", "w"))
    if TRAIN_ONLY:
        json.dump({"keep_threshold": tau, "layer1": LAYER1, "posture": POSTURE, "seed": SEED, "mix": MIX,
                   "hard_runs": HARD_FROM_RUNS, "score": SCORE, "train_cv": cv},
                  open(OUT / "results.json", "w", encoding="utf-8"), indent=2)
        for k, v in cv.items():
            print(f"  {k:24s} F1 {v['f1_mean']:.3f} | @0.1 {v['f1@0.1']:.3f} @0.3 {v['f1@0.3']:.3f} @0.5 {v['f1@0.5']:.3f}"
                  f" | tp {v['tp']} fp {v['fp']} fn {v['fn']} | {v['recall_by_type@0.3']}")
        return

    # final: train on all 13, score validation once
    if reuse:
        models = []
        for state in torch.load(L2_DIR / "cnn_models.pt"):
            m = CNN(inputs[0].n_channels); m.load_state_dict(state); models.append(m.eval())
    else:
        models = fit_ensemble(inputs, [x for s in ids for x in l2[s]])
        torch.save([m.state_dict() for m in models], OUT / "cnn_models.pt")
    bm = fit_l3(l3, ids)
    vprob = dict(np.load(CV / "final" / "val_probs.npz"))
    vids = list(vprob)
    vin = {s: norm.apply(StreamInput(curves(s), vprob[s].astype(np.float32))) for s in vids}
    vsig = {s: signals(s, vprob[s]) for s in vids}
    vdur = {s: vsig[s].n / RATE_HZ for s in vids}
    vfalls, _ = falls_of("val")
    vc = {s: events_from_probs(vprob[s], PROPOSAL_HI, 0.5) for s in vids}
    vp = {s: score_with(models, vin[s], vc[s]) for s in vids}
    vk = {s: keep(vc[s], vp[s], tau) for s in vids}
    vb = {s: refine(bm, vsig[s], vk[s]) for s in vids}
    vbase = {s: events_from_probs(vprob[s], hi_r4, 0.5) for s in vids}
    vground = ground_truth("val")
    val_events = {
        "%s (threshold %.2f)" % (LAYER1, hi_r4): vbase,
        LAYER1 + " + layer 3": {s: refine(bm, vsig[s], vbase[s]) for s in vids},
        "layer 1 (0.2) + layer 2": {s: keep(vc[s], vp[s], tau) for s in vids},
        "layer 1 + 2 + 3": vb,
    }
    val = {k: report(ev, vground, vdur, vfalls) for k, ev in val_events.items()}
    json.dump(val_events, open(OUT / "val_events_all.json", "w"))
    rows = [{"stream_id": s, "t_start": c["t_start"], "t_end": c["t_end"], "p_layer2": float(q)}
            for s in vids for c, q in zip(vc[s], vp[s])]
    pd.DataFrame(rows).to_csv(OUT / "val_candidates.csv", index=False)
    rows = [{"stream_id": s, **e} for s in vids for e in vb[s]]
    pd.DataFrame(rows).to_csv(OUT / "val_events.csv", index=False)
    json.dump({"proposal_threshold": PROPOSAL_HI, "keep_threshold": tau, "layer1": LAYER1, "posture": POSTURE, "seeds": list(SEEDS), "chute04_boost": BOOST, "mix": MIX,
               "hard_runs": HARD_FROM_RUNS, "epochs": EPOCHS,
               "layer3": {"win_s": L3_WIN_S, "max_move_s": L3_MAX_MOVE_S, "jitter_s": L3_JITTER_S},
               "train_cv": cv, "val_once": val}, open(OUT / "results.json", "w", encoding="utf-8"), indent=2)
    print(f"keep threshold {tau:.2f}  ({time.time() - t_start:.0f} s)")
    for name, block in (("TRAIN CV (186 falls)", cv), ("VAL once (67 falls)", val)):
        print(name)
        for k, v in block.items():
            print(f"  {k:24s} F1 {v['f1_mean']:.3f} | @0.1 {v['f1@0.1']:.3f} @0.3 {v['f1@0.3']:.3f} @0.5 {v['f1@0.5']:.3f} "
                  f"| tp {v['tp']} fp {v['fp']} fn {v['fn']} | start {v['start_err_median']:.2f} end {v['end_err_median']:.2f}"
                  f" | {v['recall_by_type@0.3']}")


if __name__ == "__main__":
    main()
