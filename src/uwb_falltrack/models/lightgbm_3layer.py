"""The chosen detector: LightGBM proposals -> CNN-BiLSTM verification -> boundary regression.

1. Layer 1 (LightGBM, run R8, features v3) gives a fall probability per frame; cut at the low
   threshold ``PROPOSAL_HI`` it gives candidate intervals, so that most falls get one.
2. Layer 2 (``CNN_SEEDS`` small CNN-BiLSTMs, scores averaged) scores each candidate from 10 s of curves
   around it. A candidate is kept when the combined score of its layer-1 peak probability and its layer-2
   probability (``KEEP_SCORE``) reaches the keep threshold, chosen on train cross-validation.
3. Layer 3 (two LightGBM regressors) moves the start and end of each kept candidate.

Layer-2 labels: 1 if the candidate overlaps an evaluated fall with tIoU >= ``POS_IOU``, 0 if it does
not touch any fall; candidates touching a flagged fall (+-2 s) or overlapping a fall only a little
are left out. Every evaluated fall also gives ``N_JITTER`` positives with edges moved by up to 1 s.
Negatives besides the candidates: layer-1 candidates at the very low threshold ``EXTRA_HI``,
``N_MOTION`` intervals per stream centred on strong motion (top 10 % of the 0.5 s difference energy:
activities, joins) and ``N_RANDOM`` random intervals, all at least ``NEG_MARGIN_S`` from any fall.

Training (``scripts/2_train.py``) uses the functions below; ``ThreeLayerModel`` is the exported model
(``MODEL_DIR``, ``REFIT_DIR``). Settings: ``uwb_falltrack.model_configs.lightgbm_3layer``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

from abc2027.evaluate import temporal_iou
from uwb_falltrack.model_configs import lightgbm_3layer as C
from uwb_falltrack.features.store import StreamFeatures
from uwb_falltrack.io import RATE_HZ, load_events
from uwb_falltrack.models.boundary_model import BoundaryModel, Signals
from uwb_falltrack.models.layer2_cnn import CNN, Normaliser, Sample, StreamInput, predict, train_cnn
from uwb_falltrack.postprocess import events_from_probs

COMBINE = {
    "l2": lambda p1, p2: p2,
    "mean": lambda p1, p2: (p1 + p2) / 2,
    "w_l2": lambda p1, p2: 0.35 * p1 + 0.65 * p2,
    "geo": lambda p1, p2: np.sqrt(p1 * p2),
    "geo_w": lambda p1, p2: (p1 ** 0.35) * (p2 ** 0.65),
    "min": lambda p1, p2: min(p1, p2),
}


def falls_of(split: str) -> tuple[dict, dict]:
    """Evaluated and flagged falls per stream: ``{stream: [(t_start, t_end, fall_type), ...]}``."""
    ev, fl = {}, {}
    for e in load_events(split):
        (fl if e.flagged else ev).setdefault(e.stream_id, []).append((e.t_start, e.t_end, e.fall_type))
    return ev, fl


def label(c: dict, falls: list, flagged: list) -> int | None:
    a, b = c["t_start"], c["t_end"]
    if any(a < t1 + C.FLAG_MARGIN_S and b > t0 - C.FLAG_MARGIN_S for t0, t1, _ in flagged):
        return None
    best = max([temporal_iou(a, b, t0, t1) for t0, t1, _ in falls] or [0.0])
    if best >= C.POS_IOU:
        return 1
    return 0 if best == 0 else None


def layer2_samples(k: int, cands: list, extra: list, energy: np.ndarray, falls: list, flagged: list, rng) -> list[Sample]:
    """Layer-2 training samples of stream ``k``."""
    out = []
    for c in cands:
        y = label(c, falls, flagged)
        if y is not None:
            out.append(Sample(k, c["t_start"], c["t_end"], y, "pos" if y == 1 else "hard"))
    for t0, t1, _ in falls:
        for _ in range(C.N_JITTER):
            out.append(Sample(k, t0 + rng.uniform(-1, 1), t1 + rng.uniform(-1, 1), 1, "pos"))
    out += [Sample(k, c["t_start"], c["t_end"], 0, "hard") for c in extra if label(c, falls, flagged) == 0]
    t = np.arange(len(energy)) / RATE_HZ
    free = np.ones(len(energy), bool)
    for t0, t1, _ in falls + flagged:
        free &= (t < t0 - C.NEG_MARGIN_S) | (t > t1 + C.NEG_MARGIN_S)
    free[: 5 * RATE_HZ] = free[-5 * RATE_HZ:] = False
    strong = free & (energy >= np.quantile(energy, 0.9))
    for pool, n in ((np.flatnonzero(strong), C.N_MOTION), (np.flatnonzero(free), C.N_RANDOM)):
        for c in rng.choice(pool, size=min(n, len(pool)), replace=False) / RATE_HZ:
            half = rng.uniform(0.5, 1.5)
            out.append(Sample(k, c - half, c + half, 0, "easy"))
    return out


def signals(feat: StreamFeatures, prob: np.ndarray) -> Signals:
    """Layer-3 input signals of one stream."""
    return Signals.build(prob, *feat.energy())


def cnn_input(feat: StreamFeatures, prob: np.ndarray, with_posture: bool = C.USE_POSTURE) -> StreamInput:
    return StreamInput(feat.cnn_curves(with_posture), prob.astype(np.float32))


def fit_cnns(inputs: list[StreamInput], samples: list[Sample], seeds=C.CNN_SEEDS, shares: dict | None = None) -> list[CNN]:
    return [train_cnn(inputs, samples, epochs=C.CNN_EPOCHS, seed=s, shares=shares) for s in seeds]


def score_with(models: list[CNN], inp: StreamInput, cands: list) -> np.ndarray:
    return np.mean([predict(m, inp, cands) for m in models], axis=0) if cands else np.empty(0)


def fit_l3(l3: dict, streams: list, seed: int = 0) -> BoundaryModel:
    """Layer 3 trained on the samples (``boundary_model.training_samples``) of ``streams``."""
    X, ys, ye = (np.concatenate([l3[s][j] for s in streams]) for j in range(3))
    params = None if seed == 0 else dict(C.L3_PARAMS, random_state=C.SEED + seed)
    return BoundaryModel.fit(X, ys, ye, params, win_s=C.L3_WIN_S, max_move_s=C.L3_MAX_MOVE_S)


def refine(model: BoundaryModel, sig: Signals, events: list, passes: int = 1) -> list:
    """Layer 3, applied ``passes`` times."""
    for _ in range(passes):
        events = model.refine(sig, events)
    return events


def keep(cands: list, p: np.ndarray, tau: float, mode: str = C.KEEP_SCORE) -> list:
    """Candidates whose score (``mode``: layer-2 probability, possibly combined with the layer-1 peak
    probability ``c["score"]``) reaches ``tau``; the kept candidate carries that score."""
    out = []
    for c, q in zip(cands, p):
        sc = float(COMBINE[mode](c["score"], float(q)))
        if sc >= tau:
            out.append({**c, "score": sc})
    return out


def recall_by_type(events: dict, falls: dict, theta: float = 0.3) -> dict:
    """``{fall_type: "hit/total"}`` of the evaluated falls matched at tIoU >= ``theta``."""
    hit, tot = {}, {}
    for sid, fs in falls.items():
        for t0, t1, ft in fs:
            tot[ft] = tot.get(ft, 0) + 1
            ok = any(temporal_iou(e["t_start"], e["t_end"], t0, t1) >= theta for e in events.get(sid, []))
            hit[ft] = hit.get(ft, 0) + int(ok)
    return {ft: f"{hit[ft]}/{tot[ft]}" for ft in sorted(tot)}


def print_report(name: str, v: dict) -> None:
    print(f"  {name:24s} F1 {v['f1_mean']:.3f} | @0.1 {v['f1@0.1']:.3f} @0.3 {v['f1@0.3']:.3f} @0.5 {v['f1@0.5']:.3f} "
          f"| tp {v['tp']} fp {v['fp']} fn {v['fn']} | start {v['start_err_median']:.2f} end {v['end_err_median']:.2f}"
          f" | {v.get('recall_by_type@0.3', '')}", flush=True)


class _Booster:
    """A LightGBM booster loaded from text, used like the fitted regressor it was saved from."""

    def __init__(self, path: Path):
        self.booster = lgb.Booster(model_file=str(path))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.booster.predict(X)


@dataclass
class ThreeLayerModel:
    layer1: lgb.Booster
    cnns: list[CNN]
    norm: Normaliser
    layer3: BoundaryModel
    keep_threshold: float
    layer1_threshold: float           # layer 1 alone (for reports only)
    features: list[str]               # LightGBM feature names, in column order
    stats: dict[str, np.ndarray]      # per-channel normalisation of the (6, T, 88) channels, fitted on train
    with_posture: bool = C.USE_POSTURE
    keep_score: str = C.KEEP_SCORE
    proposal_hi: float = C.PROPOSAL_HI

    def layer1_probs(self, feat: StreamFeatures) -> np.ndarray:
        if feat.names != self.features:
            raise ValueError("stream features do not match the saved model")
        return self.layer1.predict(np.asarray(feat.gbm))

    def detect_stream(self, feat: StreamFeatures, prob: np.ndarray) -> list[dict]:
        """Fall events of one stream from its features and layer-1 probabilities."""
        inp = self.norm.apply(cnn_input(feat, prob, self.with_posture))
        c = events_from_probs(prob, self.proposal_hi)
        kept = keep(c, score_with(self.cnns, inp, c), self.keep_threshold, self.keep_score)
        return refine(self.layer3, signals(feat, prob), kept)

    def save(self, d: Path = C.MODEL_DIR) -> None:
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        self.layer1.save_model(str(d / "layer1_lgbm.txt"))
        torch.save([m.state_dict() for m in self.cnns], d / "layer2_cnn.pt")
        np.savez(d / "layer2_norm.npz", mean=self.norm.mean, std=self.norm.std)
        np.savez(d / "norm_stats.npz", **self.stats)
        self.layer3.start.booster_.save_model(str(d / "layer3_start.txt"))
        self.layer3.end.booster_.save_model(str(d / "layer3_end.txt"))
        meta = {"keep_threshold": self.keep_threshold, "layer1_threshold": self.layer1_threshold,
                "with_posture": self.with_posture, "keep_score": self.keep_score, "proposal_hi": self.proposal_hi,
                "layer3": {"win_s": self.layer3.win_s, "max_move_s": self.layer3.max_move_s},
                "features": self.features}
        (d / "model.json").write_text(json.dumps(meta, indent=1))

    @classmethod
    def load(cls, d: Path = C.MODEL_DIR) -> "ThreeLayerModel":
        d = Path(d)
        meta = json.loads((d / "model.json").read_text())
        norm = np.load(d / "layer2_norm.npz")
        n_ch = len(norm["mean"]) + 2
        cnns = []
        for state in torch.load(d / "layer2_cnn.pt"):
            m = CNN(n_ch)
            m.load_state_dict(state)
            cnns.append(m.eval())
        l3 = BoundaryModel(_Booster(d / "layer3_start.txt"), _Booster(d / "layer3_end.txt"),
                           meta["layer3"]["win_s"], meta["layer3"]["max_move_s"])
        return cls(lgb.Booster(model_file=str(d / "layer1_lgbm.txt")), cnns, Normaliser(norm["mean"], norm["std"]), l3,
                   meta["keep_threshold"], meta["layer1_threshold"], meta["features"], dict(np.load(d / "norm_stats.npz")),
                   meta["with_posture"], meta["keep_score"], meta["proposal_hi"])
