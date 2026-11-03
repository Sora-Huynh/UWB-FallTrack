"""Leave-one-stream-out cross-validation of the LightGBM detector on the 13 training streams.

Each fold trains on 12 streams and predicts every frame of the held-out stream. The out-of-fold
probabilities of the 13 streams are pooled and scored once, with the official evaluator, on all
evaluated training falls; the threshold is chosen on these pooled predictions. The validation
streams are not touched here: they confirm the chosen configuration once, at the end.

Training samples (10 Hz by default) can be weighted by kind: evaluated falls, "hard" negatives
from chosen frame groups, and the remaining negatives. Flagged falls are never sampled, and
negatives within ``FLAG_MARGIN_S`` of a flagged fall can be left out (their labels are uncertain).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d
from sklearn.metrics import average_precision_score

from uwb_falltrack.frame_groups import GROUPS
from uwb_falltrack.model_configs.lightgbm_3layer import FLAG_MARGIN_S, THRESHOLD_GRID
from uwb_falltrack.io import RATE_HZ
from uwb_falltrack.postprocess import choose_plateau, events_from_probs, score, summary, sweep

HARD_GROUPS = ("join_adl_adl", "join_adl_fall", "join_fall_adl", "join_fall_fall", "join_other", "post_fall",
               "Marcher", "Faire_menage", "Enfiler_une_veste", "Mettre_des_chaussures", "Faire_pates")
THRESHOLDS = THRESHOLD_GRID


@dataclass
class TrainStream:
    stream_id: str
    X: np.ndarray            # (T, F) features of every frame
    labels: np.ndarray       # (T,) 1 fall, 0 non-fall, -1 flagged
    groups: np.ndarray       # (T,) frame-group indices


@dataclass
class Sampling:
    """``hard_share=None`` reproduces the first model: natural mix, falls up-weighted by
    ``scale_pos_weight`` (= 50% of the total weight)."""
    step: int = 5
    exclude_near_flagged: bool = False
    fall_share: float = 0.5
    hard_share: float | None = None
    hard_groups: tuple[str, ...] = HARD_GROUPS


def training_rows(s: TrainStream, sampling: Sampling) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row indices, labels and kind (0 normal, 1 hard, 2 fall) of the training samples of a stream."""
    idx = np.arange(0, len(s.labels), sampling.step)
    keep = s.labels[idx] >= 0
    if sampling.exclude_near_flagged:
        near = maximum_filter1d((s.labels == -1).astype(np.int8), 2 * int(FLAG_MARGIN_S * RATE_HZ) + 1) > 0
        keep &= ~(near[idx] & (s.labels[idx] == 0))
    idx = idx[keep]
    y = s.labels[idx].astype(np.int8)
    hard = np.isin(np.array(GROUPS)[s.groups[idx]], sampling.hard_groups)
    kind = np.where(y == 1, 2, np.where(hard, 1, 0)).astype(np.int8)
    return idx, y, kind


def sample_weights(y: np.ndarray, kind: np.ndarray, sampling: Sampling) -> np.ndarray:
    """Weights whose totals follow the requested shares; mean weight 1."""
    n = len(y)
    if sampling.hard_share is None:
        w = np.where(y == 1, (y == 0).sum() / max((y == 1).sum(), 1), 1.0)
    else:
        shares = {2: sampling.fall_share, 1: sampling.hard_share, 0: 1 - sampling.fall_share - sampling.hard_share}
        if min(shares.values()) < 0:
            raise ValueError("fall_share + hard_share must not exceed 1")
        w = np.zeros(n)
        for k, share in shares.items():
            m = kind == k
            if m.any():
                w[m] = share / m.sum()
    return (w * n / w.sum()).astype(np.float64)


@dataclass
class CVResult:
    oof: dict[str, np.ndarray]
    table: pd.DataFrame
    threshold: float
    summary: dict
    oof_ap: float
    train_ap: float
    recall_by_type: dict = field(default_factory=dict)


def run_cv(streams: list[TrainStream], params: dict, sampling: Sampling, features: list[int] | None = None,
           ground: list[dict] | None = None, events=None, lo_ratio: float = 0.5, verbose: bool = True) -> CVResult:
    """Leave-one-stream-out; ``features`` selects columns; ``events`` (FallEvent list) for recall by type."""
    cols = slice(None) if features is None else np.asarray(features)
    rows = [training_rows(s, sampling) for s in streams]
    oof, train_aps = {}, []
    for k, held in enumerate(streams):
        tr = [i for i in range(len(streams)) if i != k]
        X = np.concatenate([streams[i].X[rows[i][0]][:, cols] for i in tr])
        y = np.concatenate([rows[i][1] for i in tr])
        kind = np.concatenate([rows[i][2] for i in tr])
        model = lgb.LGBMClassifier(**params)
        model.fit(X, y, sample_weight=sample_weights(y, kind, sampling))
        oof[held.stream_id] = model.predict_proba(held.X[:, cols])[:, 1].astype(np.float32)
        if k == 0:
            train_aps.append(average_precision_score(y, model.predict_proba(X)[:, 1]))
        if verbose:
            print(f"  fold {k + 1}/{len(streams)} {held.stream_id} done", flush=True)
    labels = np.concatenate([s.labels for s in streams])
    probs = np.concatenate([oof[s.stream_id] for s in streams])
    keep = labels >= 0
    table = sweep(oof, ground, THRESHOLDS, lo_ratio)
    hi = choose_plateau(table)
    durations = {sid: len(p) / RATE_HZ for sid, p in oof.items()}
    summ = summary(score({sid: events_from_probs(p, hi, lo_ratio) for sid, p in oof.items()}, ground, durations))
    band = table[(table.threshold >= 0.4) & (table.threshold <= 0.95)].f1_mean
    summ["f1_mean_band_median"] = float(band.median())
    rec = {}
    if events is not None:
        from abc2027.evaluate import temporal_iou
        for e in events:
            if e.flagged or e.stream_id not in oof:
                continue
            ev = events_from_probs(oof[e.stream_id], hi, lo_ratio)
            best = max([temporal_iou(x["t_start"], x["t_end"], e.t_start, e.t_end) for x in ev] or [0])
            rec.setdefault(e.fall_type, []).append(best >= 0.3)
        rec = {k: float(np.mean(v)) for k, v in sorted(rec.items())}
    return CVResult(oof, table, hi, summ, float(average_precision_score(labels[keep] == 1, probs[keep])),
                    float(train_aps[0]), rec)

