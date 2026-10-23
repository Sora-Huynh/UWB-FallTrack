"""Stage 2: learn how far to move the start and end of each detected fall.

Stage 1 (the LightGBM frame detector + hysteresis) gives candidate intervals. For each candidate,
two LightGBM regressors predict ``true_start - start`` and ``true_end - end`` (seconds) from what
the signals look like around each edge:

- the stage-1 fall probability (smoothed over 0.5 s),
- the motion energy of the frame-difference and EMA channels (log10 energy over 0.5 s), taken
  relative to the highest energy inside the candidate,

sampled every 0.1 s from ``-win_s`` to ``+win_s`` around the edge (default ``WIN_S``), plus the
candidate length and the position of the probability and energy peaks. Looser candidates (layer 1 of
the three-layer detector, cut at a low threshold) need a wider window and larger moves.

Training samples: the stage-1 detections of the training streams *made by a model that did not see
that stream* (out-of-fold), matched to a true fall, plus jittered copies of every true fall (random
shifts of both edges), so the regressors see many kinds of misplaced edges.
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
from scipy.ndimage import uniform_filter1d

from uwb_falltrack.io import RATE_HZ

WIN_S = 2.0
STEP_S = 0.1
OFFSETS = np.round(np.arange(-WIN_S, WIN_S + 1e-9, STEP_S), 3)   # default window
MAX_MOVE_S = 2.0
PARAMS = dict(objective="huber", alpha=0.5, n_estimators=500, learning_rate=0.03, num_leaves=15,
              min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
              random_state=2027, n_jobs=-1, verbose=-1)


@dataclass
class Signals:
    """Per-frame signals of one stream."""
    prob: np.ndarray          # smoothed stage-1 probability
    e_diff: np.ndarray        # log10 motion energy, frame-difference channels
    e_ema: np.ndarray         # log10 motion energy, EMA channels
    extra: np.ndarray | None = None   # optional (T, K) curves (e.g. edge_curves), sampled as they are

    @classmethod
    def build(cls, prob: np.ndarray, e_diff: np.ndarray, e_ema: np.ndarray, smooth: int = 25,
              extra: np.ndarray | None = None) -> "Signals":
        p = uniform_filter1d(np.asarray(prob, dtype=np.float64), smooth, mode="nearest")
        return cls(p, np.asarray(e_diff, dtype=np.float64), np.asarray(e_ema, dtype=np.float64),
                   None if extra is None else np.asarray(extra, dtype=np.float64))

    @property
    def n(self) -> int:
        return len(self.prob)


def offsets(win_s: float = WIN_S) -> np.ndarray:
    return np.round(np.arange(-win_s, win_s + 1e-9, STEP_S), 3)


def _sample(x: np.ndarray, t_s: float, win_s: float = WIN_S) -> np.ndarray:
    idx = np.clip(np.round((t_s + offsets(win_s)) * RATE_HZ).astype(int), 0, len(x) - 1)
    return x[idx]


def candidate_features(sig: Signals, start_s: float, end_s: float, win_s: float = WIN_S) -> np.ndarray:
    """Feature vector of one candidate interval: [start-edge block, end-edge block, globals]."""
    a = int(np.clip(round(start_s * RATE_HZ), 0, sig.n - 1))
    b = int(np.clip(round(end_s * RATE_HZ), a + 1, sig.n))
    e_peak = sig.e_diff[a:b].max()
    m_peak = sig.e_ema[a:b].max()
    p_peak = sig.prob[a:b].max()
    blocks = []
    for t in (start_s, end_s):
        blocks += [_sample(sig.prob, t, win_s), _sample(sig.e_diff, t, win_s) - e_peak, _sample(sig.e_ema, t, win_s) - m_peak]
        if sig.extra is not None:
            blocks += [_sample(sig.extra[:, k], t, win_s) for k in range(sig.extra.shape[1])]
    length = (b - a) / RATE_HZ
    globals_ = np.array([length, p_peak, (a + np.argmax(sig.prob[a:b]) - a) / RATE_HZ / length,
                         (np.argmax(sig.e_diff[a:b])) / RATE_HZ / length, e_peak, m_peak])
    return np.concatenate(blocks + [globals_])


def feature_names(win_s: float = WIN_S) -> list[str]:
    names = []
    for edge in ("start", "end"):
        for sig in ("prob", "ediff", "eema"):
            names += [f"{edge}_{sig}_{o:+.1f}s" for o in offsets(win_s)]
    return names + ["length_s", "prob_peak", "prob_peak_pos", "ediff_peak_pos", "ediff_peak", "eema_peak"]


def training_samples(sig: Signals, detections: list[dict], falls: list[tuple[float, float]],
                     n_jitter: int = 20, jitter_s: float = 1.5, min_iou: float = 0.05,
                     rng: np.random.Generator | None = None, win_s: float = WIN_S) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features, start targets and end targets for one stream.

    ``detections``: out-of-fold stage-1 events; each one overlapping a true fall (tIoU >= ``min_iou``)
    gives a sample. ``falls``: evaluated true falls ``(t_start, t_end)``; each also gives
    ``n_jitter`` jittered candidates.
    """
    from abc2027.evaluate import temporal_iou
    rng = rng or np.random.default_rng(0)
    X, ys, ye = [], [], []
    for d in detections:
        best = max(falls, key=lambda f: temporal_iou(d["t_start"], d["t_end"], *f), default=None)
        if best is not None and temporal_iou(d["t_start"], d["t_end"], *best) >= min_iou:
            X.append(candidate_features(sig, d["t_start"], d["t_end"], win_s)); ys.append(best[0] - d["t_start"]); ye.append(best[1] - d["t_end"])
    duration = sig.n / RATE_HZ
    for s, e in falls:
        for _ in range(n_jitter):
            cs = float(np.clip(s + rng.uniform(-jitter_s, jitter_s), 0, duration - 0.5))
            ce = float(np.clip(e + rng.uniform(-jitter_s, jitter_s), cs + 0.4, duration))
            X.append(candidate_features(sig, cs, ce, win_s)); ys.append(s - cs); ye.append(e - ce)
    if not X:
        return np.empty((0, len(feature_names(win_s)))), np.empty(0), np.empty(0)
    return np.array(X), np.array(ys), np.array(ye)


@dataclass
class BoundaryModel:
    start: lgb.LGBMRegressor
    end: lgb.LGBMRegressor
    win_s: float = WIN_S
    max_move_s: float = MAX_MOVE_S

    @classmethod
    def fit(cls, X: np.ndarray, y_start: np.ndarray, y_end: np.ndarray, params: dict | None = None,
            win_s: float = WIN_S, max_move_s: float = MAX_MOVE_S) -> "BoundaryModel":
        p = params or PARAMS
        return cls(lgb.LGBMRegressor(**p).fit(X, y_start), lgb.LGBMRegressor(**p).fit(X, y_end), win_s, max_move_s)

    def refine(self, sig: Signals, events: list[dict], min_len_s: float = 0.4) -> list[dict]:
        """Move the edges of ``events``; moves are clipped to ±``max_move_s``; overlaps are merged."""
        if not events:
            return []
        X = np.array([candidate_features(sig, e["t_start"], e["t_end"], self.win_s) for e in events])
        ds = np.clip(self.start.predict(X), -self.max_move_s, self.max_move_s)
        de = np.clip(self.end.predict(X), -self.max_move_s, self.max_move_s)
        duration = sig.n / RATE_HZ
        out = []
        for e, a, b in zip(events, ds, de):
            s = float(np.clip(e["t_start"] + a, 0, duration))
            t = float(np.clip(e["t_end"] + b, 0, duration))
            if t - s < min_len_s:                       # keep a minimal interval around the centre
                c = (s + t) / 2
                s, t = max(0.0, c - min_len_s / 2), min(duration, c + min_len_s / 2)
            out.append({**e, "t_start": round(s, 3), "t_end": round(t, 3)})
        merged = []
        for e in sorted(out, key=lambda x: x["t_start"]):
            if merged and e["t_start"] < merged[-1]["t_end"]:
                merged[-1] = {**merged[-1], "t_end": max(merged[-1]["t_end"], e["t_end"]), "score": max(merged[-1]["score"], e["score"])}
            else:
                merged.append(e)
        return merged
