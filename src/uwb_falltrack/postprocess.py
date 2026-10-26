"""From per-frame fall probabilities to scored fall events, for any model.

1. Smooth the probabilities with a centred moving average.
2. Hysteresis: a region is a fall when the smoothed probability stays at or above a low threshold
   ``lo = lo_ratio * hi`` and reaches the high threshold ``hi`` somewhere inside it. The high
   threshold decides *whether* there is a fall, the low one *where its edges are*.
3. Merge regions separated by less than ``merge_gap_s`` and drop regions shorter than ``min_len_s``
   (the same 0.8 s / 0.6 s rules as the confusion analysis).
4. Score with the official evaluator, flagged falls ignored as on the test set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from abc2027.evaluate import evaluate
from uwb_falltrack.config import LO_RATIO, MERGE_GAP_S, MIN_LEN_S, SMOOTH_FRAMES
from uwb_falltrack.io import DATA_ROOT, RATE_HZ, load_events



def _runs(mask: np.ndarray) -> list[list[int]]:
    edges = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return [[a, b] for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def events_from_probs(prob: np.ndarray, hi: float, lo_ratio: float = LO_RATIO, smooth: int = SMOOTH_FRAMES,
                      merge_gap_s: float = MERGE_GAP_S, min_len_s: float = MIN_LEN_S,
                      rate: int = RATE_HZ) -> list[dict]:
    """Fall events ``{t_start, t_end, score}`` (seconds, end exclusive) from per-frame probabilities."""
    p = uniform_filter1d(np.asarray(prob, dtype=np.float64), smooth, mode="nearest") if smooth > 1 else np.asarray(prob, float)
    regions = [r for r in _runs(p >= lo_ratio * hi) if p[r[0]:r[1]].max() >= hi]
    merged: list[list[int]] = []
    for a, b in regions:
        if merged and (a - merged[-1][1]) / rate < merge_gap_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [{"t_start": a / rate, "t_end": b / rate, "score": float(p[a:b].max()), "t_alarm": None}
            for a, b in merged if (b - a) / rate >= min_len_s]


def ground_truth(split: str, root=DATA_ROOT) -> list[dict]:
    """Official ground-truth records; flagged falls (low quality, needs review, ignore) are ignore zones."""
    return [{"stream_id": e.stream_id, "t_start": e.t_start, "t_end": e.t_end, "ignore": e.flagged}
            for e in load_events(split, root)]


def score(events: dict[str, list[dict]], ground: list[dict], durations: dict[str, float]) -> dict:
    """Official report for ``{stream_id: events}``."""
    preds = [{"stream_id": sid, **e} for sid, evs in events.items() for e in evs]
    return evaluate(ground, preds, durations)


def summary(report: dict) -> dict:
    by = report["by_theta"]
    main = by["0.3"]
    return {"f1_mean": report["ranking_score"]["f1_mean"],
            "f1@0.1": by["0.1"]["f1"], "f1@0.3": main["f1"], "f1@0.5": by["0.5"]["f1"],
            "precision@0.3": main["precision"], "recall@0.3": main["recall"],
            "tp": main["tp"], "fp": main["fp"], "fn": main["fn"],
            "fa_per_hour": main["false_alarms_per_hour"],
            "start_err_median": main["start_error_median_abs"], "end_err_median": main["end_error_median_abs"],
            "mean_tiou": main["mean_tiou"]}


def sweep(probs: dict[str, np.ndarray], ground: list[dict], thresholds, lo_ratio: float = LO_RATIO,
          **kwargs) -> pd.DataFrame:
    """Official scores for each high threshold."""
    durations = {sid: len(p) / RATE_HZ for sid, p in probs.items()}
    rows = []
    for hi in thresholds:
        events = {sid: events_from_probs(p, hi, lo_ratio, **kwargs) for sid, p in probs.items()}
        rows.append({"threshold": float(hi), **summary(score(events, ground, durations))})
    return pd.DataFrame(rows)


def choose_plateau(table: pd.DataFrame, tolerance: float = 0.01) -> float:
    """Middle of the thresholds whose mean F1 is within ``tolerance`` of the best.

    Taking the middle of the plateau rather than the single best value makes the choice less
    sensitive to the few falls of the validation streams.
    """
    best = table["f1_mean"].max()
    near = table.loc[table["f1_mean"] >= best - tolerance, "threshold"].sort_values().to_numpy()
    return float(near[len(near) // 2])
