"""Convert dense 0..1 scores to half-open event intervals on the original clock."""
from __future__ import annotations

from numbers import Integral, Real

import numpy as np
from scipy.ndimage import uniform_filter1d

from uwb_falltrack.io import RATE_HZ


def events_from_probs(
    probs: np.ndarray, hi: float, lo_ratio: float = 0.5, smooth: int = 25,
    merge_gap_s: float = 0.8, min_len_s: float = 0.6, rate_hz: float = RATE_HZ,
) -> list[dict]:
    """Smooth, grow around high-threshold peaks, merge, then filter by length.

    Smoothing is centred with reflected edges (scipy origin=0). Every connected
    region >= hi*lo_ratio that contains a value >= hi is a candidate. Merge
    candidates separated by strictly less than merge_gap_s, THEN keep durations
    >= min_len_s. Score is the maximum smoothed value in the merged interval.
    This offline helper cannot measure an online alarm time; t_alarm is None.
    """
    values = np.asarray(probs)
    if values.ndim != 1 or values.dtype.kind not in "fiu":
        raise ValueError("probs must be a one-dimensional real numeric array")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("probs must be finite scores in [0,1]")
    for name, value in (("hi", hi), ("lo_ratio", lo_ratio)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not 0 < value <= 1:
            raise ValueError(f"{name} must be in (0,1]")
    if isinstance(smooth, (bool, np.bool_)) or not isinstance(smooth, Integral) or smooth <= 0:
        raise ValueError("smooth must be a positive integer")
    for name, value in (("merge_gap_s", merge_gap_s), ("min_len_s", min_len_s), ("rate_hz", rate_hz)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not np.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be finite and nonnegative")
    if min_len_s == 0 or rate_hz == 0:
        raise ValueError("min_len_s and rate_hz must be positive")
    if values.size == 0:
        return []

    smoothed = np.clip(uniform_filter1d(values.astype(np.float64), size=int(smooth),
                                       mode="reflect"), 0, 1)
    low_mask = smoothed >= hi * lo_ratio
    edges = np.diff(np.r_[False, low_mask, False].astype(np.int8))
    candidates = [(int(a), int(b)) for a, b in zip(np.flatnonzero(edges == 1),
                                                  np.flatnonzero(edges == -1))
                  if np.max(smoothed[a:b]) >= hi]
    merged = []
    for start, end in candidates:
        if merged and start - merged[-1][1] < merge_gap_s * rate_hz:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [
        {"t_start": start / rate_hz, "t_end": end / rate_hz,
         "score": float(np.max(smoothed[start:end])), "t_alarm": None}
        for start, end in merged if end - start >= min_len_s * rate_hz
    ]
