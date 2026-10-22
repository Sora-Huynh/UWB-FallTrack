"""Per-frame features for a gradient-boosting fall detector.

Each frame is described by statistics of the cached, normalised ``(6, T, 88)`` features over
several time windows around it. Nothing comes from the composition file, and the absolute range
position is left out on purpose (step 04 found it to be a strong shortcut); only its change over
time enters, as a speed.

1. Base signals per frame, separately for the frame-difference channels (0-2) and the EMA
   channels (3-5), combined over the three radars:
   ``act`` mean over range bins, ``peak`` max over range bins, ``spread`` number of bins above
   ``SPREAD_Z``, ``spread_min`` the smallest spread of the three radars (high on all radars at once
   points to a join), ``speed`` absolute speed of the range centroid in bins per second.
2. Context: centred moving means over 0.5, 1, 2 and 4 s, centred max and standard deviation over
   1 and 4 s, and the mean over 2-4 s before and 2-4 s after the frame. For ``act`` also
   after-minus-before and now-minus-before (the features are log amplitudes, so these are ratios).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from uwb_falltrack.io import RATE_HZ

SPREAD_Z = 1.0
BASE = ("act", "peak", "spread", "spread_min", "speed")
KINDS = ("diff", "ema")
MEAN_S = (0.5, 1.0, 2.0, 4.0)
MAXSTD_S = (1.0, 4.0)
SIDE_S = (2.0, 4.0)            # side windows cover [t-4 s, t-2 s] and [t+2 s, t+4 s]


def base_signals(features: np.ndarray, stats: dict[str, np.ndarray], chunk: int = 8192) -> dict[str, np.ndarray]:
    """``{"diff_act": (T,), ...}`` from raw cached features ``(6, T, 88)`` (normalised here, in chunks)."""
    n = features.shape[1]
    mean, std = stats["mean"][:, None, None], stats["std"][:, None, None]
    bins = np.arange(features.shape[2], dtype=np.float32)
    raw = {f"{k}_{b}": np.empty((3, n), dtype=np.float32) for k in KINDS for b in ("act", "peak", "spread", "centroid")}
    for a in range(0, n, chunk):
        x = (np.asarray(features[:, a:a + chunk], dtype=np.float32) - mean) / std     # (6, t, 88)
        w = np.clip(x, 0, None)
        cen = (w @ bins) / np.maximum(w.sum(axis=2), 1e-6)
        for k, ch in (("diff", slice(0, 3)), ("ema", slice(3, 6))):
            raw[f"{k}_act"][:, a:a + chunk] = x[ch].mean(axis=2)
            raw[f"{k}_peak"][:, a:a + chunk] = x[ch].max(axis=2)
            raw[f"{k}_spread"][:, a:a + chunk] = (x[ch] > SPREAD_Z).sum(axis=2)
            raw[f"{k}_centroid"][:, a:a + chunk] = cen[ch]
    out = {}
    for k in KINDS:
        out[f"{k}_act"] = raw[f"{k}_act"].mean(axis=0)
        out[f"{k}_peak"] = raw[f"{k}_peak"].max(axis=0)
        out[f"{k}_spread"] = raw[f"{k}_spread"].mean(axis=0)
        out[f"{k}_spread_min"] = raw[f"{k}_spread"].min(axis=0)
        smooth = uniform_filter1d(raw[f"{k}_centroid"], RATE_HZ // 2, axis=1, mode="nearest")
        speed = np.abs(np.gradient(smooth, axis=1)) * RATE_HZ                      # bins per second
        out[f"{k}_speed"] = uniform_filter1d(speed, RATE_HZ // 2, axis=1, mode="nearest").mean(axis=0)
    return out


def _shift(x: np.ndarray, frames: int) -> np.ndarray:
    """``y[t] = x[t + frames]``, holding the edge value outside the stream."""
    if frames == 0:
        return x.copy()
    idx = np.clip(np.arange(len(x)) + frames, 0, len(x) - 1)
    return x[idx]


def context_features(base: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    """Feature matrix ``(T, F)`` float32 and the feature names."""
    cols, names = [], []
    side_len = int(round((SIDE_S[1] - SIDE_S[0]) * RATE_HZ))
    side_off = int(round((SIDE_S[0] + SIDE_S[1]) / 2 * RATE_HZ))
    for name, s in base.items():
        s = s.astype(np.float64)
        for w in MEAN_S:
            cols.append(uniform_filter1d(s, int(w * RATE_HZ), mode="nearest")); names.append(f"{name}_mean{w:g}s")
        for w in MAXSTD_S:
            size = int(w * RATE_HZ)
            m = uniform_filter1d(s, size, mode="nearest")
            sq = uniform_filter1d(s * s, size, mode="nearest")
            cols.append(maximum_filter1d(s, size, mode="nearest")); names.append(f"{name}_max{w:g}s")
            cols.append(np.sqrt(np.maximum(sq - m * m, 0))); names.append(f"{name}_std{w:g}s")
        side = uniform_filter1d(s, side_len, mode="nearest")
        before, after = _shift(side, -side_off), _shift(side, side_off)
        cols += [before, after]; names += [f"{name}_before", f"{name}_after"]
        if name.endswith("_act"):
            now = uniform_filter1d(s, RATE_HZ, mode="nearest")
            cols += [after - before, now - before]; names += [f"{name}_after_minus_before", f"{name}_now_minus_before"]
    return np.stack(cols, axis=1).astype(np.float32), names


def stream_features(features: np.ndarray, stats: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    return context_features(base_signals(features, stats))
