"""Boundary curves (feature group B), one value per frame, for the boundary layer (layer 3).

From the 0.5 s log10 motion energy ``e`` of the frame-difference channels and the cached
frame-difference channels themselves:

- ``onset_z``   (B5): energy now vs the 3 s before (z-score over [t - 3 s, t - 0.5 s]); jumps at a
  fall start;
- ``offset_z``  (B5): energy now vs the 3 s after ([t + 0.5 s, t + 3 s]); high just before a fall end;
- ``slope``     (B5): change of energy over 0.2 s (per second);
- ``centroid_speed`` (B6): how fast the centre of the moving region moves in range, averaged over
  the radars (range bins per second). Only the speed is used, never the position;
- ``above_quiet`` (B7): energy above the stream's quiet level (20th percentile of the stream), low
  once the person lies still.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from uwb_falltrack.io import RATE_HZ

NAMES = ["onset_z", "offset_z", "slope", "centroid_speed", "above_quiet"]
ACTIVE_Z = 1.0


def _window_stats(x: np.ndarray, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std of x over frames [t + lo, t + hi) for every t (indices clipped at the edges)."""
    n = len(x)
    c1 = np.concatenate([[0.0], np.cumsum(x)])
    c2 = np.concatenate([[0.0], np.cumsum(x * x)])
    t = np.arange(n)
    a = np.clip(t + lo, 0, n - 1)
    b = np.clip(t + hi, 1, n)
    b = np.maximum(b, a + 1)
    m = (c1[b] - c1[a]) / (b - a)
    v = np.maximum((c2[b] - c2[a]) / (b - a) - m * m, 0.0)
    return m, np.sqrt(v)


def centroid_speed(diff: np.ndarray, rate: int = RATE_HZ, chunk: int = 8192) -> np.ndarray:
    """``diff``: normalised frame-difference channels ``(3, T, F)``; mean over radars of |d centroid / dt|."""
    n, f = diff.shape[1], diff.shape[2]
    bins = np.arange(f, dtype=np.float64)
    cen = np.zeros((diff.shape[0], n))
    mass = np.zeros((diff.shape[0], n))
    for s in range(0, n, chunk):
        w = np.maximum(np.asarray(diff[:, s:s + chunk], dtype=np.float64) - ACTIVE_Z, 0.0)
        mass[:, s:s + chunk] = w.sum(axis=2)
        cen[:, s:s + chunk] = (w * bins).sum(axis=2) / np.maximum(w.sum(axis=2), 1e-9)
    w_s = int(0.2 * rate)
    cen = uniform_filter1d(cen, w_s, axis=1, mode="nearest")
    speed = np.abs(np.gradient(cen, axis=1)) * rate
    speed[mass < 1.0] = 0.0                       # no moving region: centroid undefined
    return uniform_filter1d(speed.mean(axis=0), w_s, mode="nearest")


def edge_curves(e: np.ndarray, diff: np.ndarray, rate: int = RATE_HZ) -> np.ndarray:
    """``(T, 5)`` float32 curves of one stream (columns in ``NAMES``)."""
    e = np.asarray(e, dtype=np.float64)
    r = rate
    mb, sb = _window_stats(e, -3 * r, -r // 2)
    ma, sa = _window_stats(e, r // 2 + 1, 3 * r + 1)
    h = int(0.1 * r)
    slope = (np.roll(e, -h) - np.roll(e, h)) / (2 * h / r)
    slope[:h] = slope[-h:] = 0.0
    out = np.stack([(e - mb) / (sb + 0.1), (e - ma) / (sa + 0.1), slope, centroid_speed(diff, rate),
                    e - np.quantile(e, 0.2)], axis=1)
    return out.astype(np.float32)
