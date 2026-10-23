"""Posture-change curves (feature group A1) from the raw amplitude, one value per frame.

The cached channels (frame difference, EMA residual) remove everything static, so a person lying
still after a fall is invisible to them. Here the static range profile (linear amplitude, no
background removal) a few seconds after frame ``t`` is compared with the one a few seconds before:

    before = mean amplitude over [t - gap - width, t - gap)
    after  = mean amplitude over (t + gap, t + gap + width]

per radar, for each scale ``(gap, width)`` in ``SCALES``:
- ``change``: ||after - before|| / ||before|| (relative, so the radar gain does not matter),
- ``decorr``: 1 - Pearson correlation of the two profiles (shape change only).

Columns (per scale): change averaged over radars, change of the radar that changed least (all
three radars agree), decorr averaged over radars. Only relative changes are used, never where in
range the person is (that would let the model learn the room layout).
"""
from __future__ import annotations

import numpy as np

from uwb_falltrack.io import RATE_HZ
from uwb_falltrack.preprocess import crop_range, iq_magnitude, pool_range

SCALES = ((2.0, 3.0), (3.0, 5.0))          # (gap_s, width_s)


def names() -> list[str]:
    return [f"posture_{k}_g{g:g}w{w:g}" for g, w in SCALES for k in ("change_mean", "change_min", "decorr_mean")]


def amplitude(cir: np.ndarray) -> np.ndarray:
    """Raw ``(3, T, 368)`` I/Q -> ``(3, T, 88)`` linear amplitude (same range crop and pooling as the cache)."""
    return pool_range(crop_range(iq_magnitude(cir)))


def _window_means(csum: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mean over frames [a, b) for each centre, from cumulative sums ``csum`` of shape (3, T + 1, F)."""
    n = csum.shape[1] - 1
    a, b = np.clip(a, 0, n - 1), np.clip(b, 1, n)
    b = np.maximum(b, a + 1)
    return (csum[:, b] - csum[:, a]) / (b - a)[None, :, None]


def posture_curves(amp: np.ndarray, rate: int = RATE_HZ, chunk: int = 4096) -> np.ndarray:
    """``(T, len(names()))`` float32 posture-change curves of one stream from ``(3, T, F)`` amplitude."""
    n = amp.shape[1]
    csum = np.zeros((amp.shape[0], n + 1, amp.shape[2]), dtype=np.float64)
    np.cumsum(amp, axis=1, out=csum[:, 1:])
    out = np.empty((n, len(names())), dtype=np.float32)
    col = 0
    for gap, width in SCALES:
        g, w = int(gap * rate), int(width * rate)
        for s in range(0, n, chunk):
            t = np.arange(s, min(n, s + chunk))
            before = _window_means(csum, t - g - w, t - g)        # (3, len(t), F)
            after = _window_means(csum, t + g + 1, t + g + w + 1)
            change = np.linalg.norm(after - before, axis=2) / (np.linalg.norm(before, axis=2) + 1e-12)
            bc = before - before.mean(axis=2, keepdims=True)
            ac = after - after.mean(axis=2, keepdims=True)
            corr = (bc * ac).sum(axis=2) / (np.linalg.norm(bc, axis=2) * np.linalg.norm(ac, axis=2) + 1e-12)
            out[t, col] = change.mean(axis=0)
            out[t, col + 1] = change.min(axis=0)
            out[t, col + 2] = 1 - corr.mean(axis=0)
        col += 3
    return out
