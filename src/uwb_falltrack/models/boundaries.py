"""Ways to place the start and end of a detected fall.

Detection stays the same (``postprocess.events_from_probs``: smoothed probability, high threshold,
hysteresis). These functions only move the edges of the detected events:

- ``shift``: add a constant to every start and end (systematic bias correction).
- ``relative``: per event, keep the frames around the probability peak that stay at or above
  ``frac`` times that event's own peak.
- ``energy``: per event, keep the frames around the peak of the motion energy (linear scale) that
  stay at or above ``frac`` times that peak, searching ``search_s`` seconds beyond the detection.
- ``fixed``: centre on the probability-weighted centre of the event, fixed length.

All return events ``{t_start, t_end, score, t_alarm}`` in seconds, inside the stream, start < end.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from uwb_falltrack.io import RATE_HZ


def _frames(e: dict, n: int, rate: int = RATE_HZ) -> tuple[int, int]:
    a = int(np.clip(round(e["t_start"] * rate), 0, n - 1))
    b = int(np.clip(round(e["t_end"] * rate), a + 1, n))
    return a, b


def _event(a: int, b: int, score: float, n: int, rate: int = RATE_HZ, min_frames: int = 5) -> dict:
    a, b = int(max(0, a)), int(min(n, b))
    if b - a < min_frames:                          # keep a minimal interval around the centre
        c = (a + b) // 2
        a, b = max(0, c - min_frames // 2), min(n, c - min_frames // 2 + min_frames)
    return {"t_start": a / rate, "t_end": b / rate, "score": score, "t_alarm": None}


def _merge(events: list[dict]) -> list[dict]:
    """Moved edges can make neighbours overlap; merge them so predictions stay one per fall."""
    out = []
    for e in sorted(events, key=lambda x: x["t_start"]):
        if out and e["t_start"] < out[-1]["t_end"]:
            out[-1] = {**out[-1], "t_end": max(out[-1]["t_end"], e["t_end"]), "score": max(out[-1]["score"], e["score"])}
        else:
            out.append(dict(e))
    return out


def shift(events: list[dict], n: int, start_s: float = 0.0, end_s: float = 0.0, rate: int = RATE_HZ) -> list[dict]:
    out = []
    for e in events:
        a, b = round((e["t_start"] + start_s) * rate), round((e["t_end"] + end_s) * rate)
        out.append(_event(a, max(b, a + 1), e["score"], n, rate))
    return _merge(out)


def _around_peak(x: np.ndarray, peak: int, level: float, lo: int, hi: int) -> tuple[int, int]:
    """Largest run [a, b) containing ``peak`` with ``x >= level``, limited to [lo, hi)."""
    a = peak
    while a > lo and x[a - 1] >= level:
        a -= 1
    b = peak + 1
    while b < hi and x[b] >= level:
        b += 1
    return a, b


def relative(events: list[dict], prob: np.ndarray, frac: float, smooth: int = 25, rate: int = RATE_HZ) -> list[dict]:
    p = uniform_filter1d(np.asarray(prob, dtype=np.float64), smooth, mode="nearest") if smooth > 1 else np.asarray(prob, float)
    n, out = len(p), []
    for e in events:
        a, b = _frames(e, n, rate)
        peak = a + int(np.argmax(p[a:b]))
        s, t = _around_peak(p, peak, frac * p[peak], 0, n)
        out.append(_event(s, t, e["score"], n, rate))
    return _merge(out)


def energy(events: list[dict], log_energy: np.ndarray, frac: float, search_s: float = 1.0, rate: int = RATE_HZ) -> list[dict]:
    """``log_energy``: log10 of the motion energy per frame (e.g. the 0.5 s energy-area feature)."""
    lin = 10.0 ** (np.asarray(log_energy, dtype=np.float64) - np.max(log_energy))
    n, out, pad = len(lin), [], int(search_s * rate)
    for e in events:
        a, b = _frames(e, n, rate)
        peak = a + int(np.argmax(lin[a:b]))
        s, t = _around_peak(lin, peak, frac * lin[peak], max(0, a - pad), min(n, b + pad))
        out.append(_event(s, t, e["score"], n, rate))
    return _merge(out)


def fixed(events: list[dict], prob: np.ndarray, length_s: float, rate: int = RATE_HZ) -> list[dict]:
    n, half, out = len(prob), length_s * rate / 2, []
    for e in events:
        a, b = _frames(e, n, rate)
        w = np.asarray(prob[a:b], dtype=np.float64)
        c = a + (np.sum(np.arange(len(w)) * w) / w.sum() if w.sum() > 0 else (b - a) / 2)
        out.append(_event(int(round(c - half)), int(round(c + half)), e["score"], n, rate))
    return _merge(out)
