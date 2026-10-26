"""Background removal, normalisation and radar fusion."""
from __future__ import annotations
from pathlib import Path

import numpy as np
from scipy.signal import lfilter, lfilter_zi

from uwb_falltrack.config import EMA_TAU_S, LOG_EPS, RANGE_KEEP, RANGE_POOL
from uwb_falltrack.io import RATE_HZ

# ===== STEP 1: Find repeated frames and replace them by using linear intepolation =====

def find_repeated_frames(cir: np.ndarray) -> np.ndarray:
    """Boolean ``(n_radars, T)``: True where a frame is identical to the previous one."""
    repeated = np.zeros(cir.shape[:2], dtype=bool)
    repeated[:, 1:] = np.all(cir[:, 1:] == cir[:, :-1], axis=2)
    return repeated

def fill_repeated_frames(cir: np.ndarray) -> np.ndarray:
    """Replace held (repeated) frames by linear interpolation between real frames."""
    out = cir.astype(np.float64)
    frames = np.arange(cir.shape[1])
    repeated = find_repeated_frames(cir)
    for r in range(cir.shape[0]):
        held, real = repeated[r], ~repeated[r]
        for b in range(cir.shape[2]):
            out[r, held, b] = np.interp(frames[held], frames[real], out[r, real, b])
    return out.astype(np.float32)

# ===== STEP 2: Background removal =====

def ema_alpha(tau_s: float, rate_hz: float = RATE_HZ) -> float:
    """Smoothing factor of an exponential average with time constant ``tau_s``."""
    if tau_s <= 0:
        raise ValueError("tau_s must be positive")
    return float(np.exp(-1.0 / (rate_hz * tau_s)))

def remove_background_ema(cir: np.ndarray, tau_s: float, rate_hz: float = RATE_HZ) -> np.ndarray:
    """Subtract a causal exponential moving average along time.

    ``cir`` has shape ``(n_radars, T, n_bins)``. For every radar and range bin:

        s_0 = x_0
        s_t = alpha * s_{t-1} + (1 - alpha) * x_t
        y_t = x_t - s_t
    """
    alpha = ema_alpha(tau_s, rate_hz)
    b, a = [1.0 - alpha], [1.0, -alpha]
    x = cir.astype(np.float64)
    zi = lfilter_zi(b, a)[0] * x[:, :1, :]
    background, _ = lfilter(b, a, x, axis=1, zi=zi)
    return (x - background).astype(np.float32)

def frame_difference(cir: np.ndarray) -> np.ndarray:
    """First difference along time, ``y_t = x_t - x_{t-1}``, with ``y_0 = 0``."""
    return np.diff(cir, axis=1, prepend=cir[:, :1, :]).astype(np.float32)

def background_variants(cir: np.ndarray, taus_s: tuple[float, ...] = (1.0, 2.0, 3.0)) -> dict[str, np.ndarray]:
    """``{"ema1": ..., "ema2": ..., "ema3": ..., "diff": ...}``, each ``(n_radars, T, n_bins)``."""
    variants = {f"ema{tau:g}": remove_background_ema(cir, tau) for tau in taus_s}
    variants["diff"] = frame_difference(cir)
    return variants

# ===== STEP 3: I/Q to amplitude, drop edge bins, pool range bins =====

N_RANGE = 184


def iq_magnitude(x: np.ndarray) -> np.ndarray:
    """``(..., 368)`` real I/Q → ``(..., 184)`` amplitude ``sqrt(I**2 + Q**2)``."""
    return np.hypot(x[..., :N_RANGE], x[..., N_RANGE:]).astype(np.float32)


def crop_range(x: np.ndarray, keep: slice = RANGE_KEEP) -> np.ndarray:
    """Drop unreliable edge bins: ``(..., 184)`` → ``(..., 176)``."""
    return x[..., keep]


def pool_range(x: np.ndarray, factor: int = 2) -> np.ndarray:
    """Average groups of ``factor`` neighbouring range bins: ``(..., 176)`` → ``(..., 88)``."""
    n = x.shape[-1] // factor * factor
    return x[..., :n].reshape(*x.shape[:-1], n // factor, factor).mean(axis=-1)


# ===== STEP 4: Log compression and normalisation =====

# LOG_EPS (config) is about the 0.1th percentile of the amplitude; it avoids log(0)


def log_amplitude(x: np.ndarray, eps: float = LOG_EPS) -> np.ndarray:
    """``log(x + eps)``: compresses amplitudes spanning several orders of magnitude."""
    return np.log(x + eps).astype(np.float32)


class RunningStats:
    """Per-channel mean/std accumulated over ``(C, T, F)`` arrays, one stream at a time."""

    def __init__(self) -> None:
        self.count = 0
        self.total = None
        self.total_sq = None

    def update(self, x: np.ndarray) -> None:
        x = x.astype(np.float64)
        s, s2 = x.sum(axis=(1, 2)), (x ** 2).sum(axis=(1, 2))
        self.total = s if self.total is None else self.total + s
        self.total_sq = s2 if self.total_sq is None else self.total_sq + s2
        self.count += x.shape[1] * x.shape[2]

    def result(self) -> dict[str, np.ndarray]:
        mean = self.total / self.count
        std = np.sqrt(self.total_sq / self.count - mean ** 2)
        return {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}


def normalize(x: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    """Standardise each channel of ``(C, T, F)`` with statistics fitted on TRAIN."""
    return ((x - stats["mean"][:, None, None]) / stats["std"][:, None, None]).astype(np.float32)

# ===== STEP 5: Full pipeline and cached features =====

CHANNEL_NAMES = ["diff_r0", "diff_r1", "diff_r2", "ema_r0", "ema_r1", "ema_r2"]


def preprocess_stream(cir: np.ndarray, tau_s: float = EMA_TAU_S, pool: int = RANGE_POOL) -> np.ndarray:
    """Raw ``(3, T, 368)`` → ``(6, T, 88)`` log-amplitude features, NOT yet normalised.

    Channels follow ``CHANNEL_NAMES``: frame difference for radars 0-2, then EMA residual for radars 0-2.
    """
    filled = fill_repeated_frames(cir)                                   # STEP 1
    channels = [frame_difference(filled), remove_background_ema(filled, tau_s)]   # STEP 2
    feats = [log_amplitude(pool_range(crop_range(iq_magnitude(c)), pool))         # STEP 3 + 4a
             for c in channels]
    return np.concatenate(feats, axis=0)


def load_features(stream_id: str, processed_dir: Path) -> np.ndarray:
    """Cached ``(6, T, 88)`` features of one stream, normalised with the TRAIN statistics."""
    processed_dir = Path(processed_dir)
    features = np.load(processed_dir / f"{stream_id}.npy")
    stats = dict(np.load(processed_dir / "norm_stats.npz"))
    return normalize(features, stats)