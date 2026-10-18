"""Background removal, normalisation and radar fusion."""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter, lfilter_zi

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