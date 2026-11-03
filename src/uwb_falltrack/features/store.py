"""Per-stream model inputs: computed from the raw stream, or read from the cache that
``scripts/1_preprocess.py`` writes (``C`` = ``uwb_falltrack.model_configs.lightgbm_3layer``).

    config.PROCESSED_DIR   <stream>.npy (6, T, 88) log amplitudes, norm_stats.npz (TRAIN only), params.json
    C.POSTURE_DIR          <stream>.npy (T, 6) posture-change curves from the raw amplitude
    C.GBM_FEATURES_DIR     <stream>.npy (T, 142) LightGBM features v3, names.json
    C.CNN_CURVES_DIR       <stream>.npy (20, T) layer-2 input curves

Every stream is computed on its own; only the normalisation statistics are fitted, on train.
``compute`` gives the same arrays as the cache, so a new stream needs nothing but its ``.h5`` file
and the statistics saved with the model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from uwb_falltrack.config import PROCESSED_DIR
from uwb_falltrack.model_configs.lightgbm_3layer import CNN_CURVES_DIR, GBM_FEATURES_DIR, POSTURE_DIR
from uwb_falltrack.features.gbm_features import stream_features
from uwb_falltrack.features.posture import amplitude, posture_curves
from uwb_falltrack.models.layer2_cnn import stream_curves
from uwb_falltrack.preprocess import preprocess_stream

ENERGY_COLUMNS = ("diff_energy_area0.5s", "ema_energy_area0.5s")   # motion energy used by layers 2 and 3


@dataclass
class StreamFeatures:
    """Model inputs of one stream."""
    gbm: np.ndarray           # (T, 142) LightGBM features v3
    posture: np.ndarray       # (T, 6) posture-change curves
    curves: np.ndarray        # (20, T) layer-2 curves
    names: list[str]          # column names of ``gbm``

    def energy(self) -> tuple[np.ndarray, np.ndarray]:
        """Motion energy of the frame-difference and EMA channels (log10, 0.5 s area)."""
        return tuple(np.asarray(self.gbm[:, self.names.index(c)]) for c in ENERGY_COLUMNS)

    def cnn_curves(self, with_posture: bool) -> np.ndarray:
        """Layer-2 input curves ``(20, T)``, plus the 6 posture curves when ``with_posture``."""
        return np.vstack([self.curves, self.posture.T]) if with_posture else self.curves


def compute(cir: np.ndarray, stats: dict[str, np.ndarray], raw: np.ndarray | None = None) -> StreamFeatures:
    """Model inputs of one stream from its raw ``cir`` ``(3, T, 368)``; ``raw`` is its ``(6, T, 88)``
    preprocessed channels when already computed."""
    raw = preprocess_stream(cir) if raw is None else raw
    p = posture_curves(amplitude(cir))
    X, names = stream_features(raw, stats, "v3", posture=p)
    assert len(X) == len(p)
    e = [X[:, names.index(c)] for c in ENERGY_COLUMNS]
    return StreamFeatures(X, p, stream_curves(raw, stats, *e), names)


def load(stream_id: str) -> StreamFeatures:
    """Cached model inputs of one stream (``gbm`` memory-mapped)."""
    return StreamFeatures(np.load(GBM_FEATURES_DIR / f"{stream_id}.npy", mmap_mode="r"),
                          np.load(POSTURE_DIR / f"{stream_id}.npy"),
                          np.load(CNN_CURVES_DIR / f"{stream_id}.npy"),
                          json.loads((GBM_FEATURES_DIR / "names.json").read_text()))


def cached(stream_id: str) -> bool:
    return all((d / f"{stream_id}.npy").exists() for d in (POSTURE_DIR, GBM_FEATURES_DIR, CNN_CURVES_DIR))


def build(stream_id: str, cir: np.ndarray, stats: dict[str, np.ndarray]) -> None:
    """Cache the model inputs of one stream from its raw ``cir`` and its processed channels (which must exist)."""
    for d in (POSTURE_DIR, GBM_FEATURES_DIR, CNN_CURVES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    f = compute(cir, stats, np.load(PROCESSED_DIR / f"{stream_id}.npy", mmap_mode="r"))
    np.save(POSTURE_DIR / f"{stream_id}.npy", f.posture)
    np.save(GBM_FEATURES_DIR / f"{stream_id}.npy", f.gbm)
    np.save(CNN_CURVES_DIR / f"{stream_id}.npy", f.curves)
    (GBM_FEATURES_DIR / "names.json").write_text(json.dumps(f.names, indent=1))
