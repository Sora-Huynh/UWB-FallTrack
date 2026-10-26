"""Feature caches of every stream (train, val, test), written by ``scripts/lightgbm_3layer/run_preprocessing.py``
(``C`` = ``uwb_falltrack.model_configs.lightgbm_3layer``).

    config.PROCESSED_DIR   <stream>.npy (6, T, 88) log amplitudes, norm_stats.npz (TRAIN only), params.json
    C.POSTURE_DIR          <stream>.npy (T, 6) posture-change curves from the raw amplitude
    C.GBM_FEATURES_DIR     <stream>.npy (T, 142) LightGBM features v3, names.json
    C.CNN_CURVES_DIR       <stream>.npy (20, T) layer-2 input curves

Every stream is computed on its own; only the normalisation statistics are fitted, on train.
"""
from __future__ import annotations

import json

import numpy as np

from uwb_falltrack.config import PROCESSED_DIR
from uwb_falltrack.model_configs.lightgbm_3layer import CNN_CURVES_DIR, GBM_FEATURES_DIR, POSTURE_DIR
from uwb_falltrack.features.gbm_features import stream_features
from uwb_falltrack.features.posture import amplitude, names as posture_names, posture_curves
from uwb_falltrack.models.layer2_cnn import stream_curves

ENERGY_COLUMNS = ("diff_energy_area0.5s", "ema_energy_area0.5s")   # motion energy used by layers 2 and 3


def gbm_names(version: str = "v3") -> list[str]:
    """Column names of the LightGBM features; ``v2`` is the first part of ``v3``."""
    names = json.loads((GBM_FEATURES_DIR / "names.json").read_text())
    return names[:n_v2(names)] if version == "v2" else names


def n_v2(names: list[str]) -> int:
    return len(names) - len(posture_names()) - sum("change_mean" in n for n in posture_names())


def gbm(stream_id: str, version: str = "v3") -> np.ndarray:
    """``(T, F)`` LightGBM features (memory-mapped)."""
    x = np.load(GBM_FEATURES_DIR / f"{stream_id}.npy", mmap_mode="r")
    return x[:, :n_v2(gbm_names())] if version == "v2" else x


def energy(stream_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Motion energy of the frame-difference and EMA channels (log10, 0.5 s area)."""
    names = gbm_names()
    x = gbm(stream_id)
    return tuple(np.asarray(x[:, names.index(c)]) for c in ENERGY_COLUMNS)


def posture(stream_id: str) -> np.ndarray:
    return np.load(POSTURE_DIR / f"{stream_id}.npy")


def cnn_curves(stream_id: str, with_posture: bool) -> np.ndarray:
    """Layer-2 input curves ``(20, T)``, plus the 6 posture curves when ``with_posture``."""
    c = np.load(CNN_CURVES_DIR / f"{stream_id}.npy")
    return np.vstack([c, posture(stream_id).T]) if with_posture else c


def build(stream_id: str, cir: np.ndarray, stats: dict[str, np.ndarray], overwrite: bool = False) -> None:
    """Posture curves, LightGBM features and layer-2 curves of one stream from its raw ``cir`` and
    its processed cache (which must exist)."""
    for d in (POSTURE_DIR, GBM_FEATURES_DIR, CNN_CURVES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    paths = [d / f"{stream_id}.npy" for d in (POSTURE_DIR, GBM_FEATURES_DIR, CNN_CURVES_DIR)]
    if all(p.exists() for p in paths) and not overwrite:
        return
    raw = np.load(PROCESSED_DIR / f"{stream_id}.npy", mmap_mode="r")
    p = posture_curves(amplitude(cir))
    X, names = stream_features(raw, stats, "v3", posture=p)
    assert len(X) == len(p), stream_id
    np.save(paths[0], p)
    np.save(paths[1], X)
    (GBM_FEATURES_DIR / "names.json").write_text(json.dumps(names, indent=1))
    e = [X[:, names.index(c)] for c in ENERGY_COLUMNS]
    np.save(paths[2], stream_curves(raw, stats, *e))
