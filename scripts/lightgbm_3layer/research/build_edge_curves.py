"""Boundary curves (feature group B) for every stream: ``experiments/edge_curves/<stream>.npy``.

    python scripts/lightgbm_3layer/research/build_edge_curves.py

Each stream is computed on its own from its cached features (the normalisation statistics come
from train); nothing is fitted, so validation streams can be included.
"""
from __future__ import annotations


import numpy as np

from uwb_falltrack.config import EXPERIMENTS_DIR, PROCESSED_DIR
from uwb_falltrack.features import store
from uwb_falltrack.features.edge_curves import edge_curves
from uwb_falltrack.io import list_streams
from uwb_falltrack.preprocess import load_features

OUT = EXPERIMENTS_DIR / "edge_curves"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    col = store.gbm_names().index("diff_energy_area0.5s")
    for sid in list_streams("train") + list_streams("val"):
        e = store.gbm(sid)[:, col]
        diff = load_features(sid, PROCESSED_DIR)[:3]
        np.save(OUT / f"{sid}.npy", edge_curves(e, diff))
        print(sid, flush=True)


if __name__ == "__main__":
    main()
