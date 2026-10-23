"""Boundary curves (feature group B) for every stream: ``experiments/edge_curves/<stream>.npy``.

    python scripts/build_edge_curves.py

Each stream is computed on its own from its cached features (the normalisation statistics come
from train); nothing is fitted, so validation streams can be included.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from uwb_falltrack.features.edge_curves import edge_curves
from uwb_falltrack.io import list_streams
from uwb_falltrack.preprocess import load_features

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "experiments" / "gbm_features_v2"
OUT = ROOT / "experiments" / "edge_curves"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    col = json.loads((V2 / "names.json").read_text()).index("diff_energy_area0.5s")
    for sid in list_streams("train") + list_streams("val"):
        e = np.load(V2 / f"{sid}.npy", mmap_mode="r")[:, col]
        diff = load_features(sid, ROOT / "data" / "processed")[:3]
        np.save(OUT / f"{sid}.npy", edge_curves(e, diff))
        print(sid, flush=True)


if __name__ == "__main__":
    main()
