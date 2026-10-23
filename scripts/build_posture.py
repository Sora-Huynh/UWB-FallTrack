"""Posture-change curves (group A1) for every stream, and the v3 LightGBM feature cache.

    python scripts/build_posture.py

- ``experiments/posture/<stream>.npy``: ``(T, 6)`` curves from ``uwb_falltrack.features.posture``.
- ``experiments/gbm_features_v3/<stream>.npy``: the v2 features plus the 6 curves and the maximum of
  the two ``change_mean`` curves over +-2 s (8 columns), names in ``names.json``.

Each stream is computed on its own; nothing is fitted, so validation streams can be included.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d

from uwb_falltrack.io import RATE_HZ, list_streams, load_stream
from uwb_falltrack.features.posture import amplitude, names, posture_curves

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "experiments" / "gbm_features_v2"
POS = ROOT / "experiments" / "posture"
V3 = ROOT / "experiments" / "gbm_features_v3"


def main() -> None:
    POS.mkdir(parents=True, exist_ok=True)
    V3.mkdir(parents=True, exist_ok=True)
    pnames = names()
    extra = [n for n in pnames if "change_mean" in n]
    v3_names = json.loads((V2 / "names.json").read_text()) + pnames + [f"{n}_max4s" for n in extra]
    (V3 / "names.json").write_text(json.dumps(v3_names, indent=1))
    for sid in list_streams("train") + list_streams("val"):
        path = POS / f"{sid}.npy"
        if not path.exists():
            cir, _ = load_stream(sid)
            np.save(path, posture_curves(amplitude(cir)))
            del cir
        p = np.load(path)
        mx = [maximum_filter1d(p[:, pnames.index(n)], size=4 * RATE_HZ + 1, mode="nearest") for n in extra]
        x = np.load(V2 / f"{sid}.npy", mmap_mode="r")
        assert len(x) == len(p), sid
        np.save(V3 / f"{sid}.npy", np.hstack([x, p, np.stack(mx, axis=1)]).astype(np.float32))
        print(sid, p.shape, flush=True)


if __name__ == "__main__":
    main()
