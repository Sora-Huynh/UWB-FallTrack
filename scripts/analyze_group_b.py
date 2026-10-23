"""Feature group B on TRAIN only: which curve marks the true fall edges best?

    python scripts/analyze_group_b.py

For every evaluated training fall, each curve proposes a start (or end) inside +-2 s of the true
edge, with a simple rule (below); the error proposal - truth is collected. The +-2 s window is
centred on the TRUE edge, so absolute errors are optimistic; the point is to compare curves with each
other and with what layer 3 already uses (layer-1 probability, energy).

Start rules: prob = first frame with smoothed R8 out-of-fold probability >= 0.5; energy = first frame
above the middle of the energy range in the window; onset_z = first frame of its maximum; slope =
largest rise; centroid_speed = fastest centroid motion.
End rules: prob = last frame >= 0.5; energy = last frame above the middle; offset_z = last frame of
its maximum; slope = steepest fall; above_quiet = first frame after the energy peak within 1 (log10)
of the quiet level.

Output: ``experiments/edge_curves/group_b_train.csv``. The validation streams are not read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from uwb_falltrack.features.edge_curves import NAMES
from uwb_falltrack.io import RATE_HZ, load_events

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
R = RATE_HZ
W = 2 * R


def first(mask: np.ndarray) -> float:
    i = np.flatnonzero(mask)
    return i[0] if len(i) else np.nan


def last(mask: np.ndarray) -> float:
    i = np.flatnonzero(mask)
    return i[-1] if len(i) else np.nan


def main() -> None:
    oof = dict(np.load(EXP / "cv" / "R8" / "oof_probs.npz"))
    names = json.loads((EXP / "gbm_features_v2" / "names.json").read_text())
    col = names.index("diff_energy_area0.5s")
    rows = []
    cache = {}
    for ev in load_events("train"):
        if ev.flagged:
            continue
        sid = ev.stream_id
        if sid not in cache:
            cache[sid] = (uniform_filter1d(oof[sid].astype(float), 25), np.load(EXP / "gbm_features_v2" / f"{sid}.npy", mmap_mode="r")[:, col],
                          np.load(EXP / "edge_curves" / f"{sid}.npy"))
        p, e, c = cache[sid]
        cur = {k: c[:, i] for i, k in enumerate(NAMES)}
        for edge, t in (("start", ev.t_start), ("end", ev.t_end)):
            a = int(t * R) - W
            if a < 0 or a + 2 * W >= len(p):
                continue
            sl = slice(a, a + 2 * W)
            pw, ew = p[sl], np.asarray(e[sl])
            mid = (ew.min() + ew.max()) / 2
            if edge == "start":
                guess = {"prob (lớp 1)": first(pw >= 0.5), "energy (đã có)": first(ew >= mid),
                         "onset_z": first(cur["onset_z"][sl] >= cur["onset_z"][sl].max() - 1e-6),
                         "slope": np.argmax(cur["slope"][sl]), "centroid_speed": np.argmax(cur["centroid_speed"][sl])}
            else:
                pk = int(np.argmax(ew))
                q = cur["above_quiet"][sl]
                guess = {"prob (lớp 1)": last(pw >= 0.5), "energy (đã có)": last(ew >= mid),
                         "offset_z": last(cur["offset_z"][sl] >= cur["offset_z"][sl].max() - 1e-6),
                         "slope": np.argmin(cur["slope"][sl]),
                         "above_quiet": pk + first(q[pk:] < 1.0) if not np.isnan(first(q[pk:] < 1.0)) else np.nan}
            for k, g in guess.items():
                rows.append({"stream": sid, "fall_type": ev.fall_type, "edge": edge, "curve": k,
                             "error_s": (g - W) / R if not np.isnan(g) else np.nan})
    D = pd.DataFrame(rows)
    D.to_csv(EXP / "edge_curves" / "group_b_train.csv", index=False)
    D["abs"] = D.error_s.abs()
    D["c04"] = np.where(D.fall_type == "Chute04", "Chute04", "Chute01-03")
    tab = D.groupby(["edge", "curve", "c04"]).agg(median_abs_s=("abs", "median"), within_0_3s=("abs", lambda x: (x <= 0.3).mean()),
                                                  median_signed_s=("error_s", "median"), found=("error_s", lambda x: x.notna().mean()))
    print(tab.round(2).unstack("c04").to_string())


if __name__ == "__main__":
    main()
