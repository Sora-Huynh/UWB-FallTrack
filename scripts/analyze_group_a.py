"""Feature group A on TRAIN only: does it separate falls (especially Chute04) from hard negatives?

    python scripts/analyze_group_a.py

Anchors are the layer-1 R4 out-of-fold candidates at a very low threshold (0.03), i.e. what layer 2
sees. Positives: candidates matching an evaluated fall (tIoU >= 0.1), by fall type. Negatives:
candidates touching no fall and no flagged fall (+-2 s), named by the frame group at their centre.

Features per candidate [a, b] (seconds):
- A1 posture: static range profile (raw amplitude, no background removal) 2-5 s after b vs 5-2 s
  before a; relative change averaged over radars, and 1 - correlation (shape change);
- A4 radar agreement: change of the radar that changed least, and min/max over radars;
- A2 stillness: energy after vs before, share of the 10 s after spent near the stream's quiet level;
- A3 shape: fullness (mean / peak energy), position of the peak, duration;
- base: peak layer-1 probability, ``diff_act_after_minus_before`` (already a layer-1 feature).

Output: ``experiments/posture/group_a_train.csv``. The validation streams are not read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from abc2027.evaluate import temporal_iou
from uwb_falltrack.analysis import GROUPS, frame_groups
from uwb_falltrack.io import RATE_HZ, list_streams, load_events, load_stream
from uwb_falltrack.postprocess import events_from_probs
from uwb_falltrack.features.posture import amplitude

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "experiments" / "gbm_features_v2"
OUT = ROOT / "experiments" / "posture" / "group_a_train.csv"
NAMES = json.loads((FEAT / "names.json").read_text())
R = RATE_HZ


def seg(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Frames [a, b) seconds along the time axis (axis 0 for 1-D, axis 1 for (3, T, F))."""
    n = x.shape[0] if x.ndim == 1 else x.shape[1]
    i, j = max(0, int(a * R)), min(n, int(b * R))
    j = max(j, i + 1)
    return x[i:j] if x.ndim == 1 else x[:, i:j]


def features(amp: np.ndarray, e: np.ndarray, p: np.ndarray, a: float, b: float) -> dict:
    f = {}
    pb = seg(amp, a - 5, a - 2).mean(axis=1)              # (3, 88)
    pa = seg(amp, b + 2, b + 5).mean(axis=1)
    d = np.linalg.norm(pa - pb, axis=1) / (np.linalg.norm(pb, axis=1) + 1e-12)
    f["A1_profile_change_mean"] = d.mean()
    f["A1_profile_decorr_mean"] = 1 - np.mean([np.corrcoef(pa[r], pb[r])[0, 1] for r in range(3)])
    f["A4_profile_change_min"] = d.min()
    f["A4_profile_change_minmax"] = d.min() / (d.max() + 1e-12)
    pre = np.median(seg(e, a - 6, a - 1))
    post = seg(e, b + 1, b + 11)
    quiet = np.quantile(e, 0.2)                            # quiet level of this stream (no labels used)
    f["A2_after_minus_before_10s"] = np.median(post) - pre
    f["A2_still_frac_10s"] = (post < quiet + 0.5).mean()
    lin = 10 ** (seg(e, a, b) - seg(e, a, b).max())
    f["A3_fullness"] = lin.mean()
    f["A3_rise_frac"] = np.argmax(lin) / len(lin)
    f["A3_duration_s"] = b - a
    f["base_peak_prob"] = seg(p, a, b).max()
    return f


def main() -> None:
    oof = dict(np.load(ROOT / "experiments" / "cv" / "R4" / "oof_probs.npz"))
    falls, flag = {}, {}
    for ev in load_events("train"):
        (flag if ev.flagged else falls).setdefault(ev.stream_id, []).append(ev)
    rows = []
    for sid in list_streams("train"):
        cir, _ = load_stream(sid)
        amp = amplitude(cir)
        del cir
        x = np.load(FEAT / f"{sid}.npy", mmap_mode="r")
        e = np.asarray(x[:, NAMES.index("diff_energy_area0.5s")])
        amb = np.asarray(x[:, NAMES.index("diff_act_after_minus_before")])
        g = frame_groups(sid)
        p = oof[sid]
        fs = falls.get(sid, [])
        for c in events_from_probs(p, 0.03, 0.5):
            a, b = c["t_start"], c["t_end"]
            best = max(fs, key=lambda f: temporal_iou(a, b, f.t_start, f.t_end), default=None)
            iou = temporal_iou(a, b, best.t_start, best.t_end) if best else 0.0
            near = any(a < f.t_end + 2 and b > f.t_start - 2 for f in fs + flag.get(sid, []))
            if iou >= 0.1:
                kind = best.fall_type
            elif not near:
                kind = "neg:" + GROUPS[g[min(int((a + b) / 2 * R), len(g) - 1)]]
            else:
                continue
            rows.append({"stream": sid, "kind": kind, "t_start": a, "t_end": b, **features(amp, e, p, a, b),
                         "base_act_after_minus_before": amb[min(int(b * R), len(amb) - 1)]})
        print(sid, len(rows), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
