"""Figures for the slides (Vietnamese labels).

    python slides/make_figures.py

Every illustration of data, features and layers uses the TRAINING streams only (out-of-fold
predictions where a model is shown). The results figures read the validation scores saved by
``scripts/val_seed_table.py``. Output: ``slides/figures/*.pdf``.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.ndimage import uniform_filter1d

from abc2027.evaluate import temporal_iou
from uwb_falltrack.analysis import GROUPS, frame_groups
from uwb_falltrack.features import store
from uwb_falltrack.io import RATE_HZ, list_streams, load_events, load_stream
from uwb_falltrack.postprocess import events_from_probs
from uwb_falltrack.preprocess import crop_range, iq_magnitude, pool_range

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT = ROOT / "slides" / "figures"
R = RATE_HZ
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
C_FALL, C_ADL, C_JOIN, C_FLAG, C_SEG, C_GREY = "#c0392b", "#7f8c8d", "#e67e22", "#8e44ad", "#f5b7b1", "#bdc3c7"
def energy(sid: str) -> np.ndarray:
    """log10 motion energy of the frame-difference channels (0.5 s area)."""
    return store.energy(sid)[0]


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def fig_stream():
    """One training stream: what happens over time and the motion energy."""
    sid, t0, t1 = "train_02", 0, 600
    g = frame_groups(sid)
    names = np.array(GROUPS)[g]
    e = energy(sid)
    t = np.arange(len(e)) / R
    m = (t >= t0) & (t < t1)
    cat = np.full(len(g), "sinh hoạt", dtype=object)
    cat[np.isin(names, ["pre_fall", "post_fall"])] = "đoạn té ngã (trước / sau cú ngã)"
    cat[np.char.startswith(names.astype(str), "join")] = "chỗ nối giữa 2 bản ghi"
    cat[names == "fall_flagged"] = "cú ngã bị gắn cờ"
    cat[names == "fall"] = "cú ngã"
    colors = {"sinh hoạt": "#d5dbdb", "đoạn té ngã (trước / sau cú ngã)": C_SEG, "chỗ nối giữa 2 bản ghi": C_JOIN,
              "cú ngã bị gắn cờ": C_FLAG, "cú ngã": C_FALL}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 3.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 0.7]})
    a1.plot(t[m], e[m], color="#2c3e50", lw=0.6)
    a1.set(ylabel="năng lượng\nchuyển động", yticks=[])
    for i, (k, c) in enumerate(colors.items()):
        mask = (cat == k) & m
        a2.fill_between(t, 0, 1, where=mask, color=c, step="mid", lw=0)
    a2.set(yticks=[], xlabel="thời gian (giây) — 10 phút đầu của train_02", xlim=(t0, t1))
    a2.legend(handles=[Patch(color=c, label=k) for k, c in colors.items()], ncol=5, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, -0.9), frameon=False)
    save(fig, "stream_timeline.pdf")


def fig_raw_vs_processed():
    """Raw amplitude vs the two cleaned channels around one training fall."""
    sid, t0, t1 = "train_02", 8, 26
    cir, _ = load_stream(sid)
    raw = pool_range(crop_range(iq_magnitude(cir[1:2, int(t0 * R):int(t1 * R)])))[0]
    proc = np.load(ROOT / "data" / "processed" / f"{sid}.npy", mmap_mode="r")
    stats = dict(np.load(ROOT / "data" / "processed" / "norm_stats.npz"))
    fall = next(e for e in load_events("train") if e.stream_id == sid and not e.flagged)
    panels = [("CIR thô (biên độ), radar 1", np.log(raw + 1e-7)),
              ("Hiệu frame (đã xử lý), radar 1", (np.asarray(proc[1, int(t0 * R):int(t1 * R)]) - stats["mean"][1]) / stats["std"][1]),
              ("EMA τ = 1 s (đã xử lý), radar 1", (np.asarray(proc[4, int(t0 * R):int(t1 * R)]) - stats["mean"][4]) / stats["std"][4])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    for ax, (title, x) in zip(axes, panels):
        lo, hi = np.percentile(x, [2, 99.5])
        ax.imshow(x.T, aspect="auto", origin="lower", cmap="magma", vmin=lo, vmax=hi, extent=[t0, t1, 0, 88])
        ax.axvline(fall.t_start, color="cyan", lw=1.2, ls="--"); ax.axvline(fall.t_end, color="cyan", lw=1.2, ls="--")
        ax.set(title=title, xlabel="thời gian (s)")
    axes[0].set_ylabel("khoảng cách (range bin)")
    axes[1].text(fall.t_end + 0.3, 80, "cú ngã", color="cyan", fontsize=10)
    save(fig, "raw_vs_processed.pdf")


def fig_position():
    """Position shortcut, numbers of the team's step-04 analysis (train only, held-out-stream AUC)."""
    rows = [("Cú ngã vs sinh hoạt\nchỉ biết NĂNG LƯỢNG", 0.948, "#5dade2"),
            ("Cú ngã vs sinh hoạt\nchỉ biết VỊ TRÍ (3 số)", 0.937, C_FALL),
            ("TRƯỚC khi ngã vs sinh hoạt\nchỉ biết VỊ TRÍ", 0.855, C_FALL)]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    for i, (lab, v, c) in enumerate(rows):
        ax.barh(i, v - 0.5, left=0.5, color=c)
        ax.text(v + 0.005, i, f"{v:.2f}", va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set(xlim=(0.5, 1.0), xlabel="AUC (0.5 = đoán bừa, 1 = tách hoàn toàn)")
    save(fig, "position_shortcut.pdf")


def fig_imbalance():
    from uwb_falltrack.models.gbm_cv import Sampling, TrainStream, sample_weights, training_rows
    from uwb_falltrack.windows import load_stream_data
    train = [load_stream_data(s, with_groups=True) for s in list_streams("train")]
    samp = Sampling(exclude_near_flagged=True, hard_share=0.35)
    rows = [training_rows(TrainStream(s.stream_id, np.empty((0, 0)), s.labels, s.groups), samp) for s in train]
    kind = np.concatenate([r[2] for r in rows]); y = np.concatenate([r[1] for r in rows])
    w = sample_weights(y, kind, samp)
    share_rows = [100 * (kind == k).mean() for k in (2, 1, 0)]
    share_w = [100 * w[kind == k].sum() / w.sum() for k in (2, 1, 0)]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    labels = ["số dòng", "sức nặng khi học"]
    left = np.zeros(2)
    for vals, name, c in zip(zip(share_rows, share_w), ["frame ngã", "frame khó", "frame thường"], [C_FALL, C_JOIN, C_GREY]):
        ax.barh(labels, vals, left=left, color=c, label=name)
        for i, v in enumerate(vals):
            if v > 4:
                ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", color="white" if c != C_GREY else "black", fontsize=11)
        left += np.array(vals)
    ax.set(xlim=(0, 100), xticks=[])
    ax.spines["bottom"].set_visible(False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.05), frameon=False)
    ax.invert_yaxis()
    save(fig, "weights.pdf")


def fig_features_example():
    """Before / during / after around one training fall, with the posture curve."""
    best = None
    for e in load_events("train"):
        if e.flagged or e.fall_type != "Chute01":
            continue
        p = store.posture(e.stream_id)[:, 0]
        v = p[int((e.t_start + e.t_end) / 2 * R)]
        if best is None or v > best[0]:
            best = (v, e)
    e = best[1]
    t0, t1 = e.t_start - 9, e.t_end + 9
    en = energy(e.stream_id); post = store.posture(e.stream_id)[:, 0]
    t = np.arange(len(en)) / R; m = (t >= t0) & (t <= t1)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.5, 3.6), sharex=True)
    a1.plot(t[m], en[m], color="#2c3e50", lw=1)
    for a in (a1, a2):
        a.axvspan(e.t_start, e.t_end, color=C_FALL, alpha=0.25)
    c = (e.t_start + e.t_end) / 2
    a1.axvspan(c - 4, c - 2, color="#3498db", alpha=0.15); a1.axvspan(c + 2, c + 4, color="#27ae60", alpha=0.15)
    y = a1.get_ylim()[1]
    a1.text(c - 3, y, "trước", ha="center", va="top", color="#2471a3"); a1.text(c + 3, y, "sau", ha="center", va="top", color="#1e8449")
    a1.text(c, y, "trong", ha="center", va="top", color=C_FALL)
    a1.set(ylabel="năng lượng", yticks=[])
    a2.plot(t[m], post[m], color=C_JOIN, lw=1.5)
    a2.set(ylabel="thay đổi\ntư thế", yticks=[], xlabel="thời gian (s)")
    save(fig, "features_example.pdf")


def fig_layer1():
    """Out-of-fold layer-1 probability on a training stretch: low cut 0.2 vs a high threshold."""
    oof = dict(np.load(EXP / "cv" / "R8" / "oof_probs.npz"))
    ev = load_events("train")
    best = None
    for sid in list_streams("train"):
        fs = [x for x in ev if x.stream_id == sid and not x.flagged]
        for c in events_from_probs(oof[sid], 0.2, 0.5):
            if 0.3 < c["score"] < 0.75 and not any(c["t_start"] < f.t_end + 3 and c["t_end"] > f.t_start - 3 for f in fs):
                near = [f for f in fs if 8 < abs((f.t_start + f.t_end) / 2 - c["t_start"]) < 25]
                if near and best is None:
                    best = (sid, c, near[0])
    sid, c, f = best
    t0 = min(c["t_start"], f.t_start) - 6; t1 = max(c["t_end"], f.t_end) + 6
    p = uniform_filter1d(oof[sid].astype(float), 25); t = np.arange(len(p)) / R; m = (t >= t0) & (t <= t1)
    fig, ax = plt.subplots(figsize=(8.5, 2.9))
    ax.axvspan(f.t_start, f.t_end, color=C_FALL, alpha=0.25, label="cú ngã thật")
    ax.plot(t[m], p[m], color="#2c3e50", lw=1.4, label="xác suất ngã (LightGBM)")
    ax.axhline(0.2, color="#27ae60", ls="--", lw=1.2); ax.text(t1, 0.22, "ngưỡng 0.2", color="#27ae60", ha="right")
    ax.axhline(0.85, color="#7f8c8d", ls=":", lw=1.2); ax.text(t1, 0.87, "ngưỡng cao", color="#7f8c8d", ha="right")
    for k in events_from_probs(oof[sid], 0.2, 0.5):
        if k["t_end"] > t0 and k["t_start"] < t1:
            ax.hlines(1.08, k["t_start"], k["t_end"], color="#27ae60", lw=6)
    ax.text(t0 + 0.2, 1.12, "khoảng cắt ra (ngưỡng 0.2)", color="#27ae60", fontsize=9)
    ax.set(ylim=(0, 1.2), xlim=(t0, t1), xlabel="thời gian (s)", ylabel="xác suất")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.9), fontsize=9, frameon=False)
    save(fig, "layer1_example.pdf")


def fig_layer3():
    """Before / after the boundary layer on a training fall (out-of-fold)."""
    ev = json.loads((EXP / "layer2_R8_posture_scoremean" / "train_cv_events.json").read_text())
    before, after = ev["layer 1 (0.2) + layer 2"], ev["layer 1 + 2 + 3"]
    oof = dict(np.load(EXP / "cv" / "R8" / "oof_probs.npz"))
    best = None
    for f in load_events("train"):
        if f.flagged:
            continue
        ib = [temporal_iou(x["t_start"], x["t_end"], f.t_start, f.t_end) for x in before.get(f.stream_id, [])]
        ia = [temporal_iou(x["t_start"], x["t_end"], f.t_start, f.t_end) for x in after.get(f.stream_id, [])]
        if ib and ia and max(ib) < 0.5 and max(ia) > 0.75:
            gain = max(ia) - max(ib)
            if best is None or gain > best[0]:
                best = (gain, f, before[f.stream_id][int(np.argmax(ib))], after[f.stream_id][int(np.argmax(ia))], max(ib), max(ia))
    _, f, b, a, ib, ia = best
    t0, t1 = min(b["t_start"], f.t_start) - 3, max(b["t_end"], f.t_end) + 3
    p = uniform_filter1d(oof[f.stream_id].astype(float), 25); en = energy(f.stream_id)
    t = np.arange(len(p)) / R; m = (t >= t0) & (t <= t1)
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    ax.plot(t[m], p[m], color="#2c3e50", lw=1.2, label="xác suất LightGBM")
    e = en[m]; ax.plot(t[m], (e - e.min()) / (e.max() - e.min()), color=C_JOIN, lw=1, label="năng lượng")
    for y, (s, en_), col, txt in ((1.10, (f.t_start, f.t_end), C_FALL, "nhãn thật"),
                                  (1.25, (b["t_start"], b["t_end"]), "#7f8c8d", f"trước lớp 3: tIoU {ib:.2f}"),
                                  (1.40, (a["t_start"], a["t_end"]), "#2980b9", f"sau lớp 3: tIoU {ia:.2f}")):
        ax.hlines(y, s, en_, color=col, lw=7)
        ax.text(t1, y, txt, color=col, va="center", ha="right", fontsize=10)
    ax.set(ylim=(0, 1.5), xlim=(t0, t1), xlabel="thời gian (s)", yticks=[])
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    save(fig, "layer3_example.pdf")


def fig_results():
    D = pd.read_csv(EXP / "val_seed_table.csv")
    cols = ["F1@0.1", "F1@0.3", "F1@0.5", "F1@0.7", "F1 TB"]
    short = {"R4 (LightGBM một lớp, mốc)": "LightGBM\n(chưa tư thế)", "R8 (LightGBM một lớp)": "LightGBM\n+ tư thế",
             "R8 + lớp biên (dự phòng)": "LightGBM\n+ hồi quy biên", "3 lớp: R8 → CNN (điểm TB) → lớp biên (CHÍNH)": "3 lớp\n(mô hình cuối)"}
    g = D.groupby("mô hình", sort=False)[cols]
    mean, std = g.mean(), g.std(ddof=1)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = np.arange(len(cols)); n = len(mean) + 1; wdt = 0.8 / n
    base = {"F1@0.1": 0.358, "F1@0.3": 0.338, "F1@0.5": 0.249, "F1 TB": 0.315}
    ax.bar([i - 0.4 + wdt / 2 for i, c in enumerate(cols) if c in base], [base[c] for c in cols if c in base], wdt,
           color="#d5dbdb", label="baseline BTC (EMA)")
    palette = ["#95a5a6", "#5dade2", "#f5b041", C_FALL]
    for k, (name, row) in enumerate(mean.iterrows()):
        pos = x - 0.4 + wdt * (k + 1.5)
        ax.bar(pos, row.values, wdt, yerr=std.loc[name].values, color=palette[k], label=short[name].replace("\n", " "), capsize=2)
    ax.set_xticks(x, ["tIoU 0.1", "tIoU 0.3", "tIoU 0.5", "tIoU 0.7", "F1 TB\n(xếp hạng)"])
    ax.set(ylim=(0, 1.05), ylabel="F1 trên val")
    ax.legend(ncol=5, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 1.16), frameon=False)
    save(fig, "results_val.pdf")


def fig_funnel():
    types = ["Chute01", "Chute02", "Chute03", "Chute04"]
    total = [14, 19, 20, 14]; l1 = [14, 19, 20, 11]; l2 = [14, 19, 20, 9]; l3 = [12, 19, 20, 7]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(4); w = 0.2
    for k, (vals, lab, c) in enumerate(((total, "tổng số cú ngã", C_GREY), (l1, "lớp 1 chạm vào", "#5dade2"),
                                        (l2, "lớp 2 giữ lại", "#f5b041"), (l3, "đạt tIoU 0.3 sau lớp 3", C_FALL))):
        ax.bar(x + (k - 1.5) * w, vals, w, color=c, label=lab)
    ax.set_xticks(x, types)
    ax.set(ylabel="số cú ngã (val)")
    ax.legend(fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.25), frameon=False)
    save(fig, "funnel_val.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_stream, fig_raw_vs_processed, fig_position, fig_imbalance, fig_features_example, fig_layer1, fig_layer3,
              fig_results, fig_funnel):
        f()
