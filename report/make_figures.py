"""Figures for the preprocessing section of the report, in English and Vietnamese.

    python report/make_figures.py

Writes report/figures/{en,vi}/*.pdf. Uses train streams only (train_02, train_04 and all 13 for the AUC);
validation streams are kept for the final evaluation.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d

import pickle
import sys

from sklearn.metrics import roc_auc_score

from uwb_falltrack.config import PROCESSED_DIR
from uwb_falltrack.io import DATA_ROOT, RATE_HZ, frame_labels, list_streams, load_events, load_stream
from uwb_falltrack.preprocess import (
    LOG_EPS, RANGE_KEEP, crop_range, fill_repeated_frames, find_repeated_frames, frame_difference,
    iq_magnitude, load_features, remove_background_ema,
)

OUT = Path(__file__).resolve().parent / "figures"
PROCESSED = PROCESSED_DIR
N = 184
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "legend.fontsize": 6.5, "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight"})

T = {
    "en": dict(
        n_equal="values equal to the previous frame (of 368)", pairs="frame pairs (log scale)",
        hist_title="(a) Two separate groups:\nreal frames 0–3, copies 368",
        spacing="frames between two repeated frames", count="count",
        spacing_title="(b) Spacing between repeats\n(radar 0)",
        radar="radar", frame_from="frame (from fall onset)",
        raster_title="(c) Repeated frames (black),\nfirst 2 s of a fall",
        before="before interpolation", after="after interpolation", filled_pt="interpolated frame",
        bin_title="(a) Radar 1, bin {b}: held values form steps",
        e_before="(b) Frame-difference energy before interpolation — {z:.0%} of frames are 0",
        e_after="(c) After interpolation — {z:.0%} of frames are 0",
        t="t (s)", energy="Σ diff²",
        step_title="Response to a step in the background at t = 0",
        resid="residual", ema_lab="EMA residual, τ = {tau} s", diff_lab="frame difference",
        bg_title="{name}, radar 1", bin_ax="value index",
        energy_title="Energy over 3 radars, 0.5 s smoothing, each curve scaled to its maximum",
        join="join between recordings", fall="annotated fall",
        prof_title="(a) Motion per position, radar 2: both halves match",
        prof_a="values 0–183", prof_b="values 184–367", pos="position k in each half", mean_abs="mean |diff|",
        asym_title="(b) Rotation direction is strongest at offset 184",
        offset="offset d (pair k with k + 184 + d)", asym="mean |A|", other_radar="control: other radar",
        dir_title="(c) Rotation follows the movement direction (radar 2, r = {r:+.2f})",
        vel="range velocity (bins/s, negative = approaching)", rot="phase rotation (rad/frame)",
        traj_title="(d) Tip of z = I + jQ during a movement",
        crop_title="Mean motion amplitude per range bin (train_02): dropped edge bins shaded",
        rbin="range bin", amp="mean |z| of frame difference", dropped="dropped",
        amp_hist="(a) Amplitude |z|: spans many orders of magnitude", amp_x="amplitude (log axis)",
        frac="fraction of values", norm_hist="(b) After log and normalisation (train_02, 6 channels)",
        norm_x="normalised value", density="density",
        corr_title="Correlation over time, radar 0 of train_02 (166 positions)",
        corr_x="Pearson correlation at the same time", corr_y="number of positions",
        corr_iq="(k, k + 184): assumed I/Q pair", corr_nb="(k, k + 1): neighbouring positions",
        auc_title="Frame-level AUC per stream (0.5 s smoothing)", auc_y="AUC",
        auc_ema1="EMA residual, τ = 1 s", auc_ema3="EMA residual, τ = 3 s (organisers)",
        auc_diff="frame difference + interpolation",
        rs_rate="(a) Share of copied frames\nper stream and radar", rs_rate_y="copied frames",
        rs_long="(b) Frames in runs of ≥ 5 copies (bars)\nand longest run (dots)",
        rs_long_y="frames in runs ≥ 5", rs_longest_y="longest run (frames)",
        rs_hist="(c) Length of runs of copies\n(13 streams × 3 radars)", rs_hist_x="run length (frames)",
        rs_hist_y="number of runs (log)", rs_chosen="chosen for detailed checks", rs_mean="mean",
    ),
    "vi": dict(
        n_equal="số giá trị trùng với frame trước (trên 368)", pairs="số cặp frame (thang log)",
        hist_title="(a) Hai nhóm tách hẳn:\nframe thật 0–3, bản sao 368",
        spacing="số frame giữa hai frame lặp", count="số lần",
        spacing_title="(b) Khoảng cách giữa các frame lặp\n(radar 0)",
        radar="radar", frame_from="frame (tính từ lúc bắt đầu ngã)",
        raster_title="(c) Frame lặp (ô đen),\n2 giây đầu một cú ngã",
        before="trước nội suy", after="sau nội suy", filled_pt="frame được nội suy",
        bin_title="(a) Radar 1, bin {b}: giá trị bị giữ tạo thành bậc thang",
        e_before="(b) Năng lượng hiệu frame trước nội suy — {z:.0%} frame bằng 0",
        e_after="(c) Sau nội suy — {z:.0%} frame bằng 0",
        t="t (giây)", energy="Σ diff²",
        step_title="Đáp ứng khi nền nhảy bậc tại t = 0",
        resid="phần dư", ema_lab="phần dư EMA, τ = {tau} s", diff_lab="hiệu frame",
        bg_title="{name}, radar 1", bin_ax="chỉ số giá trị",
        energy_title="Năng lượng 3 radar, làm mượt 0.5 giây, mỗi đường chia cho max của nó",
        join="chỗ nối hai bản ghi", fall="cú ngã được gán nhãn",
        prof_title="(a) Chuyển động theo vị trí, radar 2: hai nửa trùng nhau",
        prof_a="giá trị 0–183", prof_b="giá trị 184–367", pos="vị trí k trong mỗi nửa", mean_abs="trung bình |diff|",
        asym_title="(b) Chiều quay rõ nhất tại độ lệch 184",
        offset="độ lệch d (ghép k với k + 184 + d)", asym="trung bình |A|", other_radar="đối chứng: radar khác",
        dir_title="(c) Chiều quay khớp chiều di chuyển (radar 2, r = {r:+.2f})",
        vel="vận tốc theo khoảng cách (bin/s, âm = lại gần)", rot="góc quay pha (rad/frame)",
        traj_title="(d) Đầu mút của z = I + jQ khi có chuyển động",
        crop_title="Biên độ chuyển động trung bình theo range bin (train_02): vùng tô là bin bị bỏ",
        rbin="range bin", amp="trung bình |z| của hiệu frame", dropped="bị bỏ",
        amp_hist="(a) Biên độ |z| trải dài nhiều bậc độ lớn", amp_x="biên độ (trục log)",
        frac="tỉ lệ giá trị", norm_hist="(b) Sau log và chuẩn hoá (train_02, 6 kênh)",
        norm_x="giá trị đã chuẩn hoá", density="mật độ",
        corr_title="Tương quan theo thời gian, radar 0 của train_02 (166 vị trí)",
        corr_x="hệ số tương quan Pearson tại cùng thời điểm", corr_y="số vị trí",
        corr_iq="(k, k + 184): cặp I/Q giả định", corr_nb="(k, k + 1): hai vị trí cạnh nhau",
        auc_title="AUC theo frame của từng luồng (làm mượt 0.5 giây)", auc_y="AUC",
        auc_ema1="phần dư EMA, τ = 1 s", auc_ema3="phần dư EMA, τ = 3 s (ban tổ chức)",
        auc_diff="hiệu frame + nội suy",
        rs_rate="(a) Tỉ lệ frame lặp\ntheo luồng và radar", rs_rate_y="tỉ lệ frame lặp",
        rs_long="(b) Frame trong chuỗi lặp ≥ 5 (cột)\nvà chuỗi lặp dài nhất (chấm)",
        rs_long_y="frame trong chuỗi ≥ 5", rs_longest_y="chuỗi dài nhất (frame)",
        rs_hist="(c) Độ dài chuỗi lặp\n(13 luồng × 3 radar)", rs_hist_x="độ dài chuỗi (frame)",
        rs_hist_y="số chuỗi (log)", rs_chosen="được chọn để kiểm chứng chi tiết", rs_mean="trung bình",
    ),
}


def asymmetry(z: np.ndarray) -> float:
    spec = np.abs(np.fft.fft(z * np.hanning(len(z)))) ** 2
    n = len(z)
    pos, neg = spec[1:n // 2].sum(), spec[n // 2 + 1:].sum()
    return (pos - neg) / (pos + neg)


def compute() -> dict:
    d: dict = {}
    # ---- train_02: repeated frames, interpolation, I/Q profile, direction test, range profile
    cir, t = load_stream("train_02")
    rep = find_repeated_frames(cir)
    d["n_equal"] = (cir[:, 1:] == cir[:, :-1]).sum(axis=2).ravel()
    d["spacing"] = np.diff(np.flatnonzero(rep[0]))
    ev = [e for e in load_events("train") if e.stream_id == "train_02" and not e.flagged][0]
    f0, f1 = int(ev.t_start * RATE_HZ), int(ev.t_end * RATE_HZ)
    d["raster"] = rep[:, f0:f0 + 100]
    filled = fill_repeated_frames(cir).astype(np.float64)
    diff_f = frame_difference(filled).astype(np.float64)
    diff_r = frame_difference(cir).astype(np.float64)
    b = int(np.argmax(np.abs(diff_f[1, f0:f1]).sum(axis=0)))
    a0 = f0 + int(np.argmax([rep[1, s:s + 30].sum() for s in range(f0, f1 - 30)]))   # 0.6 s window with the most copied frames
    d["bin"] = dict(b=b, t=t[a0:a0 + 30], raw=cir[1, a0:a0 + 30, b], fill=filled[1, a0:a0 + 30, b],
                    held=rep[1, a0:a0 + 30])
    s0, s1 = int((ev.t_start - 3) * RATE_HZ), int((ev.t_end + 3) * RATE_HZ)
    d["energy"] = dict(t=t[s0:s1], before=(diff_r[1, s0:s1] ** 2).sum(-1), after=(diff_f[1, s0:s1] ** 2).sum(-1),
                       fall=(ev.t_start, ev.t_end))
    d["profile"] = (np.abs(diff_f[2, :, :N]).mean(0), np.abs(diff_f[2, :, N:]).mean(0))
    d["corr"] = ([np.corrcoef(diff_f[0, :, k], diff_f[0, :, N + k])[0, 1] for k in range(4, 170)],
                 [np.corrcoef(diff_f[0, :, k], diff_f[0, :, k + 1])[0, 1] for k in range(4, 170)])
    z_amp = iq_magnitude(diff_f)
    d["range_profile"] = z_amp.mean(axis=1)                                   # (3, 184)
    d["amp_values"] = z_amp[:, ::10].ravel()

    I_, Q_ = filled[2, :, :N], filled[2, :, N:]
    z = I_ + 1j * Q_
    W = RATE_HZ
    n_win = (z.shape[0] - 1) // W
    dz = np.diff(z, axis=0)[:n_win * W].reshape(n_win, W, N)
    E = (np.abs(dz) ** 2).sum(1)
    centroid = (E * np.arange(N)).sum(1) / E.sum(1)
    vel = np.r_[np.nan, (centroid[2:] - centroid[:-2]) / 2, np.nan]
    zw = z[:n_win * W].reshape(n_win, W, N)
    zw = zw - zw.mean(1, keepdims=True)
    rot = np.angle((np.conj(zw[:, :-1]) * zw[:, 1:]).sum((1, 2)))
    ok = (E.sum(1) > np.percentile(E.sum(1), 80)) & np.isfinite(vel)
    d["direction"] = dict(vel=vel[ok], rot=rot[ok], r=np.corrcoef(vel[ok], rot[ok])[0, 1])
    del cir, filled, diff_f, diff_r, z_amp, z, I_, Q_

    # ---- train_02: background removal around the first evaluated fall (after interpolation)
    cir, t = load_stream("train_02")
    ev = [e for e in load_events("train") if e.stream_id == "train_02" and not e.flagged][0]
    s, e = int((ev.t_start - 8) * RATE_HZ), int((ev.t_end + 8) * RATE_HZ)
    filled = fill_repeated_frames(cir)
    variants = {"diff": frame_difference(filled), "EMA τ = 1 s": remove_background_ema(filled, 1.0),
                "EMA τ = 3 s": remove_background_ema(filled, 3.0)}
    comp = list(csv.DictReader(open(DATA_ROOT / "streams_composition.csv", encoding="utf-8")))
    joins = sorted({float(r["t_start"]) + 0.1 for r in comp if r["stream_id"] == "train_02"} - {0.1})
    d["bg"] = dict(t=t[s:e], fall=(ev.t_start, ev.t_end),
                   joins=[j for j in joins if t[s] <= j <= t[e - 1]],
                   img={k: v[1, s:e].T for k, v in variants.items()},
                   energy={k: uniform_filter1d((v[:, s:e].astype(np.float64) ** 2).sum(axis=(0, 2)), 25)
                           for k, v in variants.items()})
    del cir, filled, variants

    # ---- train_02, train_04: Doppler asymmetry vs pairing offset (same procedure as notebook 03)
    W, offsets = 64, list(range(-6, 7))
    A = {k: [] for k in offsets}
    A_other, best = [], None
    for sid in ["train_02", "train_04"]:
        cir, _ = load_stream(sid)
        x = frame_difference(fill_repeated_frames(cir)).astype(np.float64)
        moving = [r for r in comp if r["stream_id"] == sid
                  and (r["kind"] == "fall" or r["label"] in ("Marcher", "Faire_menage"))]
        for seg in moving:
            g0, g1 = int(float(seg["t_start"]) * RATE_HZ), int(float(seg["t_end"]) * RATE_HZ)
            for st in range(g0, g1 - W, W):
                for R in range(3):
                    w = x[R, st:st + W]
                    strength = np.hypot(w[:, :N], w[:, N:]).mean(axis=0)
                    strength[:8] = 0
                    strength[170:] = 0
                    k = int(np.argmax(strength))
                    for o in offsets:
                        A[o].append(abs(asymmetry(w[:, k] + 1j * w[:, N + k + o])))
                    A_other.append(abs(asymmetry(w[:, k] + 1j * x[(R + 1) % 3, st:st + W, k])))
                    if best is None or A[0][-1] > best[0]:
                        best = (A[0][-1], w[:, k].copy(), w[:, N + k].copy())
        del cir, x
    d["asym"] = dict(offsets=offsets, means=[np.mean(A[o]) for o in offsets], other=np.mean(A_other))
    d["traj"] = (best[1], best[2])

    # ---- cached, normalised features
    d["norm"] = load_features("train_02", PROCESSED)

    # ---- smoothed frame-level AUC per stream, 13 train streams (same rules as the AUC table)
    d["auc_streams"] = auc_per_stream()
    d["repeat_stats"] = repeat_stats()
    return d


def auc_per_stream() -> dict:
    methods = {"ema1": lambda x, f: remove_background_ema(x, 1.0),
               "ema3": lambda x, f: remove_background_ema(x, 3.0),
               "diff": lambda x, f: frame_difference(f)}
    out = {"streams": [], **{m: [] for m in methods}}
    for split in ("train",):          # validation is kept for the final evaluation
        events = load_events(split)
        for sid in list_streams(split):
            x, _ = load_stream(sid)
            evs = [e for e in events if e.stream_id == sid]
            y = frame_labels([e for e in evs if not e.flagged], x.shape[1])
            keep = (frame_labels([e for e in evs if e.flagged], x.shape[1]) == 0) | (y == 1)
            f = fill_repeated_frames(x)
            for m, fn in methods.items():
                energy = uniform_filter1d((fn(x, f).astype(np.float64) ** 2).sum(axis=(0, 2)), 25)
                out[m].append(roc_auc_score(y[keep], energy[keep]))
            out["streams"].append(sid)
            print(sid, {m: round(out[m][-1], 3) for m in methods}, flush=True)
            del x, f
    return out


def repeat_stats() -> dict:
    """Repeated-frame statistics of every training stream (used to pick the streams with the most copies)."""
    import h5py
    from uwb_falltrack.io import stream_path
    out = {"streams": [], "rate": [], "long5": [], "longest": [], "runs": []}
    for sid in list_streams("train"):
        with h5py.File(stream_path(sid), "r") as handle:
            cir = handle["cir"][:]
        rep = find_repeated_frames(cir)
        runs = []
        for r in range(3):
            edges = np.diff(np.r_[0, rep[r].astype(int), 0])
            runs.append(np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1))
        out["streams"].append(sid)
        out["rate"].append(rep.mean(axis=1))
        out["long5"].append(np.mean([ru[ru >= 5].sum() / rep.shape[1] for ru in runs]))
        out["longest"].append(max(ru.max() for ru in runs))
        out["runs"].append(np.concatenate(runs))
        del cir
    return out


def save(fig, lang: str, name: str) -> None:
    (OUT / lang).mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / lang / f"{name}.pdf", dpi=200)
    plt.close(fig)


def plot(d: dict, lang: str) -> None:
    L = T[lang]

    # 1. repeated frames
    fig, ax = plt.subplots(1, 3, figsize=(8, 2.9), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    ax[0].hist(d["n_equal"], bins=np.arange(0, 370), color="tab:blue")
    ax[0].set(yscale="log", xlabel=L["n_equal"], ylabel=L["pairs"], title=L["hist_title"])
    v, c = np.unique(d["spacing"], return_counts=True)
    m = v <= 10
    ax[1].bar(v[m], c[m], color="tab:blue")
    ax[1].set(xlabel=L["spacing"], ylabel=L["count"], title=L["spacing_title"], xticks=range(1, 11))
    ax[2].imshow(d["raster"], aspect="auto", cmap="Greys", interpolation="nearest", extent=[0, 100, 2.5, -0.5])
    ax[2].set(yticks=[0, 1, 2], ylabel=L["radar"], xlabel=L["frame_from"], title=L["raster_title"])
    ax[2].grid(False)
    fig.tight_layout()
    save(fig, lang, "repeated_frames")

    # 2. interpolation
    bi, en = d["bin"], d["energy"]
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 6.2), gridspec_kw={"height_ratios": [1.1, 1, 1]})
    ax[0].step(bi["t"], bi["raw"], where="post", color="tab:red", lw=1.6, label=L["before"])
    ax[0].plot(bi["t"], bi["fill"], "o-", color="tab:blue", ms=3.5, label=L["after"])
    h = np.flatnonzero(bi["held"])
    ax[0].plot(bi["t"][h], bi["fill"][h], "o", mfc="none", mec="k", ms=9, label=L["filled_pt"])
    ax[0].set(title=L["bin_title"].format(b=bi["b"]), xlabel=L["t"])
    ax[0].legend()
    for a, y, col, key in [(ax[1], en["before"], "tab:red", "e_before"), (ax[2], en["after"], "tab:blue", "e_after")]:
        a.plot(en["t"], y, color=col, lw=0.8)
        a.axvspan(*en["fall"], color="tab:red", alpha=0.15)
        a.set(title=L[key].format(z=(y == 0).mean()), ylabel=L["energy"])
    ax[2].set_ylim(ax[1].get_ylim())
    ax[2].set_xlabel(L["t"])
    fig.tight_layout()
    save(fig, lang, "interpolation")

    # 3. step response of the two background models
    fig, ax = plt.subplots(figsize=(5, 2.4))
    step = np.r_[np.zeros(RATE_HZ), np.ones(5 * RATE_HZ)][None, :, None]
    ts = np.arange(step.shape[1]) / RATE_HZ - 1
    for tau in (1, 3):
        ax.plot(ts, remove_background_ema(step, tau)[0, :, 0], label=L["ema_lab"].format(tau=tau))
    ax.plot(ts, frame_difference(step)[0, :, 0], "k", lw=1.8, label=L["diff_lab"])
    ax.set(xlabel=L["t"], ylabel=L["resid"], title=L["step_title"])
    ax.legend()
    save(fig, lang, "step_response")

    # 4. background removal on real data
    bg = d["bg"]
    fig, ax = plt.subplots(4, 1, figsize=(7.5, 7.5), sharex=True)
    for a, (name, img) in zip(ax, bg["img"].items()):
        lim = np.percentile(np.abs(img), 99.5)
        a.imshow(img, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim,
                 extent=[bg["t"][0], bg["t"][-1], 0, 368], rasterized=True)
        for x in bg["fall"]:
            a.axvline(x, color="k", ls="--", lw=1)
        a.set(title=L["bg_title"].format(name=name), ylabel=L["bin_ax"])
        a.grid(False)
    for name, y in bg["energy"].items():
        ax[3].plot(bg["t"], y / y.max(), lw=1, label=name)
    ax[3].axvspan(*bg["fall"], color="tab:red", alpha=0.15, label=L["fall"])
    for i, j in enumerate(bg["joins"]):
        ax[3].axvline(j, color="0.4", ls=":", lw=1.2, label=L["join"] if i == 0 else None)
    ax[3].set(title=L["energy_title"], xlabel=L["t"])
    ax[3].legend(loc="center", bbox_to_anchor=(0.7, 0.62))
    fig.tight_layout()
    save(fig, lang, "background")

    # 5. I/Q evidence
    fig, ax = plt.subplots(2, 2, figsize=(8, 6.4))
    pa, pb = d["profile"]
    ax[0, 0].plot(pa, label=L["prof_a"])
    ax[0, 0].plot(pb, label=L["prof_b"], alpha=0.8)
    ax[0, 0].set(title=L["prof_title"], xlabel=L["pos"], ylabel=L["mean_abs"])
    ax[0, 0].legend()
    asy = d["asym"]
    ax[0, 1].bar(asy["offsets"], asy["means"], color=["tab:red" if o == 0 else "tab:blue" for o in asy["offsets"]])
    ax[0, 1].axhline(asy["other"], color="k", ls="--", label=f"{L['other_radar']} ({asy['other']:.3f})")
    ax[0, 1].set(title=L["asym_title"], xlabel=L["offset"], ylabel=L["asym"], xticks=asy["offsets"])
    ax[0, 1].legend()
    di = d["direction"]
    ax[1, 0].scatter(di["vel"], di["rot"], s=5)
    ax[1, 0].set(title=L["dir_title"].format(r=di["r"]), xlabel=L["vel"], ylabel=L["rot"])
    I_, Q_ = d["traj"]
    sc = ax[1, 1].scatter(I_ * 1e3, Q_ * 1e3, c=np.arange(len(I_)) / RATE_HZ, cmap="viridis", s=10)
    ax[1, 1].plot(I_ * 1e3, Q_ * 1e3, color="0.6", lw=0.4)
    ax[1, 1].plot(0, 0, "r+", ms=12, mew=2)
    ax[1, 1].set(title=L["traj_title"], xlabel="I (×1e-3)", ylabel="Q (×1e-3)", aspect="equal")
    fig.colorbar(sc, ax=ax[1, 1], label=L["t"])
    fig.tight_layout()
    save(fig, lang, "iq_evidence")

    # 6. range profile and cropped edge bins
    fig, ax = plt.subplots(figsize=(8, 2.6))
    for r in range(3):
        ax.plot(d["range_profile"][r], label=f"{L['radar']} {r}")
    ax.axvspan(-0.5, RANGE_KEEP.start - 0.5, color="0.6", alpha=0.35, label=L["dropped"])
    ax.axvspan(RANGE_KEEP.stop - 0.5, N - 0.5, color="0.6", alpha=0.35)
    ax.set(yscale="log", xlabel=L["rbin"], ylabel=L["amp"], title=L["crop_title"], xlim=(-1, N))
    ax.legend(ncol=4)
    save(fig, lang, "range_crop")

    # 7. log compression and normalisation
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
    amp = d["amp_values"]
    amp = amp[amp > 0]
    ax[0].hist(amp, bins=np.logspace(np.log10(amp.min()), np.log10(amp.max()), 80),
               weights=np.full(amp.size, 1 / amp.size), color="tab:blue")
    ax[0].axvline(LOG_EPS, color="tab:red", ls="--", label=f"ε = {LOG_EPS:g}")
    ax[0].set(xscale="log", xlabel=L["amp_x"], ylabel=L["frac"], title=L["amp_hist"])
    ax[0].legend()
    names = ["diff r0", "diff r1", "diff r2", "EMA r0", "EMA r1", "EMA r2"]
    for c in range(6):
        ax[1].hist(d["norm"][c, ::5].ravel(), bins=120, range=(-6, 6), density=True, histtype="step",
                   lw=1, label=names[c])
    ax[1].set(xlabel=L["norm_x"], ylabel=L["density"], title=L["norm_hist"])
    ax[1].legend(ncol=2)
    save(fig, lang, "log_norm")

    # 8. test 3.2: correlation of the assumed I/Q pair vs neighbouring positions
    r_iq, r_nb = d["corr"]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    bins = np.linspace(-1, 1, 41)
    ax.hist(r_iq, bins=bins, alpha=0.7, label=L["corr_iq"])
    ax.hist(r_nb, bins=bins, alpha=0.7, label=L["corr_nb"])
    ax.set(xlabel=L["corr_x"], ylabel=L["corr_y"], title=L["corr_title"])
    ax.legend()
    save(fig, lang, "iq_correlation")

    # 9. test 2.3: smoothed AUC per stream
    au = d["auc_streams"]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    pos = np.arange(len(au["streams"]))
    for i, (m, col) in enumerate([("ema1", "tab:orange"), ("ema3", "tab:green"), ("diff", "tab:blue")]):
        ax.bar(pos + (i - 1) * 0.27, au[m], width=0.27, color=col, label=L[f"auc_{m}"])
    ax.set(xticks=pos, ylim=(0.75, 1.0), ylabel=L["auc_y"], title=L["auc_title"])
    ax.set_xticklabels(au["streams"], rotation=45, ha="right")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    save(fig, lang, "auc_streams")

    # 10. repeated frames over all training streams
    rs = d["repeat_stats"]
    names = [s.replace("train_", "") for s in rs["streams"]]
    chosen = [i for i, s in enumerate(rs["streams"]) if s in ("train_02", "train_04")]
    pos = np.arange(len(names))
    fig, ax = plt.subplots(1, 3, figsize=(8, 2.8), gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
    rate = np.array(rs["rate"]) * 100
    for r in range(3):
        ax[0].bar(pos + (r - 1) * 0.27, rate[:, r], width=0.27, label=f"{L['radar']} {r}")
    ax[0].axhline(rate.mean(), color="k", ls="--", lw=0.8, label=f"{L['rs_mean']} {rate.mean():.1f}%")
    ax[0].tick_params(axis="x", labelsize=6, rotation=90)
    ax[0].set(xticks=pos, xticklabels=names, ylim=(20, 30), ylabel=L["rs_rate_y"] + " (%)", title=L["rs_rate"], xlabel="train_")
    ax[0].legend(ncol=2)
    colors = ["tab:red" if i in chosen else "tab:blue" for i in pos]
    ax[1].bar(pos, np.array(rs["long5"]) * 100, color=colors)
    ax[1].tick_params(axis="x", labelsize=6, rotation=90)
    ax[1].set(xticks=pos, xticklabels=names, ylabel=L["rs_long_y"] + " (%)", title=L["rs_long"], xlabel="train_",
              ylim=(0, 1.45))
    tw = ax[1].twinx()
    tw.plot(pos, rs["longest"], "ko", ms=3)
    tw.set_ylim(0, 100)
    tw.set_ylabel(L["rs_longest_y"])
    tw.grid(False)
    from matplotlib.patches import Patch
    ax[1].legend(handles=[Patch(color="tab:red", label=L["rs_chosen"])], loc="upper left")
    runs = np.concatenate(rs["runs"])
    v, c = np.unique(runs, return_counts=True)
    ax[2].bar(v, c, width=0.9, color="tab:blue")
    ax[2].set(yscale="log", xlabel=L["rs_hist_x"], ylabel=L["rs_hist_y"], title=L["rs_hist"])
    fig.tight_layout()
    save(fig, lang, "repeat_streams")


if __name__ == "__main__":
    cache = OUT / ".cache.pkl"
    if cache.exists() and "--recompute" not in sys.argv:
        data = pickle.loads(cache.read_bytes())
    else:
        data = compute()
        OUT.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(data))
    for language in ("en", "vi"):
        plot(data, language)
        print(language, "done")
