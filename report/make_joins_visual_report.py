"""Create the Vietnamese report for confusion-analysis steps 02 (joins) and 03 (visual comparison).

Inputs are the TRAIN-only tables written by the last cell of
notebooks/confusion_analysis/02_joins.ipynb and 03_visual_comparison.ipynb
(data/interim/joins_visual/), plus the cached features in data/processed/ for
the heatmaps. The script never opens validation streams: it checks that every
table refers only to the 13 training stream ids.

    python report/make_joins_visual_report.py

Outputs: report/joins_visual_vi.md, report/joins_visual_vi.tex,
report/joins_visual_appendix_vi.tex (included by report/report_vi.tex) and
report/figures/joins_visual_vi/*.png. With ``--pdf`` also a stand-alone reading copy
output/pdf/joins_visual_vi.pdf (needs report/requirements_joins_visual.txt; not tracked).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from uwb_falltrack.config import INTERIM_DIR, PROCESSED_DIR  # noqa: E402
from uwb_falltrack.preprocess import frame_difference, load_features, remove_background_ema  # noqa: E402

RATE = 50
BLUE, ORANGE, GREY, RED = "#235e91", "#bd6d2f", "#727b85", "#983c30"
CHANNEL_LABEL = {"diff": "Hiệu frame", "ema1": "EMA τ = 1 s", "baseline": "Baseline (EMA 3 s)"}
JOIN_GROUPS = ["join_adl_adl", "join_adl_fall", "join_fall_adl", "join_fall_fall", "join_other"]
GROUP_MEANINGS = {
    "fall": "Trong cú ngã hợp lệ", "fall_flagged": "Trong cú ngã bị gắn cờ",
    "join_adl_adl": "Nối sinh hoạt / sinh hoạt", "join_adl_fall": "Nối sinh hoạt / ngã",
    "join_fall_adl": "Nối ngã / sinh hoạt", "join_fall_fall": "Nối ngã / ngã",
    "join_other": "Chỗ nối khác", "pre_fall": "Trước ngã trong đoạn nguồn",
    "post_fall": "Sau ngã trong đoạn nguồn", "Boire": "Uống nước",
    "Dormir": "Ngủ", "Enfiler_une_veste": "Mặc áo khoác", "Faire_menage": "Dọn dẹp",
    "Faire_pates": "Nấu mì", "Faire_the": "Pha trà", "Faire_vaisselle": "Rửa bát",
    "Laver_dents": "Đánh răng", "Laver_mains": "Rửa tay", "Lire_livre": "Đọc sách",
    "Manger": "Ăn", "Marcher": "Đi bộ", "Mettre_des_chaussures": "Mang giày",
    "Prendre_medicaments": "Uống thuốc", "Utiliser_ordinateur": "Dùng máy tính",
    "Autre": "Hoạt động khác", "Empty": "Phòng trống (nhãn nguồn)",
}
EXPECTED_IDS = {f"train_{i:02d}" for i in range(13)}


def number(value, places: int = 3) -> str:
    if value is None or not np.isfinite(float(value)):
        return "-"
    # dấu chấm thập phân như các mục trước của báo cáo; nhóm nghìn bằng khoảng trắng hẹp (LaTeX: \\,)
    return f"{float(value):,.{places}f}".replace(",", "\u202f")


def label(name: str) -> str:
    return GROUP_MEANINGS.get(name, name)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def read_inputs(src: Path) -> dict:
    summary = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    if summary.get("analysis_mode") != "train_only_loso":
        raise ValueError("Cần kết quả train_only_loso từ notebook 02.")
    if set(summary["training_stream_ids"]) != EXPECTED_IDS:
        raise ValueError("Kết quả phải gồm đúng 13 luồng train.")
    d = {"summary": summary}
    for name in ("baseline_join_hits", "baseline_join_hits_by_dataset", "channel_join_hits"):
        d[name] = pd.read_csv(src / f"{name}.csv")
    d["baseline_group_rates"] = pd.read_csv(src / "baseline_group_rates.csv", index_col=0)
    for name in ("baseline_alarms", "boundary_baseline", "near_baseline", "folds", "exceed_by_group",
                 "alarms_diff", "alarms_ema1", "boundary_diff", "boundary_ema1", "near_diff", "near_ema1",
                 "describe_events", "visual_examples"):
        d[name] = pd.read_csv(src / f"{name}.csv")
    d["diff_fa_rate_by_group"] = pd.read_csv(src / "diff_fa_rate_by_group.csv", index_col=0).iloc[:, 0]
    for name in ("baseline_alarms", "alarms_diff", "alarms_ema1", "folds", "describe_events"):
        col = "stream_id" if "stream_id" in d[name].columns else "stream"
        if not set(d[name][col]).issubset(EXPECTED_IDS):
            raise ValueError(f"{name}: có luồng ngoài 13 luồng train.")
    if not set(d["visual_examples"]["stream"]).issubset(EXPECTED_IDS):
        raise ValueError("visual_examples: có luồng ngoài 13 luồng train.")
    return d


def step_response(tau_s: float = 1.0, seconds: float = 4.0) -> dict:
    """Bước nhảy nền đơn vị ở t = 0 qua đúng các hàm tiền xử lý của nhóm (không phải dữ liệu đo)."""
    n0, n = RATE, int((seconds + 1) * RATE)
    x = np.zeros((1, n, 1), dtype=np.float32)
    x[:, n0:, :] = 1.0
    out = {"t": (np.arange(n) - n0) / RATE}
    for key, y in (("diff", frame_difference(x)), ("ema1", remove_background_ema(x, tau_s))):
        e = (y.astype(np.float64) ** 2).sum(axis=(0, 2))
        out[key] = uniform_filter1d(e, 25)
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def make_figures(d: dict, processed: Path, figure_dir: Path) -> dict:
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    figures = {}

    def save(key, fig, dpi=170):
        path = figure_dir / f"{key}.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        figures[key] = path

    # 00 — why each test comes after the previous one
    fig, ax = plt.subplots(figsize=(9.2, 3.8), layout="constrained")
    ax.set(xlim=(0, 3), ylim=(0, 2)); ax.axis("off")
    nodes = [
        (.5, 1.5, "Kết quả bước 01\nĐiểm chuyển động giữ 90%\nframe ngã nhưng báo nhầm nhiều"),
        (1.5, 1.5, "Bước 02 · câu hỏi\nChỗ nối giữa hai bản ghi\ncó gây báo nhầm không?"),
        (2.5, 1.5, "Bước 02 · baseline\nBáo nhầm nằm ở đâu?\nLoại nối nào nặng nhất?"),
        (2.5, .5, "Bước 02 · hai kênh nền\nHiệu frame và EMA τ = 1 s\nphản ứng khác nhau ra sao?"),
        (1.5, .5, "Bước 02 · biên cú ngã\nChỗ nối gần cú ngã có kéo\nbáo động lệch đi không?"),
        (.5, .5, "Bước 03 · nhìn tận mắt\nChỗ nối, sinh hoạt và ngã\nkhác nhau trên đặc trưng"),
    ]
    for i, (x0, y0, text0) in enumerate(nodes):
        ax.text(x0, y0, text0, ha="center", va="center", fontsize=11, linespacing=1.5,
                bbox=dict(boxstyle="round,pad=.65", facecolor={0: "#f1f2f4", 5: "#fff1e1"}.get(i, "#eef4fa"),
                          edgecolor=BLUE, lw=1))
    for start, end in [((.94, 1.5), (1.06, 1.5)), ((1.94, 1.5), (2.06, 1.5)), ((2.5, 1.17), (2.5, .83)),
                       ((2.06, .5), (1.94, .5)), ((1.06, .5), (.94, .5))]:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.7))
    save("00_analysis_flow", fig)

    # 01 — unit background step through the team's own functions
    sr = step_response()
    fig, ax = plt.subplots(figsize=(9.6, 3.9), layout="constrained")
    ax.semilogy(sr["t"], np.maximum(sr["ema1"], 1e-6), color=ORANGE, lw=2, label="EMA τ = 1 s")
    ax.semilogy(sr["t"], np.maximum(sr["diff"], 1e-6), color=BLUE, lw=2, label="Hiệu frame")
    ax.axvline(0, color=GREY, ls="--", lw=1)
    ax.set(xlabel="Thời gian so với chỗ nối (giây)", ylabel="Điểm sau làm mượt / ‖Δ‖²",
           title="Cùng một bước nhảy nền: hiệu frame chỉ có một gai, EMA để lại đuôi vài giây",
           ylim=(1e-3, 1.5), xlim=(-0.6, 3.5))
    ax.grid(alpha=.2); ax.legend()
    save("01_step_response", fig)

    # 02 — share of false alarms inside join windows vs share of time
    s = d["summary"]
    shares = [("Baseline (EMA 3 s)", s["baseline"]["fa_in_join"]),
              ("EMA τ = 1 s", s["channels"]["ema1"]["fa_in_join"]),
              ("Hiệu frame", s["channels"]["diff"]["fa_in_join"])]
    fig, ax = plt.subplots(figsize=(9.2, 3.6), layout="constrained")
    y = np.arange(len(shares))
    ax.barh(y, [v for _, v in shares], color=[ORANGE, ORANGE, BLUE], height=.55)
    ax.axvline(s["join_time_share"], color=RED, ls="--", lw=1.4,
               label=f"Thời gian thuộc cửa sổ chỗ nối: {number(100 * s['join_time_share'], 1)}%")
    for i, (_, v) in enumerate(shares):
        ax.text(v + .01, i, f"{number(100 * v, 1)}%", va="center", fontsize=10)
    ax.set_yticks(y, [k for k, _ in shares]); ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.set_xlim(0, 1)
    ax.set(xlabel="Phần trăm báo động nhầm có tâm trong cửa sổ ±1 s quanh chỗ nối",
           title="Nếu chỗ nối không đặc biệt, thanh sẽ dừng gần vạch đỏ")
    ax.legend(loc="lower right", fontsize=8.5); ax.grid(axis="x", alpha=.2)
    save("02_false_alarm_share", fig)

    # 03 — baseline: which join type, which fall dataset
    t = d["baseline_join_hits"].set_index("group").reindex(JOIN_GROUPS)
    se = np.sqrt(t["ti_le"] * (1 - t["ti_le"]) / t["so_cho_noi"])
    bd = d["baseline_join_hits_by_dataset"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), layout="constrained")
    axes[0].barh(np.arange(len(t)), t["ti_le"], xerr=se, color=BLUE, height=.6, capsize=3)
    axes[0].set_yticks(np.arange(len(t)), [label(g) for g in t.index]); axes[0].invert_yaxis()
    for i, (k, n) in enumerate(zip(t["bi_bao_nham"], t["so_cho_noi"])):
        axes[0].text(t["ti_le"].iloc[i] + se.iloc[i] + .01, i, f"{int(k)}/{int(n)}", va="center", fontsize=8.5)
    axes[0].xaxis.set_major_formatter(PercentFormatter(1)); axes[0].set_xlim(0, .5)
    axes[0].set(xlabel="Chỗ nối bị ít nhất một báo nhầm chạm vào", title="Theo loại nối (vạch ngang: ±1 sai số chuẩn)")
    lbl = [f"{'SH → ngã' if g == 'join_adl_fall' else 'ngã → SH'}\n{ds.replace('Dataset ', 'Bộ ')}"
           for g, ds in zip(bd["group"], bd["fall_dataset"])]
    axes[1].bar(np.arange(len(bd)), bd["ti_le"], color=[BLUE if g == "join_adl_fall" else ORANGE for g in bd["group"]])
    axes[1].set_xticks(np.arange(len(bd)), lbl, fontsize=8.5)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1)); axes[1].set_ylim(0, .6)
    axes[1].set(title="Nối sinh hoạt (SH) và ngã, theo bộ dữ liệu ngã")
    for ax in axes:
        ax.grid(alpha=.2, axis="x" if ax is axes[0] else "y")
    save("03_baseline_join_types", fig)

    # 04 — share of frames above threshold, two channels
    ex = d["exceed_by_group"]
    show = ["fall"] + JOIN_GROUPS + ["pre_fall", "post_fall"]
    adl = [g for g in GROUP_MEANINGS if g not in show + ["fall_flagged", "Autre", "Empty"]]
    rows = {}
    for c in ("diff", "ema1"):
        e = ex[ex["channel"] == c].set_index("group")
        vals = [e.loc[g, "exceed"] for g in show]
        a = e.loc[[g for g in adl if g in e.index]]
        vals.append(np.average(a["exceed"], weights=a["minutes"]))
        rows[c] = vals
    names = [label(g) for g in show] + ["15 hoạt động sinh hoạt (theo số frame)"]
    fig, ax = plt.subplots(figsize=(10.2, 5.4), layout="constrained")
    yy = np.arange(len(names))
    ax.barh(yy - .2, rows["diff"], height=.38, color=BLUE, label="Hiệu frame")
    ax.barh(yy + .2, rows["ema1"], height=.38, color=ORANGE, label="EMA τ = 1 s")
    ax.set_yticks(yy, names); ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.set_xlim(0, 1)
    ax.set(xlabel="Frame có điểm ≥ ngưỡng của luồng (ngưỡng bỏ ra một luồng)",
           title="Ở chỗ nối, EMA vượt ngưỡng nhiều gấp ba lần sinh hoạt; hiệu frame thì không")
    ax.legend(loc="lower right"); ax.grid(axis="x", alpha=.2)
    save("04_exceed_two_channels", fig)

    # 05 — boundaries when a join precedes the fall
    bins = [0, 2, 3, 5, 10]
    blabels = ["0–2 s", "2–3 s", "3–5 s", "5–10 s"]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.9), layout="constrained")
    for c, col in (("diff", BLUE), ("ema1", ORANGE)):
        b = d[f"boundary_{c}"].copy()
        b["bin"] = pd.cut(b["pre_join"], bins, labels=blabels)
        g = b.groupby("bin", observed=False)
        axes[0].plot(blabels, g["start_err"].median().values, "o-", color=col, label=CHANNEL_LABEL[c])
        axes[1].plot(blabels, g["iou"].apply(lambda v: (v >= .3).mean()).values, "o-", color=col, label=CHANNEL_LABEL[c])
    axes[0].axhline(0, color=GREY, lw=1)
    axes[0].set(xlabel="Chỗ nối cách lúc bắt đầu ngã", ylabel="giây", title="Biên đầu: báo động − nhãn (trung vị)")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1)); axes[1].set_ylim(0, 1.05)
    axes[1].set(xlabel="Chỗ nối cách lúc bắt đầu ngã", title="Cú ngã được khớp với tIoU ≥ 0,3")
    order = ["gop", "tach_rieng", "chi_cho_noi", "chi_cu_nga", "khong_bao"]
    oname = {"gop": "chạm cả chỗ nối và ngã", "tach_rieng": "hai báo động riêng", "chi_cho_noi": "chỉ báo ở chỗ nối",
             "chi_cu_nga": "chỉ báo ở cú ngã", "khong_bao": "không báo"}
    ocol = {"gop": RED, "tach_rieng": "#d9a066", "chi_cho_noi": ORANGE, "chi_cu_nga": BLUE, "khong_bao": "#c9ced3"}
    left = np.zeros(3)
    keys = [("baseline", d["near_baseline"]), ("ema1", d["near_ema1"]), ("diff", d["near_diff"])]
    for o in order:
        v = np.array([(n["outcome"] == o).mean() for _, n in keys])
        axes[2].barh(np.arange(3), v, left=left, color=ocol[o], label=oname[o])
        left += v
    axes[2].set_yticks(np.arange(3), [CHANNEL_LABEL[k] for k, _ in keys]); axes[2].invert_yaxis()
    axes[2].xaxis.set_major_formatter(PercentFormatter(1))
    axes[2].set(title=f"{len(d['near_diff'])} cú ngã có chỗ nối ≤ 3 s phía trước")
    axes[2].legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2)
    for ax in axes[:2]:
        ax.legend(fontsize=8); ax.grid(alpha=.2)
    save("05_boundaries_near_joins", fig)

    # 06 — one join next to one motion burst (same window as notebook 03, part 1)
    vx = d["visual_examples"]
    j0 = vx[vx["role"] == "join_example"].iloc[0]
    m0 = vx[vx["role"] == "motion_example"].iloc[0]
    x = _features(processed, j0["stream"])
    w0, w1 = j0["t_start"] - 15, j0["t_start"] + 15
    a0, a1 = int(w0 * RATE), int(w1 * RATE)
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 5.0), sharex=True, layout="constrained")
    for ax, ch, name in ((axes[0], 2, "Hiệu frame, radar 2"), (axes[1], 5, "EMA τ = 1 s, radar 2")):
        ax.imshow(x[ch, a0:a1].T, aspect="auto", origin="lower", cmap="Blues", vmin=-1, vmax=3,
                  extent=[w0, w1, 0, 88], interpolation="nearest")
        ax.set(ylabel="range bin (0–87)", title=name)
        for r, col in ((j0, ORANGE), (m0, RED)):
            ax.axvspan(r["t_start"], r["t_end"], ymin=.96, ymax=1, color=col)
    axes[1].set_xlabel(f"Thời gian trong {j0['stream']} (giây)")
    axes[0].text(j0["t_start"], 92, "chỗ nối", color=ORANGE, fontsize=9)
    axes[0].text(m0["t_start"], 92, "chuyển động", color=RED, fontsize=9)
    del x
    save("06_join_vs_motion", fig, dpi=120)

    # 07 — falls and the strongest confusers, frame-difference radar 1 only
    falls_ = vx[vx["role"] == "fall"].head(4)
    conf_ = vx[vx["role"] == "confuser"].head(5)
    fig, axes = plt.subplots(2, 5, figsize=(11.6, 6.2), layout="constrained")
    axes[0, 4].axis("off")
    slots = [(axes[0, i], r) for i, r in enumerate(falls_.itertuples())] + \
            [(axes[1, i], r) for i, r in enumerate(conf_.itertuples())]
    for ax, r in slots:
        x = _features(processed, r.stream)
        b0 = max(0, int((r.t_start - 3) * RATE)); b1 = min(x.shape[1], int((r.t_end + 5) * RATE))
        ax.imshow(x[1, b0:b1].T, aspect="auto", origin="lower", cmap="Blues", vmin=-1, vmax=3,
                  extent=[b0 / RATE, b1 / RATE, 0, 88], interpolation="nearest")
        del x
        ax.axvline(r.t_start, color=ORANGE, lw=1); ax.axvline(r.t_end, color=ORANGE, lw=1)
        title = "Ngã thật" if r.role == "fall" else "Nhầm: " + label(r.label)
        ax.set_title(f"{title}\n{r.stream}, dài {r.t_end - r.t_start:.1f} s", fontsize=8.5, loc="left")
        ax.tick_params(labelsize=7)
    axes[0, 0].set_ylabel("range bin"); axes[1, 0].set_ylabel("range bin")
    save("07_falls_vs_confusers", fig, dpi=120)

    # 08 — three descriptors, falls vs false alarms of the frame-difference channel
    de = d["describe_events"]
    order = ["fall"] + [g for g in de["kind"].value_counts().index if g != "fall"][:8]
    metrics = [("duration_s", "Thời lượng (giây)"), ("spread_diff", "Độ trải, hiệu frame (bin)"),
               ("spread_ema", "Độ trải, EMA (bin)"), ("ema_after_minus_before", "EMA sau − trước")]
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 4.6), layout="constrained", sharey=True)
    for ax, (m, title) in zip(axes, metrics):
        art = ax.boxplot([de.loc[de["kind"] == k, m].dropna() for k in order], orientation="horizontal", showfliers=False,
                         patch_artist=True, widths=.6)
        for patch, k in zip(art["boxes"], order):
            patch.set_facecolor(ORANGE if k == "fall" else "#b9d1e3")
        ax.set_title(title, fontsize=10); ax.grid(axis="x", alpha=.2)
    axes[0].set_yticks(np.arange(1, len(order) + 1), [label(k) for k in order]); axes[0].invert_yaxis()
    save("08_descriptor_boxplots", fig)
    return figures


def part1_stats(d: dict, src: Path, processed: Path) -> dict:
    """Số liệu cho ví dụ chỗ nối của bước 03, tính lại từ điểm, ngưỡng và đặc trưng đã lưu."""
    from uwb_falltrack.analysis_joins import describe_event
    from uwb_falltrack.io import load_stream
    from uwb_falltrack.preprocess import find_repeated_frames
    vx = d["visual_examples"]
    j0 = vx[vx["role"] == "join_example"].iloc[0]
    m0 = vx[vx["role"] == "motion_example"].iloc[0]
    sid = j0["stream"]
    x = _features(processed, sid)
    out = {"join": describe_event(x, j0["t_start"], j0["t_end"]), "motion": describe_event(x, m0["t_start"], m0["t_end"])}
    del x
    z = np.load(src.parent / "scores_02_joins.npz")
    th = json.loads((src.parent / "thresholds_02_loso.json").read_text())
    a0, a1 = int((j0["t_start"] - 15) * RATE), int((j0["t_start"] + 15) * RATE)
    e, dd = z[f"{sid}__ema1"][a0:a1], z[f"{sid}__diff"][a0:a1]
    i = int(np.argmax(e))
    out["ema_over_th"], out["diff_over_th"] = float(e[i] / th["ema1"][sid]), float(dd[i] / th["diff"][sid])
    cir, _ = load_stream(sid)
    b0, b1 = int((j0["t_start"] - 0.5) * RATE), int(j0["t_end"] * RATE)
    rep = find_repeated_frames(cir[:, b0:b1])
    out["repeated_per_radar"] = int(np.round(np.asarray(rep).sum(axis=-1).mean()))
    del cir
    return out


def _features(processed: Path, stream_id: str) -> np.ndarray:
    """Đặc trưng (6, T, 88) đã chuẩn hoá bằng thống kê train, đúng như notebook 03."""
    return load_features(stream_id, processed)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build_report(src: Path, processed: Path, report_dir: Path = REPO_ROOT / "report", with_pdf: bool = False) -> dict:
    from joins_visual_content import make_sections
    from joins_visual_render import render_latex, render_markdown, render_pdf
    d = read_inputs(src)
    figures = make_figures(d, processed, report_dir / "figures" / "joins_visual_vi")
    sections = make_sections(d, figures, number=number, label=label, step=step_response(),
                             part1=part1_stats(d, src, processed))
    md_path = report_dir / "joins_visual_vi.md"
    render_markdown(sections, md_path)
    tex_path, app_path = report_dir / "joins_visual_vi.tex", report_dir / "joins_visual_appendix_vi.tex"
    render_latex(sections, tex_path, app_path)
    pdf_path = None
    if with_pdf:                                # PDF riêng chỉ để đọc nhanh; báo cáo chính là report_vi.tex
        pdf_path = REPO_ROOT / "output" / "pdf" / "joins_visual_vi.pdf"
        pending = pdf_path.with_name(".joins_visual_vi.pending.pdf")
        render_pdf(sections, pending)
        try:
            pending.replace(pdf_path)
        except PermissionError:                 # file đang mở trong trình đọc PDF trên Windows
            pdf_path = pdf_path.with_name("joins_visual_vi_new.pdf")
            pending.replace(pdf_path)
    return {"pdf": str(pdf_path) if pdf_path else None, "markdown": str(md_path), "tex": str(tex_path), "appendix": str(app_path),
            "figures": {k: str(v) for k, v in figures.items()}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, default=INTERIM_DIR / "joins_visual")
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--pdf", action="store_true", help="also write output/pdf/joins_visual_vi.pdf (not tracked)")
    args = parser.parse_args()
    print(json.dumps(build_report(args.src, args.processed, with_pdf=args.pdf), ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
