"""Create the Vietnamese report from the TRAIN-only, 13-fold LOSO analysis.

The report reads exactly the training streams listed in summary.json. It never
opens validation HDF5 files, validation caches. All numerical evidence comes from the fixed TRAIN LOSO experiment.
Threshold fitting and official event scoring happen in analysis_scores, not here.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib import font_manager
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

REPO_ROOT = Path(__file__).resolve().parents[1]
DATE_LABEL = "20/10/2026"
BLUE, ORANGE, GREY = "#235e91", "#bd6d2f", "#727b85"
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


def number(value: float, places: int = 3) -> str:
    """Use a decimal dot and spaces for thousands in all report formats."""
    if value is None or not np.isfinite(float(value)):
        return "-"
    return f"{float(value):,.{places}f}".replace(",", " ")


def scientific(value: float) -> str:
    return f"{float(value):.5e}"


def label(name: str) -> str:
    return GROUP_MEANINGS.get(name, name)


def _training_events(root: Path, stream_ids: set[str]) -> list[dict]:
    """Filter the shared CSV by training id before parsing event values."""
    events = []
    with (root / "streams_events.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["stream_id"] not in stream_ids:
                continue
            truthy = {"1", "true", "yes"}
            events.append({
                "stream_id": row["stream_id"], "t_start": float(row["t_start"]), "t_end": float(row["t_end"]),
                "flagged": row["quality"].strip().lower() == "low"
                or row["needs_review"].strip().lower() in truthy or row["ignore"].strip().lower() in truthy,
            })
    return events


def _recording_reuse(root: Path, stream_ids: list[str]) -> dict:
    """Audit recording identity only, without using signal or validation rows."""
    by_stream = {sid: set() for sid in stream_ids}
    with (root / "streams_composition.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["stream_id"] in by_stream and row["kind"] == "adl":
                by_stream[row["stream_id"]].add(row["path"])
    fold_counts = []
    for held in stream_ids:
        fitting = set().union(*(by_stream[sid] for sid in stream_ids if sid != held))
        fold_counts.append((len(by_stream[held] & fitting), len(by_stream[held])))
    return {"n_adl_recordings": len(set().union(*by_stream.values())),
            "full_overlap_folds": sum(overlap == count and count > 0 for overlap, count in fold_counts),
            "min_held_adl_recordings": min(count for _, count in fold_counts),
            "max_held_adl_recordings": max(count for _, count in fold_counts)}


def _read_inputs(out_dir: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    if summary.get("analysis_mode") != "train_only_loso":
        raise ValueError("The report requires analysis_mode=train_only_loso; old split results are not accepted.")
    ids = list(summary["training_stream_ids"])
    expected_ids = {f"train_{i:02d}" for i in range(13)}
    if len(ids) != 13 or set(ids) != expected_ids:
        raise ValueError("Expected exactly 13 distinct training stream ids.")
    folds = pd.read_csv(out_dir / "fold_metrics.csv")
    metrics = pd.read_csv(out_dir / "group_metrics.csv")
    # Preserve saved boundaries exactly when rounding an alarm midpoint to a frame.
    alarms = pd.read_csv(out_dir / "alarm_events.csv", float_precision="round_trip")
    if set(folds["stream_id"]) != set(ids) or len(folds) != 13:
        raise ValueError("Fold metrics do not identify the same 13 training streams.")
    if len(alarms) and not set(alarms["stream_id"]).issubset(ids):
        raise ValueError("Alarm table contains a stream outside the training manifest.")
    if set(metrics["split"]) != {"train_oof"} or set(metrics["group"]) != set(summary["group_names"]):
        raise ValueError("Expected all declared groups from train_oof only.")
    thresholds = dict(zip(folds["stream_id"], folds["threshold"]))
    arrays = {}
    for sid in ids:  # Manifest only: never glob stale or validation caches.
        tau = float(thresholds[sid])
        if not np.isfinite(tau) or tau <= 0:
            raise ValueError(f"{sid}: a positive fold threshold is required for ratio visualisation.")
        with np.load(out_dir / "cache" / f"{sid}.npz", allow_pickle=False) as data:
            arrays[sid] = {key: data[key].copy() for key in ("energy", "scores", "groups", "labels")}
        item = arrays[sid]
        length = int(folds.loc[folds["stream_id"].eq(sid), "n_frames"].iloc[0])
        if any(item[key].shape != (length,) for key in item):
            raise ValueError(f"{sid}: cache lengths do not match fold_metrics.")
        item["threshold"] = tau
        item["ratio"] = item["scores"] / tau
    if sum(len(d["scores"]) for d in arrays.values()) != int(summary["oof_metrics"]["n_frames"]):
        raise ValueError("Manifest frame count differs from the reported OOF frame count.")
    return summary, folds.sort_values("stream_id"), metrics, alarms, arrays


def make_figures(summary: dict, folds: pd.DataFrame, metrics: pd.DataFrame,
                 alarms: pd.DataFrame, arrays: dict, figure_dir: Path) -> tuple[dict, dict]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.formatter.use_locale": False,
                         "axes.spines.top": False, "axes.spines.right": False})
    names = summary["group_names"]
    figures, ratio_stats = {}, {}

    def save(key, fig):
        path = figure_dir / f"{key}.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        figures[key] = path

    # Show the reason for each experiment before showing its numerical tools.
    fig, ax = plt.subplots(figsize=(9.2, 3.8), layout="constrained")
    ax.set(xlim=(0, 3), ylim=(0, 2))
    ax.axis("off")
    nodes = [
        (.5, 1.5, "1. Từ phần tiền xử lý\nTín hiệu đã được xử lý;\nngã thường có điểm cao"),
        (1.5, 1.5, "2. Câu hỏi còn thiếu\nSinh hoạt cũng có điểm cao\nthì có bị báo ngã không?"),
        (2.5, 1.5, "3. Thiết kế phân tích\nGiữ nhiều frame ngã;\náp dụng mức cắt ở luồng khác"),
        (2.5, .5, "4. Từ frame đến sự kiện\nNhóm nào vượt mức cắt?\nGhép thành khoảng ra sao?"),
        (1.5, .5, "5. Kiểm tra kết quả\nSo thời gian với ngã thật:\nđúng, nhầm và bỏ sót"),
        (.5, .5, "6. Định hướng bước sau\nTìm đoạn dễ nhầm;\nxem vị trí và diễn biến"),
    ]
    for i, (x0, y0, text0) in enumerate(nodes):
        ax.text(x0, y0, text0, ha="center", va="center", fontsize=11,
                linespacing=1.5, bbox=dict(boxstyle="round,pad=.65",
                facecolor="#eef4fa" if i != 1 else "#fff1e1", edgecolor=BLUE, lw=1))
    for start, end in [((.94,1.5),(1.06,1.5)), ((1.94,1.5),(2.06,1.5)),
                       ((2.5,1.17),(2.5,.83)), ((2.06,.5),(1.94,.5)),
                       ((1.06,.5),(.94,.5))]:
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.7))
    save("00_analysis_flow", fig)

    # The raw-score curves describe separability, not a single OOF threshold.
    scores = np.concatenate([a["scores"] for a in arrays.values()])
    targets = np.concatenate([a["labels"] for a in arrays.values()])
    keep = targets >= 0
    y, s = targets[keep] == 1, scores[keep]
    fpr, tpr, _ = roc_curve(y, s)
    precision, recall, _ = precision_recall_curve(y, s)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.7), layout="constrained")
    axes[0].plot(fpr, tpr, color=BLUE, lw=1.6)
    axes[0].plot([0, 1], [0, 1], "--", color=GREY, lw=1)
    axes[1].plot(recall, precision, color=BLUE, lw=1.6)
    axes[1].axhline(y.mean(), color=GREY, ls="--", lw=1, label=f"Tỉ lệ frame ngã: {y.mean():.2%}")
    axes[0].set(xlabel="Frame không ngã bị đánh dấu (%)", ylabel="Frame ngã giữ được (%)",
                title="Giữ được ngã và đánh dấu nhầm (ROC)", xlim=(0, 1), ylim=(0, 1.02))
    axes[1].set(xlabel="Frame ngã giữ được (%)", ylabel="Frame được đánh dấu thật sự là ngã (%)",
                title="Tìm nhiều ngã thì phần đánh dấu còn đúng bao nhiêu?", xlim=(0, 1), ylim=(0, 1.02))
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2)
    save("01_raw_frame_curves", fig)

    # Keep held-out quantities separate from the threshold fitted on all 13 streams.
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.5), layout="constrained")
    x = np.arange(len(folds))
    ticks = [sid.replace("train_", "") for sid in folds["stream_id"]]
    for ax, key, title, color in (
        (axes[0, 0], "threshold", "Ngưỡng chọn từ 12 luồng còn lại", BLUE),
        (axes[0, 1], "frame_recall", "Frame ngã giữ được trên luồng kiểm tra", ORANGE),
        (axes[1, 0], "f1_mean", "F1: cân bằng tìm được ngã và báo đúng", BLUE),
        (axes[1, 1], "false_alarms_per_hour", "Báo nhầm / giờ của luồng kiểm tra", ORANGE),
    ):
        values = folds[key] * 1e6 if key == "threshold" else folds[key]
        ax.bar(x, values, color=color, width=.72)
        ax.set_xticks(x, ticks)
        ax.set(xlabel="Luồng train được giữ riêng để kiểm tra", title=title)
        ax.tick_params(axis="both", labelsize=8)
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].set_ylabel("Đơn vị: một phần triệu (0.000001)")
    axes[0, 1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 1].axhline(.9, color=GREY, ls="--", lw=1, label="Mục tiêu trên dữ liệu đặt ngưỡng")
    axes[0, 1].set_ylim(0, 1.05)
    axes[0, 1].legend(fontsize=7)
    axes[1, 0].set_ylim(0, 1)
    save("02_fold_variability", fig)

    # Ratios are only for a common display scale; original scores remain untouched.
    all_ratios = np.concatenate([a["ratio"] for a in arrays.values()])
    all_groups = np.concatenate([a["groups"] for a in arrays.values()])
    box_stats, present = [], []
    for index, name in enumerate(names):
        values = all_ratios[all_groups == index]
        if not len(values):
            continue
        q05, q25, q50, q75, q95 = np.quantile(values, [.05, .25, .5, .75, .95])
        ratio_stats[name] = {"p05": float(q05), "p25": float(q25), "median": float(q50),
                             "p75": float(q75), "p95": float(q95)}
        box_stats.append({"label": label(name), "whislo": q05, "q1": q25, "med": q50,
                          "q3": q75, "whishi": q95, "fliers": []})
        present.append(name)
    fig, ax = plt.subplots(figsize=(10.2, 7.1), layout="constrained")
    artists = ax.bxp(box_stats, orientation="horizontal", showfliers=False, patch_artist=True)
    for patch, name in zip(artists["boxes"], present):
        patch.set_facecolor(ORANGE if name == "fall" else ("#d4d8dc" if name == "fall_flagged" else "#b9d1e3"))
    ax.axvline(1, color="#983c30", ls="--", lw=1.4, label="Mức nghi ngờ: điểm/ngưỡng = 1")
    ax.set_xscale("log")
    ax.set(xlabel="Điểm chia cho ngưỡng của chính luồng (1 = vừa chạm ngưỡng)",
           title="Điểm của ngã và sinh hoạt nằm ở đâu so với mức cắt?")
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelsize=10.2)
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="lower right", fontsize=8)
    save("03_group_ratio_boxplots", fig)

    nonfall = metrics.loc[~metrics["group"].isin(["fall", "fall_flagged"]) & metrics["n_frames"].gt(0)].copy()
    ranked = nonfall.sort_values(["fp_per_split_hour", "fp_count", "group"], ascending=[False, False, True])
    selected = ranked.head(12)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.7), layout="constrained", sharey=True)
    y_positions = np.arange(len(selected))
    axes[0].barh(y_positions, selected["exceed_pct"], color=BLUE)
    axes[1].barh(y_positions, selected["fp_per_split_hour"], color=ORANGE)
    axes[0].set_yticks(y_positions, [label(g) for g in selected["group"]])
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Frame vượt mức cắt (%)", title="Bao nhiêu frame bị nghi ngờ?")
    axes[1].set(xlabel="Báo nhầm / giờ toàn bộ train", title="Nhóm đóng góp bao nhiêu báo nhầm?")
    for ax in axes:
        ax.tick_params(axis="y", labelsize=9)
        ax.grid(axis="x", alpha=.2)
    save("04_oof_group_confusion", fig)

    conditional = nonfall.sort_values(["fp_per_group_hour", "fp_count", "group"],
                                      ascending=[False, False, True]).head(10)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.4), layout="constrained", sharey=True)
    y_positions = np.arange(len(conditional))
    axes[0].barh(y_positions, conditional["fp_per_group_hour"], color=ORANGE)
    axes[1].barh(y_positions, conditional["seconds"] / 60, color=BLUE)
    axes[0].set_yticks(y_positions, [label(g) for g in conditional["group"]])
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Báo nhầm / giờ có mặt của nhóm", title="Mức tập trung báo nhầm")
    axes[1].set(xlabel="Thời lượng nhóm (phút)", title="Thực sự đã quan sát nhóm bao lâu?")
    for ax in axes:
        ax.tick_params(axis="y", labelsize=9)
        ax.grid(axis="x", alpha=.2)
    save("05_group_exposure_risk", fig)

    # Exemplars are selected from training OOF predictions only.
    examples = []
    for status in ("fp", "tp"):
        part = alarms.loc[alarms["status"].eq(status)].sort_values(["score", "stream_id"], ascending=[False, True])
        if len(part):
            examples.append((status, part.iloc[0]))
    if examples:
        from uwb_falltrack.io import DATA_ROOT
        root = Path(summary.get("dataset_root", DATA_ROOT))
        events = _training_events(root, set(arrays))
        fig, axes = plt.subplots(len(examples), 1, figsize=(10.8, 3.05 * len(examples)),
                                 layout="constrained", squeeze=False)
        for ax, (status, event_row) in zip(axes.flat, examples):
            sid = str(event_row["stream_id"])
            item = arrays[sid]
            first = max(0, round((float(event_row["t_start"]) - 4) * 50))
            stop = min(len(item["scores"]), round((float(event_row["t_end"]) + 4) * 50))
            times = np.arange(first, stop) / 50
            ax.plot(times, item["energy"][first:stop] / item["threshold"],
                    color=GREY, alpha=.5, lw=.7, label="Điểm trước làm mượt / ngưỡng")
            ax.plot(times, item["ratio"][first:stop], color=BLUE, lw=1.3, label="Điểm sau làm mượt / ngưỡng")
            ax.axhline(1, color="#983c30", ls="--", lw=1, label="Mức cắt = 1")
            ax.axvspan(event_row["t_start"], event_row["t_end"], color=BLUE, alpha=.1, label="Khoảng báo động")
            for ground in events:
                if ground["stream_id"] == sid and ground["t_start"] < stop / 50 and ground["t_end"] > first / 50:
                    ax.axvspan(ground["t_start"], ground["t_end"], color=GREY if ground["flagged"] else ORANGE, alpha=.25)
            status_title = "Báo nhầm" if status == "fp" else "Báo đúng tại tIoU 0.3"
            ax.set(title=f"{status_title} - {sid} - đỉnh thuộc {label(str(event_row['peak_group']))}",
                   xlabel="Thời gian trong luồng (giây)", ylabel="Điểm / ngưỡng",
                   xlim=(first / 50, stop / 50), ylim=(0, None))
            ax.grid(alpha=.2)
            ax.legend(fontsize=7.3, ncol=2)
        save("06_train_oof_alarm_examples", fig)
    return figures, ratio_stats


def make_sections(summary, folds, metrics, alarms, figures, ratio_stats, arrays):
    from fall_likeness_content import make_sections as narrative
    return narrative(summary, folds, metrics, alarms, figures, ratio_stats, arrays,
                     number=number, scientific=scientific, label=label, reuse_audit=_recording_reuse)


from uwb_falltrack.config import EXPERIMENTS_DIR
from fall_likeness_render import render_markdown, render_pdf, render_latex


def build_report(out_dir: Path, report_dir: Path = REPO_ROOT / "report") -> dict:
    out_dir, report_dir = Path(out_dir).resolve(), Path(report_dir).resolve()
    summary, folds, metrics, alarms, arrays = _read_inputs(out_dir)
    figures, ratio_stats = make_figures(summary, folds, metrics, alarms, arrays,
                                        report_dir / "figures" / "fall_likeness_vi")
    sections = make_sections(summary, folds, metrics, alarms, figures, ratio_stats, arrays)
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / "fall_likeness_vi.md"
    render_markdown(sections, markdown_path)
    tex_path = report_dir / "fall_likeness_vi.tex"
    appendix_path = report_dir / "fall_likeness_appendix_vi.tex"
    render_latex(sections, tex_path, appendix_path)
    pdf_path = REPO_ROOT / "output" / "pdf" / "fall_likeness_vi.pdf"
    # Build a complete file before replacing an existing report. PDF readers on
    # Windows may deny in-place writes while still allowing an atomic replace.
    pending_pdf = pdf_path.with_name(".fall_likeness_vi.pending.pdf")
    render_pdf(sections, pending_pdf)
    try:
        pending_pdf.replace(pdf_path)
    except PermissionError:
        # Keep a usable final artifact if an open reader denies replacement too.
        pdf_path = pdf_path.with_name("bao_cao_phan_tich_nham_lan.pdf")
        pending_pdf.replace(pdf_path)
    result = {"pdf": str(pdf_path), "markdown": str(markdown_path),
              "tex": str(tex_path), "appendix": str(appendix_path),
              "figures": {key: str(path) for key, path in figures.items()}}
    (out_dir / "report_artifacts.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=EXPERIMENTS_DIR / "fall_likeness_train_only")
    args = parser.parse_args()
    print(json.dumps(build_report(args.out), ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
