"""Draw the GRU report using committed, compact results; no dataset or GPU needed.

Run from the repository root: python scripts/gru/figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uwb_falltrack.config import ROOT


REPORT = ROOT / "report"
RESULTS = REPORT / "modeling" / "gru_results.json"
FIGURES = REPORT / "figures" / "gru_model"
EXPERIMENTS = (
    ("gru_h32_10e_lr001", "10E, H32, LR 0.001", "#24765e"),
    ("gru_h32_20e_lr001", "20E, H32, LR 0.001", "#648fb6"),
    ("gru_h32_20e_lr0005", "20E, H32, LR 0.0005", "#d78c42"),
    ("gru_h64_20e_lr001", "20E, H64, LR 0.001", "#9d6b9b"),
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, name: str) -> None:
    fig.savefig(FIGURES / name, dpi=170)
    plt.close(fig)


def experiment_comparison() -> None:
    experiments = read_json(RESULTS)["experiments"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), layout="constrained")
    for i, (key, label, color) in enumerate(EXPERIMENTS):
        report = experiments[key]["official_oof_report"]
        score = report["ranking_score"]["f1_mean"]
        axes[0].bar(i, score, color=color)
        axes[0].text(i, score + 0.008, f"{score:.6f}", ha="center", fontsize=9)
        axes[1].plot(
            [0.1, 0.3, 0.5],
            [report["by_theta"][str(theta)]["f1"] for theta in (0.1, 0.3, 0.5)],
            "o-", color=color, label=label,
        )
    axes[0].set_xticks(range(4), ["10E H32\nLR .001", "20E H32\nLR .001",
                                "20E H32\nLR .0005", "20E H64\nLR .001"])
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("F1")
    axes[0].set_title("F1 chung: trung bình 3 mức tIoU")
    axes[1].set_title("F1 khi yêu cầu khớp thời gian chặt hơn")
    axes[1].set_xticks([0.1, 0.3, 0.5])
    axes[1].set_xlabel("Ngưỡng tIoU để chấm")
    axes[1].set_ylabel("F1")
    axes[1].set_ylim(0.65, 0.93)
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    save(fig, "01_experiment_comparison.png")


def boundary_duration() -> None:
    data = read_json(RESULTS)["postprocess"]["diagnostics_baseline"]
    bad = data["summaries"]["0.5"]["bad_iou_fn"]
    counts = bad["duration_relation_counts"]
    keys = ["shorter_than_gt", "equal_to_gt", "longer_than_gt"]
    fig, axis = plt.subplots(figsize=(7.8, 4.3), layout="constrained")
    values = [counts.get(key, 0) for key in keys]
    bars = axis.bar(["Ngắn hơn đáp án", "Bằng đáp án", "Dài hơn đáp án"], values,
                    color=["#648fb6", "#999999", "#d78c42"])
    axis.bar_label(bars, padding=3)
    axis.set_ylim(0, max(values) * 1.25)
    axis.set_ylabel("Số lượt sự kiện–mô hình")
    axis.set_title("Tune 20E H32: có giao đáp án nhưng thiếu tIoU 0.5")
    ratio = bad["prediction_over_gt_duration"]["median"]
    axis.text(0.98, 0.95, f"{bad['n']} lượt; trung vị độ dài dự đoán/đáp án: {ratio:.2f}×",
              ha="right", va="top", transform=axis.transAxes, fontsize=9)
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    save(fig, "02_boundary_duration_ratios.png")


def same_event_different_models() -> None:
    cases = read_json(RESULTS)["postprocess"]["illustrated_case"]
    fig, axes = plt.subplots(len(cases), 1, figsize=(10.5, 6.8),
                             sharex=True, layout="constrained")
    for axis, case in zip(axes, cases):
        gt = case["baseline_diagnostic"]
        axis.axvspan(gt["t_start"], gt["t_end"], color="#24765e", alpha=0.09)
        intervals = [(gt, 3, "#24765e")]
        for field, y, color in (("baseline_prediction", 2, "#648fb6"),
                                 ("selected_prediction", 1, "#d78c42")):
            prediction = case[field]
            intervals.append((prediction, y, color))
            diagnostic = case[field.replace("prediction", "diagnostic")]
            axis.text(prediction["t_end"] + 0.05, y,
                      f"tIoU {diagnostic['best_tiou']:.3f}", va="center", fontsize=9)
        intervals.extend((item, 0, "#9d6b9b") for item in case["selected_components_in_view"])
        for item, y, color in intervals:
            axis.broken_barh([(item["t_start"], item["t_end"] - item["t_start"])],
                             (y - 0.22, 0.44), facecolors=color)
        before, after = case["baseline_settings"], case["selected_settings"]
        role = "tune" if case["role"] == "tune" else "luồng giữ lại"
        axis.set_title(
            f"Lượt {case['fold_id']:02d}: train_06 là {role} | "
            f"hi {before['hi']:.2f} → {after['hi']:.2f}, "
            f"tỉ lệ thấp {before['lo_ratio']:.2f} → {after['lo_ratio']:.2f}", fontsize=10,
        )
        axis.set_yticks([0, 1, 2, 3], ["Ứng viên trước nối", "Chọn trên tune", "Gốc", "Đáp án"])
        axis.set_ylim(-0.6, 3.6)
        axis.grid(axis="x", alpha=0.2)
        axis.set_axisbelow(True)
    axes[-1].set_xlim(74.0, 79.2)
    axes[-1].set_xlabel("Thời gian trên luồng train_06 (giây)")
    fig.suptitle("Cùng cú Chute01, hai mô hình khác nhau: tune tốt hơn chưa bảo đảm test tốt hơn",
                 fontsize=11)
    save(fig, "03_same_event_different_models.png")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    experiment_comparison()
    boundary_duration()
    same_event_different_models()
    print(f"Đã vẽ 3 hình từ {RESULTS} vào {FIGURES}")


if __name__ == "__main__":
    main()
