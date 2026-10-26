"""One table with the validation scores of every model tried (for information, not for choosing).

    python scripts/lightgbm_3layer/research/val_table.py

Reads the result files of ``cv_gbm.py final``, ``boundary_stage2.py`` and ``layer2_cv.py`` and
writes ``experiments/val_all_models.csv``. Configurations were chosen on train cross-validation;
picking one from this table would turn validation into a tuning set.
"""
from __future__ import annotations

import json

import pandas as pd
from uwb_falltrack.config import EXPERIMENTS_DIR

EXP = EXPERIMENTS_DIR
N_TYPE = {"Chute01": 14, "Chute02": 19, "Chute03": 20, "Chute04": 14}
COLS = {"f1_mean": "F1 TB", "f1@0.1": "F1@0.1", "f1@0.3": "F1@0.3", "f1@0.5": "F1@0.5", "precision@0.3": "P@0.3",
        "recall@0.3": "R@0.3", "tp": "TP", "fp": "FP", "fn": "FN", "fa_per_hour": "báo nhầm/giờ",
        "start_err_median": "lệch đầu (s)", "end_err_median": "lệch cuối (s)"}


def j(path: str) -> dict:
    return json.loads((EXP / path).read_text(encoding="utf-8"))


def row(group: str, name: str, v: dict, by_type: dict | None) -> dict:
    r = {"nhóm": group, "mô hình": name, **{c: v.get(k) for k, c in COLS.items()}}
    for t in N_TYPE:
        if by_type is None:
            r[t] = None
        else:
            x = by_type.get(t)
            r[t] = x if isinstance(x, str) else f"{round(x * N_TYPE[t])}/{N_TYPE[t]}"
    return r


def three_layer(path: str) -> dict:
    v = j(path)["val_once"]
    return {k: v[k] for k in v}


def main() -> None:
    rows = []
    for r in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"):
        s = j(f"cv/{r}/final/summary.json")
        rows.append(row("A. lớp 1", r, s["val"], s["val_recall_by_fall_type"]))
    st = j("stage2/results.json")["val_once"]["stage 1 + stage 2"]
    rows.append(row("B. lớp 1 + lớp biên", "R4 + lớp biên (±2 s, notebook 07)", st, None))
    r4 = three_layer("layer2/results_val_once.json")
    r8 = three_layer("layer2_R8_posture/results_val_once.json")
    rows.append(row("B. lớp 1 + lớp biên", "R4 + lớp biên (±3 s)", r4["R4 + layer 3"], r4["R4 + layer 3"]["recall_by_type@0.3"]))
    rows.append(row("B. lớp 1 + lớp biên", "R8 + lớp biên (dự phòng)", r8["R8 + layer 3"], r8["R8 + layer 3"]["recall_by_type@0.3"]))
    eb = three_layer("layer2_R8_posture_edgeB/results.json")
    rows.append(row("B. lớp 1 + lớp biên", "R8 + lớp biên + biên B", eb["R8 + layer 3"], eb["R8 + layer 3"]["recall_by_type@0.3"]))
    for name, path in (("R4", "layer2/results_val_once.json"), ("R4, Chute04 ×3", "layer2_c04x3/results.json"),
                       ("R8 + tư thế (chính cũ)", "layer2_R8_posture/results_val_once.json"),
                       ("… + biên B", "layer2_R8_posture_edgeB/results.json"),
                       ("… điểm = TB lớp 1 & 2 (CHÍNH)", "layer2_R8_posture_scoremean/results.json"),
                       ("… điểm = TB nhân", "layer2_R8_posture_scoregeo/results.json"),
                       ("… điểm = nhỏ hơn", "layer2_R8_posture_scoremin/results.json"),
                       ("… mẫu 50/30/20 (A)", "layer2_R8_posture_mix503020/results.json"),
                       ("… mẫu 60/30/10 (B)", "layer2_R8_posture_mix603010/results.json"),
                       ("… 50/30/20 + âm khó (C)", "layer2_R8_posture_mix503020_hardruns/results.json"),
                       ("… 60/30/10 + âm khó (D)", "layer2_R8_posture_mix603010_hardruns/results.json")):
        v = three_layer(path)["layer 1 + 2 + 3"]
        rows.append(row("C. ba lớp", name, v, v["recall_by_type@0.3"]))
    D = pd.DataFrame(rows)
    D.to_csv(EXP / "val_all_models.csv", index=False)
    pd.set_option("display.width", 250)
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
