"""Hàm dùng chung cho bước 02 (chỗ nối) và bước 03 (so sánh trực quan) của giai đoạn phân tích nhầm lẫn.

Mọi hàm ở đây chỉ nhận mảng numpy / DataFrame thuần, không tự đọc dữ liệu, nên chạy được với
bất kỳ nguồn điểm nào (năng lượng hiệu frame, EMA, hay dự đoán của một mô hình).

Thời gian luôn tính bằng giây; frame t ứng với thời điểm t / RATE_HZ.

Lưu ý: ``streams_composition.csv`` (nguồn của chỗ nối và nhóm frame) chỉ dùng để PHÂN TÍCH,
không bao giờ làm đầu vào mô hình.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RATE_HZ = 50
JOIN_HALF_S = 1.0           # cửa sổ ±1 s quanh tâm chỗ nối (giống analysis.py của Duy)
IGNORE_MARGIN_S = 2.0       # vùng bỏ qua quanh cú ngã bị gắn cờ (giống evaluate.py của ban tổ chức)
MIN_ALARM_S = 0.6           # báo động: đoạn vượt ngưỡng dài ít nhất 0.6 s ...
MERGE_GAP_S = 0.8           # ... sau khi gộp các đoạn cách nhau dưới 0.8 s (kế hoạch, bước 01)


# ---------------------------------------------------------------------------
# Ngưỡng và báo động
# ---------------------------------------------------------------------------

def threshold_for_recall(fall_scores: np.ndarray, recall: float = 0.9) -> float:
    """Ngưỡng để ít nhất ``recall`` phần frame ngã có điểm >= ngưỡng. Chỉ gọi với dữ liệu TRAIN.

    Với ``recall = 0.9`` (quy tắc của bước 01), gọi thẳng ``analysis_scores.fit_threshold`` để hai bước
    không thể lệch nhau. Giá trị ``recall`` khác dùng cùng công thức (phân vị ``1 - recall`` kiểu ``lower``).
    """
    fall_scores = np.asarray(fall_scores, dtype=np.float64)
    if fall_scores.size == 0:
        raise ValueError("không có frame ngã nào")
    if abs(recall - 0.9) < 1e-12:
        from .analysis_scores import fit_threshold
        return float(fit_threshold(fall_scores, np.ones(len(fall_scores), dtype=np.int8))["value"])
    return _threshold_reference(fall_scores, recall)


def _threshold_reference(fall_scores: np.ndarray, recall: float) -> float:
    q = round(1.0 - recall, 12)          # 1 - 0.9 = 0.0999…98 trong số thực; làm tròn để đúng 0.1 như bước 01
    return float(np.quantile(np.asarray(fall_scores, dtype=np.float64), q, method="lower"))


def alarms_from_score(score: np.ndarray, threshold: float, rate: float = RATE_HZ,
                      min_s: float = MIN_ALARM_S, gap_s: float = MERGE_GAP_S) -> pd.DataFrame:
    """Biến chuỗi điểm theo frame thành danh sách báo động.

    1. Lấy các đoạn frame liên tiếp có ``score >= threshold``.
    2. Gộp hai đoạn nếu khoảng hở giữa chúng nhỏ hơn ``gap_s``.
    3. Bỏ các đoạn (sau khi gộp) ngắn hơn ``min_s``.

    Với tham số mặc định (50 Hz, 0.6 s, 0.8 s) gọi thẳng ``analysis_scores.alarms_from_scores`` của
    bước 01. Trả về DataFrame: ``t_start``, ``t_end`` (giây, t_end loại trừ), ``score`` (điểm lớn nhất
    trong đoạn), ``t_peak`` (thời điểm điểm lớn nhất, đỉnh đầu tiên nếu bằng nhau).
    """
    cols = ["t_start", "t_end", "score", "t_peak"]
    if rate == RATE_HZ and min_s == MIN_ALARM_S and gap_s == MERGE_GAP_S:
        from .analysis_scores import alarms_from_scores
        ev = alarms_from_scores(np.asarray(score), threshold)
        return pd.DataFrame([(e["t_start"], e["t_end"], e["score"], e["peak_frame"] / rate) for e in ev], columns=cols)
    return _alarms_reference(score, threshold, rate, min_s, gap_s)


def _alarms_reference(score, threshold, rate=RATE_HZ, min_s=MIN_ALARM_S, gap_s=MERGE_GAP_S) -> pd.DataFrame:
    """Cài đặt độc lập của cùng quy tắc, dùng cho tham số khác mặc định và để kiểm thử đối chiếu."""
    score = np.asarray(score, dtype=np.float64)
    idx = np.flatnonzero(score >= threshold)
    cols = ["t_start", "t_end", "score", "t_peak"]
    if idx.size == 0:
        return pd.DataFrame(columns=cols)
    cuts = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[cuts + 1]]
    stops = np.r_[idx[cuts], idx[-1]] + 1                     # loại trừ
    merged: list[list[int]] = []
    for a, b in zip(starts, stops):
        if merged and (a - merged[-1][1]) / rate < gap_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    rows = []
    for a, b in merged:
        if (b - a) / rate < min_s:
            continue
        k = a + int(np.argmax(score[a:b]))
        rows.append((a / rate, b / rate, float(score[k]), k / rate))
    return pd.DataFrame(rows, columns=cols)


def temporal_iou(a0: float, a1: float, b0: float, b1: float) -> float:
    """Giống ``abc2027.evaluate.temporal_iou``."""
    overlap = min(a1, b1) - max(a0, b0)
    if overlap <= 0:
        return 0.0
    return overlap / ((a1 - a0) + (b1 - b0) - overlap)


# ---------------------------------------------------------------------------
# Gắn nhãn cho từng báo động
# ---------------------------------------------------------------------------

def label_alarms(alarms: pd.DataFrame, groups: np.ndarray, group_names: list[str],
                 joins: list[dict], falls: pd.DataFrame, rate: float = RATE_HZ) -> pd.DataFrame:
    """Thêm các cột mô tả cho mỗi báo động của MỘT luồng.

    - ``status``: ``hit`` nếu chồng lên một cú ngã được đánh giá; ``ignored`` nếu chồng lên một cú ngã
      bị gắn cờ mở rộng ±2 s; còn lại ``false_alarm``. (Ghép theo chồng lấn, không theo tIoU, để
      đếm nguồn báo động nhầm. Điểm F1 chính thức vẫn phải tính bằng ``abc2027.evaluate``.)
    - ``center_group``: nhóm (bước 00) của frame ở tâm báo động.
    - ``peak_group``: nhóm của frame có điểm cao nhất (nếu có ``t_peak``).
    - ``join_types``: các loại chỗ nối có cửa sổ ±1 s chạm vào báo động (``;`` ngăn cách, rỗng nếu không có).
    - ``dist_join``: tâm báo động trừ tâm chỗ nối gần nhất (giây; dương = báo động nằm SAU chỗ nối).

    ``falls`` có các cột ``t_start``, ``t_end``, ``flagged`` (bool).
    """
    out = alarms.copy()
    if out.empty:
        for c in ["status", "center_group", "peak_group", "join_types", "dist_join"]:
            out[c] = pd.Series(dtype=object)
        return out
    jt = np.array([j["time"] for j in joins], dtype=np.float64)
    jg = [j["group"] for j in joins]
    good = falls[~falls["flagged"].astype(bool)]
    bad = falls[falls["flagged"].astype(bool)]
    T = len(groups)
    status, center, peak, touch, dist = [], [], [], [], []
    for r in out.itertuples():
        if ((good["t_start"] < r.t_end) & (good["t_end"] > r.t_start)).any():
            status.append("hit")
        elif ((bad["t_start"] - IGNORE_MARGIN_S < r.t_end) & (bad["t_end"] + IGNORE_MARGIN_S > r.t_start)).any():
            status.append("ignored")
        else:
            status.append("false_alarm")
        c = 0.5 * (r.t_start + r.t_end)
        center.append(group_names[groups[min(T - 1, int(round(c * rate)))]])
        tp = getattr(r, "t_peak", np.nan)
        peak.append(group_names[groups[min(T - 1, int(round(tp * rate)))]] if np.isfinite(tp) else None)
        hit = (jt - JOIN_HALF_S < r.t_end) & (jt + JOIN_HALF_S > r.t_start)
        touch.append(";".join(sorted({jg[i] for i in np.flatnonzero(hit)})))
        dist.append(float(c - jt[np.argmin(np.abs(jt - c))]) if jt.size else np.nan)
    out["status"], out["center_group"], out["peak_group"] = status, center, peak
    out["join_types"], out["dist_join"] = touch, dist
    return out


# ---------------------------------------------------------------------------
# Tổng hợp theo loại chỗ nối và theo nhóm
# ---------------------------------------------------------------------------

def join_hit_table(labeled: pd.DataFrame, joins_df: pd.DataFrame) -> pd.DataFrame:
    """Với mỗi loại chỗ nối: có bao nhiêu chỗ nối, bao nhiêu chỗ bị ít nhất một báo động nhầm chạm vào.

    ``labeled``: báo động đã qua ``label_alarms`` của nhiều luồng, có cột ``stream``.
    ``joins_df``: mọi chỗ nối, có cột ``stream``, ``time``, ``group``.
    """
    fa = labeled[labeled["status"] == "false_alarm"]
    hit = []
    for j in joins_df.itertuples():
        f = fa[fa["stream"] == j.stream]
        hit.append(bool(((f["t_start"] < j.time + JOIN_HALF_S) & (f["t_end"] > j.time - JOIN_HALF_S)).any()))
    d = joins_df.assign(hit=hit)
    tab = d.groupby("group")["hit"].agg(so_cho_noi="size", bi_bao_nham="sum")
    tab["ti_le"] = tab["bi_bao_nham"] / tab["so_cho_noi"]
    return tab.sort_values("ti_le", ascending=False)


def group_rate_table(labeled: pd.DataFrame, minutes_by_group: pd.Series, by: str = "center_group") -> pd.DataFrame:
    """Số báo động nhầm theo nhóm (theo tâm báo động) và số báo động nhầm trên mỗi giờ của nhóm đó."""
    fa = labeled[labeled["status"] == "false_alarm"]
    n = fa[by].value_counts().reindex(minutes_by_group.index, fill_value=0)
    tab = pd.DataFrame({"phut": minutes_by_group, "bao_dong_nham": n})
    tab["moi_gio_cua_nhom"] = tab["bao_dong_nham"] / (tab["phut"] / 60).replace(0, np.nan)
    tab["phan_tram_bao_dong_nham"] = 100 * tab["bao_dong_nham"] / max(1, len(fa))
    return tab.sort_values("moi_gio_cua_nhom", ascending=False)


# ---------------------------------------------------------------------------
# Biên của cú ngã khi có chỗ nối ở gần
# ---------------------------------------------------------------------------

def boundary_table(alarms: pd.DataFrame, falls_eval: pd.DataFrame, joins: list[dict]) -> pd.DataFrame:
    """Với mỗi cú ngã được đánh giá của MỘT luồng: báo động khớp tốt nhất và khoảng cách tới chỗ nối.

    Cột trả về: ``t_start``, ``t_end`` của cú ngã; ``pre_join`` (giây từ tâm chỗ nối gần nhất phía
    trước tới lúc bắt đầu ngã); ``post_join`` (từ lúc kết thúc ngã tới tâm chỗ nối gần nhất phía sau);
    ``iou`` (tIoU lớn nhất với một báo động); ``start_err``, ``end_err`` (báo động trừ nhãn, giây;
    âm = báo động bắt đầu/kết thúc sớm hơn nhãn); ``covers_join`` (báo động khớp nhất có chạm cửa sổ
    ±1 s của chỗ nối phía trước hoặc phía sau không). ``covers_join`` chỉ nói báo động *chạm* cửa sổ, chưa
    chứng minh bị chỗ nối kéo lệch: báo động bắt đầu sớm 0,02 s vẫn có thể chạm cửa sổ ±1 s.
    ``covers_center``: báo động khớp nhất chứa luôn **tâm** chỗ nối phía trước (t_start ≤ tâm < t_end),
    phép đo chặt hơn cho việc biên đầu bị kéo về chỗ nối.
    """
    jt = np.sort(np.array([j["time"] for j in joins], dtype=np.float64))
    rows = []
    for e in falls_eval.itertuples():
        before, after = jt[jt < e.t_start], jt[jt > e.t_end]
        pre = e.t_start - before.max() if before.size else np.nan
        post = after.min() - e.t_end if after.size else np.nan
        best, iou = None, 0.0
        for a in alarms.itertuples():
            v = temporal_iou(a.t_start, a.t_end, e.t_start, e.t_end)
            if v > iou:
                best, iou = a, v
        covers = False
        center = bool(best is not None and before.size and best.t_start <= before.max() < best.t_end)
        if best is not None:
            for j in (before.max() if before.size else None, after.min() if after.size else None):
                if j is not None and best.t_start < j + JOIN_HALF_S and best.t_end > j - JOIN_HALF_S:
                    covers = True
        rows.append(dict(t_start=e.t_start, t_end=e.t_end, pre_join=pre, post_join=post, iou=iou,
                         start_err=(best.t_start - e.t_start) if best is not None else np.nan,
                         end_err=(best.t_end - e.t_end) if best is not None else np.nan,
                         covers_join=covers, covers_center=center))
    return pd.DataFrame(rows)


def near_join_outcomes(alarms: pd.DataFrame, falls_eval: pd.DataFrame, joins: list[dict],
                       max_pre_s: float = 3.0) -> pd.DataFrame:
    """Phân loại các cú ngã có chỗ nối phía trước trong vòng ``max_pre_s`` giây.

    - ``gop``: một báo động chạm cả cửa sổ ±1 s của chỗ nối và cú ngã. Đây chỉ là "chạm cả hai vùng":
      báo động bắt đầu sớm 0,02 s so với cú ngã vẫn có thể chạm cửa sổ. Phép đo chặt hơn nằm ở hai cột
      ``contains_center`` (một báo động chạm cú ngã chứa luôn tâm chỗ nối) và ``lead_s`` (cú ngã bắt đầu
      sau lúc báo động sớm nhất chạm nó bắt đầu bao nhiêu giây; NaN nếu không có báo động nào chạm cú ngã);
    - ``tach_rieng``: có báo động ở chỗ nối và một báo động khác ở cú ngã;
    - ``chi_cho_noi``: chỉ báo ở chỗ nối, bỏ lỡ cú ngã;
    - ``chi_cu_nga``: chỉ báo ở cú ngã;
    - ``khong_bao``: không báo ở cả hai.
    """
    jt = np.array([j["time"] for j in joins], dtype=np.float64)
    rows = []
    for e in falls_eval.itertuples():
        before = jt[jt < e.t_start]
        if not before.size or e.t_start - before.max() > max_pre_s:
            continue
        j = before.max()
        at_j = set(alarms.index[(alarms["t_start"] < j + JOIN_HALF_S) & (alarms["t_end"] > j - JOIN_HALF_S)])
        at_f = set(alarms.index[(alarms["t_start"] < e.t_end) & (alarms["t_end"] > e.t_start)])
        if at_j & at_f:
            kind = "gop"
        elif at_j and at_f:
            kind = "tach_rieng"
        elif at_j:
            kind = "chi_cho_noi"
        elif at_f:
            kind = "chi_cu_nga"
        else:
            kind = "khong_bao"
        on_f = alarms.loc[sorted(at_f)] if at_f else alarms.iloc[0:0]
        contains = bool(((on_f["t_start"] <= j) & (on_f["t_end"] > j)).any())
        lead = float(e.t_start - on_f["t_start"].min()) if len(on_f) else np.nan
        rows.append(dict(t_start=e.t_start, pre_join=e.t_start - j, outcome=kind, contains_center=contains, lead_s=lead))
    return pd.DataFrame(rows, columns=["t_start", "pre_join", "outcome", "contains_center", "lead_s"])


# ---------------------------------------------------------------------------
# Bước 03: mô tả một sự kiện bằng ba con số
# ---------------------------------------------------------------------------

def describe_event(x: np.ndarray, t_start: float, t_end: float, rate: float = RATE_HZ,
                   diff_channels=(0, 1, 2), ema_channels=(3, 4, 5), z: float = 1.0,
                   context_s: float = 2.0) -> dict:
    """Ba đại lượng để so một cú ngã với một đoạn dễ nhầm, từ đặc trưng ``(6, T, 88)`` đã chuẩn hoá.

    - ``duration_s``: độ dài sự kiện;
    - ``spread_diff``, ``spread_ema``: trung bình theo frame của số range bin (trên 88) có giá trị đã
      chuẩn hoá > ``z``, lấy max theo 3 radar, cho kênh hiệu frame và kênh EMA. Chuyển động của người
      làm sáng kênh hiệu frame ở các bin quanh vị trí người; bước nhảy nền ở chỗ nối hầu như không
      làm sáng kênh hiệu frame nhưng làm sáng kênh EMA.
    - ``ema_after_minus_before``: mức kênh EMA trung bình trong ``context_s`` giây SAU sự kiện trừ
      ``context_s`` giây TRƯỚC sự kiện. Dương = kênh EMA còn cao sau sự kiện (đuôi EMA: người nằm
      yên ở chỗ mới, hoặc nền nhảy bậc ở chỗ nối).
    """
    T = x.shape[1]
    a, b = max(0, int(round(t_start * rate))), min(T, int(round(t_end * rate)))
    c = int(round(context_s * rate))

    def spread(chans):
        v = x[list(chans), a:b]                                        # (3, n, 88)
        return float((v > z).sum(axis=2).mean(axis=1).max()) if b > a else np.nan

    e = x[list(ema_channels)]
    before = e[:, max(0, a - c):a].mean() if a > 0 else np.nan
    after = e[:, b:min(T, b + c)].mean() if b < T else np.nan
    return dict(duration_s=(b - a) / rate, spread_diff=spread(diff_channels), spread_ema=spread(ema_channels),
                ema_after_minus_before=float(after - before))


# ---------------------------------------------------------------------------
# Kiểm tra chéo theo luồng (chỉ dùng train)
# ---------------------------------------------------------------------------

def loso_thresholds(scores: dict, fall_masks: dict, recall: float = 0.9) -> dict:
    """Ngưỡng "bỏ ra một luồng": với mỗi luồng ``s``, ngưỡng được chọn trên MỌI LUỒNG KHÁC
    sao cho ``recall`` phần frame ngã của các luồng đó vượt ngưỡng, rồi mới áp dụng cho ``s``.

    Với đúng 13 luồng train và ``recall = 0.9``, gọi thẳng ``analysis_scores.fit_loso_thresholds``
    của bước 01. ``scores``: {luồng: điểm (T,)}; ``fall_masks``: {luồng: mask bool (T,) của frame
    ``fall``}. Trả về {luồng: ngưỡng}.
    """
    from .analysis_scores import TRAIN_STREAM_IDS, fit_loso_thresholds
    if abs(recall - 0.9) < 1e-12 and set(scores) == set(TRAIN_STREAM_IDS) and len(scores) == len(TRAIN_STREAM_IDS):
        streams = {s: {"scores": np.asarray(scores[s]), "labels": np.asarray(fall_masks[s]).astype(np.int8)} for s in scores}
        return {s: float(f["threshold"]) for s, f in fit_loso_thresholds(streams).items()}
    out = {}
    for s in scores:
        others = np.concatenate([scores[o][fall_masks[o]] for o in scores if o != s])
        out[s] = threshold_for_recall(others, recall)
    return out
