"""Kiểm thử cho src/uwb_falltrack/analysis_joins.py (bước 02 và 03).

Chỉ dùng dữ liệu nhỏ tự tạo, không cần file HDF5, nên chạy được ở mọi máy:

    python -m pytest tests/test_analysis_joins.py -q
"""
import numpy as np
import pandas as pd
import pytest

from uwb_falltrack import analysis_scores
from uwb_falltrack.analysis_joins import (_alarms_reference, _threshold_reference, alarms_from_score, boundary_table,
                                          describe_event, label_alarms, loso_thresholds, near_join_outcomes,
                                          temporal_iou, threshold_for_recall)

RATE = 50
NAMES = ["fall", "fall_flagged", "join_adl_adl", "Marcher"]


# ----- ngưỡng ---------------------------------------------------------------

def test_threshold_keeps_at_least_90_percent():
    # 11 điểm 1..11: phân vị 10% kiểu lower là 2, giữ 10/11 điểm (>= 90%)
    x = np.arange(1, 12, dtype=float)
    th = threshold_for_recall(x, 0.9)
    assert th == 2.0
    assert np.mean(x >= th) >= 0.9


def test_threshold_is_an_existing_score():
    rng = np.random.default_rng(0)
    x = rng.exponential(size=1001)
    assert threshold_for_recall(x) in x


def test_threshold_rejects_empty():
    with pytest.raises(ValueError):
        threshold_for_recall(np.array([]))


def test_loso_never_uses_held_out_stream():
    # luồng "b" có điểm ngã rất lớn: nếu bị dùng khi chọn ngưỡng cho chính nó thì ngưỡng sẽ đổi
    scores = {"a": np.arange(1, 101, dtype=float), "b": np.full(100, 1e6), "c": np.arange(1, 101, dtype=float)}
    masks = {k: np.ones(100, bool) for k in scores}
    th = loso_thresholds(scores, masks)
    both = np.r_[scores["a"], scores["c"]]
    assert th["b"] == threshold_for_recall(both)
    assert th["a"] == threshold_for_recall(np.r_[scores["b"], scores["c"]])


# ----- báo động ---------------------------------------------------------------

def _score_with_runs(runs, n=1000):
    s = np.zeros(n)
    for a, b in runs:                 # frame [a, b)
        s[a:b] = 1.0
    return s


def test_short_gap_is_merged_then_length_checked():
    # [500, 520) và [535, 555): hở 15 frame = 0.3 s < 0.8 s -> gộp thành [10.0, 11.1) s
    a = alarms_from_score(_score_with_runs([(500, 520), (535, 555)]), 0.5)
    assert len(a) == 1
    assert a.loc[0, "t_start"] == pytest.approx(10.0) and a.loc[0, "t_end"] == pytest.approx(11.1)


def test_gap_of_exactly_0_8_s_is_not_merged():
    # hở đúng 40 frame = 0.8 s -> không gộp; mỗi đoạn dài 0.6 s nên vẫn giữ cả hai
    a = alarms_from_score(_score_with_runs([(100, 130), (170, 200)]), 0.5)
    assert len(a) == 2


def test_alarm_shorter_than_0_6_s_is_dropped():
    a = alarms_from_score(_score_with_runs([(100, 129)]), 0.5)      # 29 frame = 0.58 s
    assert a.empty
    a = alarms_from_score(_score_with_runs([(100, 130)]), 0.5)      # 30 frame = 0.6 s
    assert len(a) == 1


def test_temporal_iou_examples():
    assert temporal_iou(10, 13, 10, 12) == pytest.approx(2 / 3)
    assert temporal_iou(10, 20, 10, 12) == pytest.approx(0.2)
    assert temporal_iou(0, 1, 1, 2) == 0.0


# ----- gắn nhãn báo động -----------------------------------------------------

def _groups(n=3000):
    g = np.full(n, NAMES.index("Marcher"))
    g[1000:1100] = NAMES.index("fall")              # ngã hợp lệ 20–22 s
    g[2000:2100] = NAMES.index("fall_flagged")      # ngã gắn cờ 40–42 s
    g[2450:2550] = NAMES.index("join_adl_adl")      # chỗ nối tại 50 s
    return g


FALLS = pd.DataFrame({"t_start": [20.0, 40.0], "t_end": [22.0, 42.0], "flagged": [False, True]})
JOINS = [{"time": 50.0, "group": "join_adl_adl"}]


def test_label_alarms_status_and_join_distance():
    alarms = pd.DataFrame({"t_start": [21.0, 43.5, 50.2, 5.0], "t_end": [23.0, 44.5, 51.0, 6.0],
                           "score": [1, 1, 1, 1], "t_peak": [21.5, 44.0, 50.5, 5.5]})
    lab = label_alarms(alarms, _groups(), NAMES, JOINS, FALLS)
    assert list(lab["status"]) == ["hit", "ignored", "false_alarm", "false_alarm"]
    assert lab.loc[2, "center_group"] == "join_adl_adl"
    assert lab.loc[2, "join_types"] == "join_adl_adl"
    assert lab.loc[2, "dist_join"] == pytest.approx(0.6)           # báo động nằm SAU chỗ nối
    assert lab.loc[3, "join_types"] == ""


def test_ignore_zone_needs_positive_overlap():
    # cú ngã gắn cờ 40–42 s, vùng bỏ qua 38–44 s; báo động bắt đầu đúng 44 s chỉ chạm mép -> báo nhầm
    alarms = pd.DataFrame({"t_start": [44.0], "t_end": [45.0], "score": [1], "t_peak": [44.5]})
    assert label_alarms(alarms, _groups(), NAMES, JOINS, FALLS).loc[0, "status"] == "false_alarm"


# ----- biên cú ngã khi có chỗ nối gần ---------------------------------------

def test_boundary_and_near_join_outcomes():
    fall = pd.DataFrame({"t_start": [52.0], "t_end": [54.0]})        # chỗ nối 2 s phía trước
    merged = pd.DataFrame({"t_start": [50.1], "t_end": [54.0]})      # một báo động trùm cả hai
    split = pd.DataFrame({"t_start": [50.1, 52.2], "t_end": [50.9, 54.0]})
    bt = boundary_table(merged, fall, JOINS)
    assert bt.loc[0, "pre_join"] == pytest.approx(2.0)
    assert bt.loc[0, "start_err"] == pytest.approx(-1.9) and bool(bt.loc[0, "covers_join"])
    assert near_join_outcomes(merged, fall, JOINS).loc[0, "outcome"] == "gop"
    assert near_join_outcomes(split, fall, JOINS).loc[0, "outcome"] == "tach_rieng"
    far = pd.DataFrame({"t_start": [56.0], "t_end": [58.0]})        # chỗ nối 6 s phía trước -> bỏ qua
    assert near_join_outcomes(merged, far, JOINS).empty


# ----- ba đại lượng của bước 03 ----------------------------------------------

def test_describe_event_spread_and_tail():
    x = np.zeros((6, 500, 88))
    x[0, 100:150, :40] = 3.0          # kênh hiệu frame sáng 40 bin trong sự kiện 2–3 s
    x[3:, 150:250, :] = 2.0           # kênh EMA còn cao sau sự kiện
    d = describe_event(x, 2.0, 3.0)
    assert d["duration_s"] == pytest.approx(1.0)
    assert d["spread_diff"] == pytest.approx(40.0)
    assert d["spread_ema"] == pytest.approx(0.0)
    assert d["ema_after_minus_before"] == pytest.approx(2.0)


def test_touching_both_windows_is_not_proof_of_a_pull():
    # ví dụ của người kiểm định: chỗ nối tại 11 s, ngã 12–13 s, báo động 11,98–13 s
    alarms = pd.DataFrame({"t_start": [11.98], "t_end": [13.0], "score": [1.0]})
    fall = pd.DataFrame({"t_start": [12.0], "t_end": [13.0]})
    joins = [{"time": 11.0, "group": "join_adl_fall"}]
    near = near_join_outcomes(alarms, fall, joins).loc[0]
    assert near["outcome"] == "gop"                       # chạm cả hai vùng
    assert not near["contains_center"]                    # nhưng không chứa tâm chỗ nối
    assert near["lead_s"] == pytest.approx(0.02)          # và chỉ sớm 0,02 s
    bt = boundary_table(alarms, fall, joins).loc[0]
    assert bool(bt["covers_join"]) and not bool(bt["covers_center"])
    pulled = pd.DataFrame({"t_start": [10.5], "t_end": [13.0], "score": [1.0]})
    near2 = near_join_outcomes(pulled, fall, joins).loc[0]
    assert near2["contains_center"] and near2["lead_s"] == pytest.approx(1.5)


# ----- khớp với bước 01 (analysis_scores) -------------------------------------

def test_threshold_matches_step01_and_reference():
    rng = np.random.default_rng(1)
    for n in (11, 100, 1001, 18008):
        x = rng.exponential(size=n)
        step01 = analysis_scores.fit_threshold(x, np.ones(n, dtype=np.int8))["value"]
        assert threshold_for_recall(x) == step01 == _threshold_reference(x, 0.9)


def test_alarms_match_step01_and_reference():
    rng = np.random.default_rng(2)
    s = np.convolve(rng.exponential(size=20000), np.ones(25) / 25, mode="same")
    th = float(np.quantile(s, 0.9))
    ours = alarms_from_score(s, th)
    ref = _alarms_reference(s, th)
    step01 = analysis_scores.alarms_from_scores(s, th)
    assert len(ours) == len(ref) == len(step01) > 0
    np.testing.assert_allclose(ours.to_numpy(float), ref.to_numpy(float))
    np.testing.assert_allclose(ours["t_start"], [e["t_start"] for e in step01])
    np.testing.assert_allclose(ours["t_end"], [e["t_end"] for e in step01])


def test_loso_matches_step01():
    rng = np.random.default_rng(3)
    ids = list(analysis_scores.TRAIN_STREAM_IDS)
    scores = {s: rng.exponential(size=500) for s in ids}
    masks = {s: rng.random(500) < 0.1 for s in ids}
    ours = loso_thresholds(scores, masks)
    streams = {s: {"scores": scores[s], "labels": masks[s].astype(np.int8)} for s in ids}
    step01 = analysis_scores.fit_loso_thresholds(streams)
    assert all(ours[s] == step01[s]["threshold"] for s in ids)
