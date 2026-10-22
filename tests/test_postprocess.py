import numpy as np
import pandas as pd

from uwb_falltrack.postprocess import choose_plateau, events_from_probs, score, summary


def bump(n, a, b, height, base=0.0):
    p = np.full(n, base)
    p[a:b] = height
    return p


def test_hysteresis_extends_edges_with_low_threshold():
    p = np.zeros(1000)
    p[400:600] = 0.4          # shoulder, above lo = 0.3 only
    p[450:550] = 0.9          # core, above hi = 0.6
    ev = events_from_probs(p, hi=0.6, lo_ratio=0.5, smooth=1)
    assert len(ev) == 1 and ev[0]["t_start"] == 8.0 and ev[0]["t_end"] == 12.0


def test_regions_without_high_point_are_dropped():
    ev = events_from_probs(bump(1000, 400, 600, 0.4), hi=0.6, lo_ratio=0.5, smooth=1)
    assert ev == []


def test_merge_and_minimum_length():
    p = np.zeros(2000)
    p[100:140] = p[150:190] = 0.9           # gap 0.2 s -> merged into 100-190
    p[1000:1020] = 0.9                       # 0.4 s -> dropped
    ev = events_from_probs(p, hi=0.5, smooth=1)
    assert [(e["t_start"], e["t_end"]) for e in ev] == [(2.0, 3.8)]


def test_score_matches_official_counts():
    ground = [{"stream_id": "s", "t_start": 10.0, "t_end": 12.0, "ignore": False},
              {"stream_id": "s", "t_start": 50.0, "t_end": 52.0, "ignore": True}]
    events = {"s": [{"t_start": 10.2, "t_end": 12.0, "score": 0.9, "t_alarm": None},     # hit
                    {"t_start": 51.0, "t_end": 52.0, "score": 0.8, "t_alarm": None},     # in ignore zone
                    {"t_start": 80.0, "t_end": 81.0, "score": 0.7, "t_alarm": None}]}    # false alarm
    s = summary(score(events, ground, {"s": 3600.0}))
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 0) and s["fa_per_hour"] == 1.0


def test_choose_plateau_takes_middle_of_near_best():
    t = pd.DataFrame({"threshold": [0.1, 0.2, 0.3, 0.4, 0.5], "f1_mean": [0.30, 0.395, 0.40, 0.392, 0.2]})
    assert choose_plateau(t, tolerance=0.01) == 0.3
