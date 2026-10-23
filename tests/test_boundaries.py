import numpy as np

from uwb_falltrack.models import boundaries as B

EV = [{"t_start": 10.0, "t_end": 12.0, "score": 0.9, "t_alarm": None}]


def test_shift_moves_edges_and_stays_in_stream():
    out = B.shift(EV, n=1000, start_s=-0.5, end_s=0.3)
    assert out[0]["t_start"] == 9.5 and out[0]["t_end"] == 12.3
    edge = B.shift([{"t_start": 0.1, "t_end": 1.0, "score": 1, "t_alarm": None}], n=1000, start_s=-1)
    assert edge[0]["t_start"] == 0.0


def test_relative_keeps_frames_above_fraction_of_own_peak():
    p = np.zeros(1000)
    p[500:600] = 0.5
    p[540:560] = 1.0
    out = B.relative(EV, p, frac=0.4, smooth=1)
    assert (out[0]["t_start"], out[0]["t_end"]) == (10.0, 12.0)
    out = B.relative(EV, p, frac=0.8, smooth=1)
    assert (out[0]["t_start"], out[0]["t_end"]) == (10.8, 11.2)


def test_energy_can_extend_beyond_detection_within_search():
    e = np.full(1000, -8.0)
    e[480:620] = -5.0                      # motion starts 0.4 s before and ends 0.4 s after the detection
    out = B.energy(EV, e, frac=0.5, search_s=1.0)
    assert (out[0]["t_start"], out[0]["t_end"]) == (9.6, 12.4)
    out = B.energy(EV, e, frac=0.5, search_s=0.2)
    assert (out[0]["t_start"], out[0]["t_end"]) == (9.8, 12.2)


def test_fixed_length_centred_on_probability_mass():
    p = np.zeros(1000)
    p[500:600] = 1.0
    p[590:600] = 3.0                       # mass pulled to the right
    out = B.fixed(EV, p, length_s=1.0)
    assert abs((out[0]["t_end"] - out[0]["t_start"]) - 1.0) < 1e-9
    assert (out[0]["t_start"] + out[0]["t_end"]) / 2 > 11.0


def test_overlapping_events_are_merged():
    evs = [{"t_start": 10.0, "t_end": 12.0, "score": 0.9, "t_alarm": None},
           {"t_start": 12.5, "t_end": 14.0, "score": 0.8, "t_alarm": None}]
    out = B.shift(evs, n=1000, end_s=1.0)
    assert len(out) == 1 and out[0]["t_end"] == 15.0 and out[0]["score"] == 0.9
