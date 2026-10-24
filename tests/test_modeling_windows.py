"""Small array checks for window coverage and event boundary conventions."""
import numpy as np
import pytest

from uwb_falltrack.postprocess import events_from_probs
from uwb_falltrack.windows import StreamData, get_window, sliding_starts, stitch


def test_short_stream_normalizes_before_padding_and_masks_label_tail():
    raw = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
    stream = StreamData("train_00", raw, np.array([0, -1, 1]))
    x, y = get_window(stream, 1, {"mean": [1, 4], "std": [2, 3]}, length=4)
    expected = (raw[:, 1:] - np.array([1, 4])[:, None, None]) / np.array([2, 3])[:, None, None]
    np.testing.assert_allclose(x[:, :2], expected)
    assert np.all(x[:, 2:] == 0)
    np.testing.assert_array_equal(y, [-1, 1, -1, -1])
    assert x.dtype == np.float32 and y.dtype == np.int8
    np.testing.assert_array_equal(raw, np.arange(12).reshape(2, 3, 2))


@pytest.mark.parametrize("n", [1, 1279, 1280, 1281, 1920, 1921, 3007])
def test_sliding_windows_and_stitch_cover_every_original_frame(n):
    starts = sliding_starts(n)
    preds = np.array([start + np.arange(1280) for start in starts])
    np.testing.assert_array_equal(stitch(n, starts, preds), np.arange(n))
    assert starts[0] == 0
    if n > 1280:
        assert starts[-1] == n - 1280


def test_stitch_uses_actual_overlap_midpoint_on_irregular_final_window():
    starts = sliding_starts(13, length=8, stride=4)
    assert starts == [0, 4, 5]
    preds = np.array([100 * i + np.arange(8) for i in range(3)])
    expected = np.r_[np.arange(6), [102, 103], np.arange(203, 208)]
    np.testing.assert_array_equal(stitch(13, starts, preds, length=8, stride=4), expected)


@pytest.mark.parametrize("starts,n,length", [
    ([1], 4, 4), ([0, 0], 4, 4), ([0, 5], 9, 4), ([0], 5, 4), ([0, 3, 2], 6, 4),
])
def test_stitch_rejects_gaps_duplicates_and_uncovered_edges(starts, n, length):
    with pytest.raises(ValueError):
        stitch(n, starts, np.ones((len(starts), length)), length=length)


def test_windows_reject_nonfinite_data_and_invalid_normalization():
    stream = StreamData("train_00", np.ones((2, 3, 2)), np.zeros(3, dtype=int))
    with pytest.raises(ValueError, match="positive"):
        get_window(stream, 0, {"mean": [0, 0], "std": [1, 0]})
    stream.features[0, 1, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        get_window(stream, 0, {"mean": [0, 0], "std": [1, 1]})
    with pytest.raises(ValueError):
        sliding_starts(20, length=4, stride=5)


def test_hysteresis_grows_to_low_threshold_and_requires_high_peak():
    probs = np.array([0, .25, .4, .8, .3, 0, .4, .4, 0])
    events = events_from_probs(probs, hi=.5, smooth=1, merge_gap_s=0, min_len_s=.02)
    assert events == [{"t_start": .02, "t_end": .10, "score": .8, "t_alarm": None}]


@pytest.mark.parametrize("gap,count", [(39, 1), (40, 2)])
def test_event_merge_uses_strict_point_eight_second_boundary(gap, count):
    probs = np.r_[np.ones(30), np.zeros(gap), np.ones(30)]
    events = events_from_probs(probs, hi=.5, smooth=1)
    assert len(events) == count
    assert events[-1]["t_end"] == len(probs) / 50


def test_minimum_duration_is_applied_after_merging():
    assert events_from_probs(np.ones(29), .5, smooth=1) == []
    assert events_from_probs(np.ones(30), .5, smooth=1)[0]["t_end"] == .6
    events = events_from_probs(np.r_[np.ones(10), np.zeros(10), np.ones(10)], .5, smooth=1)
    assert len(events) == 1 and events[0]["t_end"] == .6
    assert events_from_probs(np.array([]), .5) == []


def test_smoothing_matches_independent_reflected_moving_average():
    probs = np.r_[np.zeros(17), np.ones(31), np.zeros(13)]
    expected = np.convolve(np.pad(probs, (12, 12), mode="symmetric"), np.ones(25) / 25, mode="valid")
    events = events_from_probs(probs, hi=.6, lo_ratio=1, merge_gap_s=0, min_len_s=.02)
    mask = np.zeros(len(probs), dtype=bool)
    for event in events:
        mask[round(event["t_start"] * 50):round(event["t_end"] * 50)] = True
        assert event["score"] == pytest.approx(expected.max())
    np.testing.assert_array_equal(mask, expected >= .6)


@pytest.mark.parametrize("kwargs", [
    {"hi": 0}, {"hi": np.nan}, {"hi": 1.1}, {"lo_ratio": 0}, {"smooth": 0},
    {"merge_gap_s": -.1}, {"min_len_s": 0}, {"rate_hz": 0},
])
def test_postprocess_rejects_invalid_settings(kwargs):
    settings = {"hi": .5, **kwargs}
    with pytest.raises(ValueError):
        events_from_probs(np.zeros(10), **settings)


@pytest.mark.parametrize("probs", [[np.nan], [np.inf], [1.1], [-.1], [[.5]], [.5 + 1j]])
def test_postprocess_rejects_invalid_dense_scores(probs):
    with pytest.raises(ValueError):
        events_from_probs(probs, .5)
