import numpy as np
import pytest

from uwb_falltrack.analysis import GROUP_INDEX
from uwb_falltrack.windows import StreamData, WindowSampler, get_window, sliding_starts, stitch, _runs

L = 100


def make_stream(n=1000, falls=((300, 340), (700, 760)), flagged=((500, 520),), sid="train_99", groups=None):
    labels = np.zeros(n, dtype=np.int8)
    for a, b in flagged:
        labels[a:b] = -1
    for a, b in falls:
        labels[a:b] = 1
    feats = np.arange(6 * n * 88, dtype=np.float32).reshape(6, n, 88)
    return StreamData(sid, feats, labels, list(falls), groups)


STATS = {"mean": np.zeros(6, dtype=np.float32), "std": np.ones(6, dtype=np.float32)}


def test_runs():
    assert _runs(np.array([0, 1, 1, 0, 1])) == [(1, 3), (4, 5)]


def test_get_window_shapes_and_bounds():
    s = make_stream()
    x, y = get_window(s, 250, STATS, L)
    assert x.shape == (6, L, 88) and y.shape == (L,)
    assert y[50:90].tolist() == [1] * 40
    with pytest.raises(ValueError):
        get_window(s, 901, STATS, L)


def test_positive_windows_contain_whole_fall():
    s = make_stream()
    sampler = WindowSampler([s], length=L, pos_fraction=1.0, seed=0)
    for i, start, kind in sampler.sample(500):
        assert kind == "positive"
        y = s.labels[start:start + L]
        assert any(a >= start and b <= start + L for a, b in s.falls)
        assert (y == 1).any()


def test_fraction_of_positive_windows():
    s = make_stream(n=20000, falls=((10000, 10050),), flagged=())
    sampler = WindowSampler([s], length=L, pos_fraction=0.5, seed=1)
    kinds = [k for _, _, k in sampler.sample(4000)]
    assert abs(kinds.count("positive") / 4000 - 0.5) < 0.03


def test_hard_windows_overlap_requested_group():
    groups = np.full(1000, GROUP_INDEX["Lire_livre"], dtype=np.int16)
    groups[600:620] = GROUP_INDEX["Marcher"]
    s = make_stream(groups=groups)
    sampler = WindowSampler([s], length=L, pos_fraction=0.0, hard_fraction=1.0,
                            hard_groups={"Marcher": 1.0}, seed=2)
    for _, start, kind in sampler.sample(300):
        assert kind == "hard"
        assert (groups[start:start + L] == GROUP_INDEX["Marcher"]).any()
        assert not s.labels[start:start + L].any()        # no evaluated or flagged fall frame


def test_hard_windows_skip_groups_next_to_falls():
    groups = np.full(1000, GROUP_INDEX["Lire_livre"], dtype=np.int16)
    groups[340:420] = GROUP_INDEX["post_fall"]               # right after the fall at 300-340
    s = make_stream(groups=groups, flagged=())
    sampler = WindowSampler([s], length=L, pos_fraction=0.0, hard_fraction=1.0,
                            hard_groups={"post_fall": 1.0}, seed=3)
    starts = [start for _, start, _ in sampler.sample(300)]
    assert min(starts) >= 340                                 # every window starts after the fall


def test_hard_windows_fail_when_no_fall_free_window():
    groups = np.full(1000, GROUP_INDEX["Lire_livre"], dtype=np.int16)
    groups[340:345] = GROUP_INDEX["post_fall"]
    labels_everywhere = make_stream(groups=groups, falls=((0, 1000),), flagged=())
    sampler = WindowSampler([labels_everywhere], length=L, pos_fraction=0.0, hard_fraction=1.0,
                            hard_groups={"post_fall": 1.0}, seed=4)
    with pytest.raises(RuntimeError):
        sampler.sample(1)


def test_hard_windows_need_groups():
    with pytest.raises(ValueError):
        WindowSampler([make_stream()], length=L, hard_fraction=0.2, hard_groups={"Marcher": 1.0})


def test_sliding_and_stitch_reproduce_labels():
    for n in (L, 1000, 1037):
        starts = sliding_starts(n, L, L // 2)
        assert starts[0] == 0 and starts[-1] == n - L
        signal = np.random.default_rng(n).normal(size=n)
        preds = np.stack([signal[s:s + L] for s in starts])
        assert np.allclose(stitch(n, starts, preds, L, L // 2), signal)


def test_stitch_uses_window_centre():
    n = 300
    starts = sliding_starts(n, L, L // 2)                 # 0, 50, 100, 150, 200
    preds = np.stack([np.full(L, k, dtype=float) for k in range(len(starts))])
    out = stitch(n, starts, preds, L, L // 2)
    assert out[0] == 0 and out[-1] == len(starts) - 1
    # window 1 (frames 50-149) owns [75, 125): the middle of its overlaps with windows 0 and 2
    assert out[74] == 0 and out[75] == 1 and out[124] == 1 and out[125] == 2
