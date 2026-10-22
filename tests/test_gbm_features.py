import numpy as np

from uwb_falltrack.gbm_features import _shift, base_signals, context_features, stream_features

STATS = {"mean": np.zeros(6, dtype=np.float32), "std": np.ones(6, dtype=np.float32)}


def test_shift_holds_edges():
    x = np.arange(5.0)
    assert _shift(x, 2).tolist() == [2, 3, 4, 4, 4]
    assert _shift(x, -2).tolist() == [0, 0, 0, 1, 2]


def test_shapes_names_and_finite():
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(6, 1500, 88)).astype(np.float32)
    X, names = stream_features(feats, STATS)
    assert X.shape == (1500, len(names)) and len(set(names)) == len(names)
    assert X.dtype == np.float32 and np.isfinite(X).all()
    assert not any("centroid" in n for n in names)          # absolute position is not a feature


def test_spread_counts_bins_above_threshold():
    feats = np.zeros((6, 100, 88), dtype=np.float32)
    feats[:3, :, :10] = 2.0                                  # 10 bins above SPREAD_Z on every diff radar
    feats[0, :, 10:30] = 2.0                                 # radar 0 has 30
    b = base_signals(feats, STATS)
    assert np.allclose(b["diff_spread_min"], 10) and np.allclose(b["diff_spread"], (30 + 10 + 10) / 3)
    assert np.allclose(b["ema_spread"], 0)


def test_before_and_after_see_a_step():
    n, t0 = 2000, 1000
    s = np.zeros(n)
    s[t0:] = 1.0
    base = {"diff_act": s}
    X, names = context_features(base)
    col = {k: X[:, i] for i, k in enumerate(names)}
    # 2 s (100 frames) before the step, the "after" window [t+2 s, t+4 s] starts exactly at the step
    assert col["diff_act_after"][t0 - 100] > 0.99 and col["diff_act_before"][t0 - 100] < 0.01
    assert col["diff_act_after_minus_before"][t0 - 100] > 0.99
    # 3 s before the step, it covers the step only half-way
    assert abs(col["diff_act_after"][t0 - 150] - 0.5) < 0.02
    # 3 s after the step, the "before" window is already past it
    assert col["diff_act_before"][t0 + 250] > 0.99


def test_speed_is_zero_for_static_profile():
    feats = np.zeros((6, 400, 88), dtype=np.float32)
    feats[:, :, 40:45] = 3.0
    b = base_signals(feats, STATS)
    assert np.allclose(b["diff_speed"], 0, atol=1e-4)
