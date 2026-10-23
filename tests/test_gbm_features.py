import numpy as np

from uwb_falltrack.features.gbm_features import _shift, base_signals, context_features, stream_features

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


def test_v2_adds_features_and_stays_finite():
    rng = np.random.default_rng(1)
    feats = (rng.normal(size=(6, 1200, 88)) - 9).astype(np.float32)     # raw log amplitudes
    X1, n1 = stream_features(feats, STATS, "v1")
    X2, n2 = stream_features(feats, STATS, "v2")
    assert n2[:len(n1)] == n1 and len(n2) > len(n1) and np.isfinite(X2).all()
    assert np.allclose(X2[:, :len(n1)], X1)


def test_energy_area_grows_with_window_and_does_not_depend_on_stream_max():
    from uwb_falltrack.features.gbm_features import extra_context_features
    e = np.full(1000, -6.0)
    a = extra_context_features({f"{k}_{b}": e.copy() if b == "energy" else np.zeros(1000)
                                for k in ("diff", "ema") for b in ("energy", "span", "radar_std")})
    X, names = a
    col = {k: X[:, i] for i, k in enumerate(names)}
    # constant energy 1e-6 per frame: area over 1 s = 50 frames -> log10(50e-6)
    assert abs(col["diff_energy_area1s"][500] - np.log10(50e-6)) < 1e-4
    assert col["diff_energy_area4s"][500] > col["diff_energy_area1s"][500]
    e2 = e.copy(); e2[:10] = -2.0                                         # a loud moment elsewhere
    X2, _ = extra_context_features({f"{k}_{b}": e2.copy() if b == "energy" else np.zeros(1000)
                                    for k in ("diff", "ema") for b in ("energy", "span", "radar_std")})
    assert abs(X2[500, names.index("diff_energy_area1s")] - col["diff_energy_area1s"][500]) < 1e-4


def test_span_is_width_not_position():
    from uwb_falltrack.features.gbm_features import extra_base_signals
    a = np.full((6, 10, 88), -20.0, dtype=np.float32); b = a.copy()
    a[:3, :, 10:21] = 5.0          # bins 10-20 active
    b[:3, :, 60:71] = 5.0          # same width, farther away
    sa, sb = extra_base_signals(a, STATS), extra_base_signals(b, STATS)
    assert np.allclose(sa["diff_span"], 10) and np.allclose(sb["diff_span"], 10)


def test_speed_is_zero_for_static_profile():
    feats = np.zeros((6, 400, 88), dtype=np.float32)
    feats[:, :, 40:45] = 3.0
    b = base_signals(feats, STATS)
    assert np.allclose(b["diff_speed"], 0, atol=1e-4)
