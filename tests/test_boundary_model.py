import numpy as np

from uwb_falltrack.models.boundary_model import BoundaryModel, OFFSETS, Signals, candidate_features, feature_names, training_samples


def toy_stream(n=6000, falls=((20.0, 22.0), (60.0, 61.6), (95.0, 97.0))):
    prob = np.zeros(n)
    e = np.full(n, -8.0)
    for s, t in falls:
        a, b = int(s * 50), int(t * 50)
        e[a:b] = -5.0                      # energy marks the true fall exactly
        prob[a + 20:b + 20] = 1.0          # stage-1 probability lags by 0.4 s
    return Signals.build(prob, e, e.copy(), smooth=1), list(falls)


def test_feature_vector_matches_names():
    sig, _ = toy_stream()
    x = candidate_features(sig, 20.0, 22.0)
    assert x.shape == (len(feature_names()),) and np.isfinite(x).all()
    assert len(OFFSETS) == 41


def test_training_targets_point_to_true_edges():
    sig, falls = toy_stream()
    det = [{"t_start": 20.4, "t_end": 22.4, "score": 1.0, "t_alarm": None}]
    X, ys, ye = training_samples(sig, det, falls[:1], n_jitter=0)
    assert np.allclose(ys, -0.4) and np.allclose(ye, -0.4)
    X, ys, ye = training_samples(sig, [], falls, n_jitter=5, rng=np.random.default_rng(1))
    assert len(ys) == 15 and np.all(np.abs(ys) <= 1.5 + 1e-9)


def test_model_learns_to_move_lagging_edges_back():
    sig, falls = toy_stream(n=30000, falls=tuple((10.0 + 20 * k, 12.0 + 20 * k) for k in range(25)))
    X, ys, ye = training_samples(sig, [], falls, n_jitter=40, rng=np.random.default_rng(2))
    model = BoundaryModel.fit(X, ys, ye, dict(n_estimators=200, learning_rate=0.05, num_leaves=15,
                                              min_child_samples=10, verbose=-1, random_state=0))
    det = [{"t_start": 110.4, "t_end": 112.4, "score": 1.0, "t_alarm": None}]     # true fall 110-112
    out = model.refine(sig, det)
    assert abs(out[0]["t_start"] - 110.0) < 0.15 and abs(out[0]["t_end"] - 112.0) < 0.15
