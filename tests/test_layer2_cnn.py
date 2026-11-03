from uwb_falltrack.models.cnn_lstm import CNN_BiLSTM
import torch
import torch.nn as nn
import numpy as np

from uwb_falltrack.models.layer2_cnn import N_CH, WIN, Sample, StreamInput, predict, stream_curves, train_cnn, window


def test_curves_shape_and_no_position():
    raw = np.zeros((6, 300, 88), dtype=np.float32)
    raw[:, :, 10:20] = 3.0
    stats = {"mean": np.zeros(6, np.float32), "std": np.ones(6, np.float32)}
    c = stream_curves(raw, stats, np.zeros(300), np.zeros(300))
    raw2 = np.zeros_like(raw); raw2[:, :, 60:70] = 3.0       # same pattern, farther away
    c2 = stream_curves(raw2, stats, np.zeros(300), np.zeros(300))
    assert c.shape == (20, 300) and np.allclose(c, c2)


def test_window_shape_and_mask():
    inp = StreamInput(np.zeros((20, 5000), np.float32), np.zeros(5000, np.float32))
    x = window(inp, 40.0, 42.0)
    assert x.shape == (N_CH, WIN)
    assert abs(x[21].sum() - 2.0 * 25) <= 1                  # 2 s inside the mask at 25 Hz
    edge = window(inp, 0.5, 1.5)                               # near the stream start: indices clipped
    assert np.isfinite(edge).all()


def test_cnn_separates_toy_classes():
    rng = np.random.default_rng(0)
    n = 30000
    curves = rng.normal(0, 0.3, size=(20, n)).astype(np.float32)
    prob = np.zeros(n, np.float32)
    samples = []
    for k in range(60):
        t = 10 + 8 * k
        a, b = int(t * 50), int((t + 2) * 50)
        if k % 2 == 0:
            curves[0, a:b] += 3.0                              # "fall": strong burst on channel 0
            samples.append(Sample(0, t, t + 2, 1))
        else:
            samples.append(Sample(0, t, t + 2, 0))
    inp = StreamInput(curves, prob)
    model = train_cnn([inp], samples, epochs=15, seed=1)
    p = predict(model, inp, [{"t_start": s.start_s, "t_end": s.end_s} for s in samples])
    y = np.array([s.label for s in samples])
    assert p[y == 1].min() > p[y == 0].max()                  # every fall ranks above every non-fall


def test_group_weights_follow_shares():
    from uwb_falltrack.models.layer2_cnn import group_weights
    s = [Sample(0, 0, 1, 1, "pos")] * 10 + [Sample(0, 0, 1, 0, "hard")] * 2 + [Sample(0, 0, 1, 0, "easy")] * 88
    w = group_weights(s, {"pos": 60, "hard": 30, "easy": 10})
    assert abs(w.mean() - 1) < 1e-9
    assert np.allclose([w[:10].sum(), w[10:12].sum(), w[12:].sum()], [60, 30, 10])
