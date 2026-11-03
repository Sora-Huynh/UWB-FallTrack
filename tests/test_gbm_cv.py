import numpy as np
import pytest

from uwb_falltrack.frame_groups import GROUP_INDEX
from uwb_falltrack.models.gbm_cv import Sampling, TrainStream, sample_weights, training_rows


def stream(n=2000):
    labels = np.zeros(n, dtype=np.int8)
    labels[500:600] = 1
    labels[1200:1250] = -1                     # flagged fall
    groups = np.full(n, GROUP_INDEX["Lire_livre"], dtype=np.int16)
    groups[800:1000] = GROUP_INDEX["Marcher"]
    return TrainStream("train_99", np.zeros((n, 3), dtype=np.float32), labels, groups)


def test_flagged_frames_never_sampled_and_margin_excluded():
    s = stream()
    idx, y, kind = training_rows(s, Sampling(step=1, exclude_near_flagged=True))
    assert not np.isin(idx, np.arange(1200, 1250)).any()
    assert not np.isin(idx, np.arange(1100, 1350)).any()          # ±2 s = 100 frames around the flag
    idx2, *_ = training_rows(s, Sampling(step=1, exclude_near_flagged=False))
    assert np.isin(np.arange(1100, 1200), idx2).all()            # kept when the margin is not excluded
    assert not np.isin(idx2, np.arange(1200, 1250)).any()        # flagged frames still never sampled


def test_kinds():
    s = stream()
    idx, y, kind = training_rows(s, Sampling(step=1))
    assert (kind[np.isin(idx, np.arange(500, 600))] == 2).all()
    assert (kind[np.isin(idx, np.arange(800, 1000))] == 1).all()
    assert (kind[np.isin(idx, np.arange(0, 500))] == 0).all()


def test_weight_shares():
    s = stream()
    _, y, kind = training_rows(s, Sampling(step=1))
    w = sample_weights(y, kind, Sampling(hard_share=0.3))
    assert abs(w[kind == 2].sum() / w.sum() - 0.5) < 1e-9
    assert abs(w[kind == 1].sum() / w.sum() - 0.3) < 1e-9
    assert abs(w.mean() - 1) < 1e-9
    natural = sample_weights(y, kind, Sampling(hard_share=None))
    assert abs(natural[y == 1].sum() / natural.sum() - 0.5) < 1e-9


def test_bad_shares_rejected():
    s = stream()
    _, y, kind = training_rows(s, Sampling(step=1))
    with pytest.raises(ValueError):
        sample_weights(y, kind, Sampling(fall_share=0.7, hard_share=0.4))

