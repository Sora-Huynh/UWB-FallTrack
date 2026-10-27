# Run: python -m pytest tests/test_transformer.py -q
import numpy as np
import pytest
import torch

from uwb_falltrack.models.transformer import FallTransformer, masked_bce
from uwb_falltrack.models.transformer_workflow import (
    WindowDataset, predict_stream, event_predictions, select_threshold)
from uwb_falltrack.windows import StreamData


@pytest.fixture(autouse=True)
def small_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_full_window_shape_finite_and_backward():
    torch.manual_seed(42)
    model = FallTransformer()
    x = torch.randn(2, 6, 1280, 88)
    labels = torch.zeros(2, 1280, dtype=torch.int8)
    labels[:, 400:470] = 1
    labels[:, 750:800] = -1
    logits = model(x)
    assert logits.shape == (2, 1280)
    assert torch.isfinite(logits).all()
    loss = masked_bce(logits, labels, 10)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.layers[0].linear1.weight.grad.abs().sum() > 0


def test_ignore_loss_has_no_gradient_and_all_ignore_safe():
    logits = torch.tensor([[2., -1., .4]], requires_grad=True)
    labels = torch.tensor([[1, -1, 0]])
    loss = masked_bce(logits, labels, 3)
    loss.backward()
    assert logits.grad[0, 1] == 0
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        logits.detach()[0, [0, 2]], torch.tensor([1., 0.]), pos_weight=torch.tensor(3.))
    torch.testing.assert_close(loss, expected)
    zero = masked_bce(logits, torch.full_like(labels, -1), 3)
    assert zero.item() == 0
    zero.backward()


def test_padding_is_not_content_and_not_flagged_mask():
    torch.manual_seed(5)
    model = FallTransformer(window_frames=32, dropout=0).eval()
    x = torch.randn(2, 6, 32, 88)
    altered = x.clone()
    altered[0, :, 9:] = 1000
    lengths = torch.tensor([9, 32])
    with torch.no_grad():
        a, b = model(x, lengths), model(altered, lengths)
    torch.testing.assert_close(a, b)
    assert (a[0, 9:] == 0).all()
    # Flagged frames remain in the input; only their labels are ignored.


def test_checkpoint_roundtrip(tmp_path):
    model = FallTransformer(window_frames=32, dropout=0).eval()
    path = tmp_path / "model.pt"
    torch.save({"model": model.state_dict()}, path)
    restored = FallTransformer(window_frames=32, dropout=0).eval()
    restored.load_state_dict(torch.load(path, weights_only=True)["model"])
    x = torch.randn(1, 6, 32, 88)
    with torch.no_grad():
        torch.testing.assert_close(model(x), restored(x))


def test_complete_and_short_stream_prediction():
    stats = {"mean": np.zeros(6), "std": np.ones(6)}
    protocol = {"window": {"length_frames": 32, "stride_frames": 16}}
    model = FallTransformer(window_frames=32, dropout=0)
    for length in [9, 32, 77]:
        stream = StreamData("train_00", np.zeros((6, length, 88), np.float32),
                            np.full(length, -1, np.int8))
        dataset = WindowDataset([stream], stats, protocol)
        assert dataset[0][2] == min(length, 32)
        scores = predict_stream(model, stream, stats, protocol, torch.device("cpu"), 2)
        assert scores.shape == (length,)
        assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()


def test_optimization_reduces_fixed_batch_loss():
    torch.manual_seed(0)
    model = FallTransformer(window_frames=32, dropout=0)
    x = torch.randn(2, 6, 32, 88)
    labels = torch.randint(0, 2, (2, 32))
    labels[:, 8:12] = -1
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    before = masked_bce(model(x), labels, 1).item()
    for _ in range(10):
        optimizer.zero_grad()
        loss = masked_bce(model(x), labels, 1)
        loss.backward()
        optimizer.step()
    assert masked_bce(model(x), labels, 1).item() < before * .5


def test_threshold_selection_uses_pooled_official_scorer_interface():
    protocol = {"rate_hz": 50, "postprocess": {"lo_ratio": .5, "smooth_frames": 1,
                "merge_gap_s": .8, "min_len_s": .6}}
    scores = {"train_01": np.r_[np.zeros(50), np.full(50, .7), np.zeros(50)],
              "train_02": np.zeros(150)}
    calls = []
    class Scorer:
        def score(self, predictions):
            calls.append(predictions)
            assert all(p.stream_id in scores for p in predictions)
            return {"ranking_score": {"f1_mean": 1. if predictions else 0.}}
    value, threshold, _ = select_threshold(scores, [.3, .6, .9], protocol, Scorer())
    assert value == 1 and threshold == .6 and len(calls) == 3
    assert event_predictions(scores, .6, protocol)[0].t_start == 1


def test_invalid_input_shape():
    with pytest.raises(ValueError):
        FallTransformer()(torch.zeros(1, 1280, 528))


def test_train_loop_selects_before_loading_heldout(tmp_path, monkeypatch):
    # Test the training loop with fake data and a fake scorer.
    import uwb_falltrack.models.transformer_workflow as workflow
    calls = []
    protocol = {"seed": 42, "rate_hz": 50,
        "window": {"length_frames": 32, "stride_frames": 16},
        "postprocess": {"smooth_frames": 1, "lo_ratio": .5, "merge_gap_s": .8, "min_len_s": .6}}
    monkeypatch.setattr(workflow, "load_protocol", lambda: protocol)
    monkeypatch.setattr(workflow, "fit_norm_stats", lambda fold: {"mean": np.zeros(6), "std": np.ones(6)})
    monkeypatch.setattr(workflow, "save_norm_stats", lambda stats, path: None)
    monkeypatch.setattr(workflow, "provenance", lambda: {"source_sha256": {}})
    def fake_load(fold, sid, stats, role):
        calls.append(("load", role))
        labels = np.zeros(64, np.int8)
        labels[8:16] = 1
        labels[32:36] = -1
        return StreamData(sid, np.random.randn(6, 64, 88).astype(np.float32), labels)
    monkeypatch.setattr(workflow, "load_fold_stream", fake_load)
    class Scorer:
        def __init__(self, ids):
            self.ids = ids
        def score(self, predictions):
            calls.append(("score", tuple(self.ids)))
            return {"ranking_score": {"f1_mean": .2}}
    monkeypatch.setattr(workflow, "OfficialScorer", Scorer)
    workflow.train_fold(0, tmp_path / "run", torch.device("cpu"), epochs=2, batch_size=8)
    import json
    directory = tmp_path / "run/fold_00"
    meta = json.loads((directory / "manifest.json").read_text())
    assert meta["completed_stream_ids"] == ["train_00"]
    assert meta["best_epoch"] == 1  # Keep the earlier epoch when scores are tied.
    assert meta["threshold"] == .95  # Use the higher threshold when scores are tied.
    heldout_index = calls.index(("load", "test"))
    assert any(kind == "score" for kind, _ in calls[:heldout_index])
    assert all(ids == ("train_00",) for kind, ids in calls[heldout_index + 1:] if kind == "score")
    assert np.load(directory / "scores_train_00.npy").shape == (64,)
