import math

import pytest

torch = pytest.importorskip("torch")

from uwb_falltrack.models.gru import FrameGRU, masked_bce_with_logits


def test_forward_returns_one_finite_logit_per_frame():
    torch.manual_seed(42)
    model = FrameGRU().eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 7, 528))
    assert logits.shape == (2, 7)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("batch,time", [(1, 1), (1, 7), (2, 1)])
def test_singleton_batch_or_time_dimension_is_preserved(batch, time):
    model = FrameGRU().eval()
    with torch.no_grad():
        logits = model(torch.randn(batch, time, 528))
    assert logits.shape == (batch, time)


def test_future_frames_do_not_change_prefix_logits():
    torch.manual_seed(42)
    model = FrameGRU(input_size=4, projection_size=3, hidden_size=5).eval()
    original = torch.randn(2, 7, 4)
    changed = original.clone()
    prefix_length = 4
    changed[:, prefix_length:] = torch.randn_like(changed[:, prefix_length:]) * 10
    with torch.no_grad():
        before = model(original)
        after = model(changed)
    torch.testing.assert_close(before[:, :prefix_length], after[:, :prefix_length])


@pytest.mark.parametrize(
    "shape,error",
    [
        ((7, 528), "shape"),
        ((2, 7, 527), "528 input features"),
        ((0, 7, 528), "nonempty"),
        ((1, 0, 528), "nonempty"),
        ((1, 7, 0), "nonempty"),
    ],
)
def test_invalid_input_shape_has_a_clear_error(shape, error):
    model = FrameGRU()
    with pytest.raises(ValueError, match=error):
        model(torch.empty(shape))


def test_matching_double_precision_is_not_silently_cast_to_float32():
    model = FrameGRU(input_size=4, projection_size=3, hidden_size=5).double().eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 7, 4, dtype=torch.float64))
    assert logits.shape == (2, 7)
    assert logits.dtype == torch.float64
    assert torch.isfinite(logits).all()


def test_masked_loss_ignores_logits_at_ignored_frames_and_averages_valid_frames():
    targets = torch.tensor([[0, 1, -1]], dtype=torch.int8)
    original = torch.tensor([[0.0, 2.0, -8.0]], dtype=torch.float64)
    changed = original.clone()
    changed[0, 2] = 1000.0
    loss = masked_bce_with_logits(original, targets)
    expected = (math.log(2.0) + math.log1p(math.exp(-2.0))) / 2
    assert loss.ndim == 0
    torch.testing.assert_close(loss, torch.tensor(expected, dtype=torch.float64))
    torch.testing.assert_close(loss, masked_bce_with_logits(changed, targets))


def test_masked_loss_has_zero_ignored_gradient_and_nonzero_valid_gradients():
    logits = torch.tensor([[0.0, 0.0, 3.0]], requires_grad=True)
    targets = torch.tensor([[1, 0, -1]], dtype=torch.int8)
    masked_bce_with_logits(logits, targets).backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-0.25, 0.25, 0.0]]))


def test_large_logits_use_numerically_stable_binary_loss():
    logits = torch.tensor([[-1000.0, 1000.0]], requires_grad=True)
    targets = torch.tensor([[1, 0]], dtype=torch.int8)
    loss = masked_bce_with_logits(logits, targets)
    torch.testing.assert_close(loss, torch.tensor(1000.0))
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_all_ignored_targets_raise_instead_of_returning_an_empty_mean():
    with pytest.raises(ValueError, match="non-ignored"):
        masked_bce_with_logits(torch.zeros(2, 3), torch.full((2, 3), -1))


@pytest.mark.parametrize(
    "logits,targets,error,message",
    [
        ([[0.0]], torch.tensor([[0]]), TypeError, "torch.Tensor"),
        (torch.zeros(2), torch.zeros(2), ValueError, "shape"),
        (torch.zeros(1, 2), torch.zeros(2, 1), ValueError, "same shape"),
        (torch.tensor([[1]]), torch.tensor([[0]]), TypeError, "floating-point"),
        (torch.zeros(1, 1), torch.tensor([[2]]), ValueError, "labels"),
        (torch.zeros(1, 1), torch.tensor([[0.5]]), ValueError, "labels"),
        (torch.tensor([[float("nan")]]), torch.zeros(1, 1), ValueError, "finite"),
        (torch.zeros(1, 1), torch.tensor([[float("inf")]]), ValueError, "finite"),
    ],
)
def test_masked_loss_rejects_invalid_inputs(logits, targets, error, message):
    with pytest.raises(error, match=message):
        masked_bce_with_logits(logits, targets)


@pytest.mark.parametrize("weight", [3.0, torch.tensor(3.0, dtype=torch.float64)])
def test_positive_weight_scales_positive_penalties_but_not_negative_penalties(weight):
    logits = torch.tensor([[-2.0, 0.0, 2.0]])
    positives = torch.ones_like(logits, dtype=torch.int8)
    negatives = torch.zeros_like(logits, dtype=torch.int8)
    positive_loss = masked_bce_with_logits(logits, positives)
    negative_loss = masked_bce_with_logits(logits, negatives)
    weighted_positive = masked_bce_with_logits(logits, positives, pos_weight=weight)
    weighted_negative = masked_bce_with_logits(logits, negatives, pos_weight=weight)
    torch.testing.assert_close(weighted_positive, 3 * positive_loss)
    torch.testing.assert_close(weighted_negative, negative_loss)
    assert weighted_positive.dtype == logits.dtype


def test_no_positive_weight_and_unit_weight_preserve_default_loss():
    logits = torch.tensor([[0.0, 2.0, -8.0]], dtype=torch.float64)
    targets = torch.tensor([[0, 1, -1]], dtype=torch.int8)
    expected = masked_bce_with_logits(logits, targets)
    torch.testing.assert_close(expected, masked_bce_with_logits(logits, targets, pos_weight=None))
    torch.testing.assert_close(expected, masked_bce_with_logits(logits, targets, pos_weight=1.0))


def test_positive_weight_keeps_ignored_gradient_zero():
    logits = torch.tensor([[0.0, 0.0, 1000.0]], requires_grad=True)
    targets = torch.tensor([[1, 0, -1]], dtype=torch.int8)
    loss = masked_bce_with_logits(logits, targets, pos_weight=4.0)
    torch.testing.assert_close(loss, torch.tensor(2.5 * math.log(2.0)))
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-1.0, 0.25, 0.0]]))


@pytest.mark.parametrize(
    "weight",
    [0.0, -1.0, float("nan"), float("inf"), torch.tensor([2.0]), torch.tensor([2.0, 3.0])],
)
def test_invalid_positive_weights_are_rejected(weight):
    with pytest.raises(ValueError, match="pos_weight"):
        masked_bce_with_logits(torch.zeros(1, 2), torch.tensor([[0, 1]]), pos_weight=weight)


def test_positive_weight_tensor_must_share_logits_device():
    with pytest.raises(ValueError, match="same device"):
        masked_bce_with_logits(
            torch.zeros(1, 2), torch.tensor([[0, 1]]),
            pos_weight=torch.tensor(2.0, device="meta"),
        )
