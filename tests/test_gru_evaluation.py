import csv

import h5py
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from uwb_falltrack.models.gru import evaluation as ge
from uwb_falltrack.submission import Prediction
from uwb_falltrack.windows import StreamData


@pytest.fixture
def protocol():
    return {
        "rate_hz": 50,
        "window": {"length_frames": 8, "stride_frames": 4},
        "postprocess": {
            "smooth_frames": 1, "lo_ratio": 1.0,
            "merge_gap_s": 0.0, "min_len_s": 0.02,
        },
    }


class RecordingCumulativeModel(torch.nn.Module):
    """A temporal dependency exposes accidental state carry and wrong flattening."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, inputs):
        self.calls.append((inputs.clone(), self.training, torch.is_grad_enabled()))
        return inputs[:, :, 0].cumsum(dim=1)


def test_irregular_final_window_covers_tail_with_centre_ownership_and_fresh_context(protocol):
    features = np.zeros((6, 14, 88), dtype=np.float32)
    signal = np.arange(14, dtype=np.float32) / 20
    features[0, :, 0] = signal
    stream = StreamData("train_01", features, np.zeros(14, dtype=np.int8))
    stats = {"mean": np.zeros(6), "std": np.ones(6)}
    model = RecordingCumulativeModel().train()

    result = ge.predict_stream_probs(model, stream, stats, protocol, batch_size=2)

    # Starts 0,4,6 have actual-overlap midpoints 6,9; the last start is irregular.
    logits = np.r_[np.cumsum(signal[:8])[:6],
                   np.cumsum(signal[4:12])[2:5],
                   np.cumsum(signal[6:14])[3:8]]
    expected = 1 / (1 + np.exp(-logits))
    np.testing.assert_allclose(result, expected, rtol=1e-6)
    assert result.shape == (14,)
    assert [call[0].shape for call in model.calls] == [(2, 8, 528), (1, 8, 528)]
    assert all(not training and not grad for _, training, grad in model.calls)
    assert model.training
    # Batch grouping does not turn independent windows into a continuous state.
    again = ge.predict_stream_probs(model, stream, stats, protocol, batch_size=1)
    np.testing.assert_allclose(again, result)


def test_short_stream_is_normalized_then_padded_and_flattened_channel_first(protocol):
    protocol["window"] = {"length_frames": 5, "stride_frames": 3}
    features = np.full((6, 3, 88), 2, dtype=np.float32)
    features[0, :, 0] = [4, 6, 8]
    features[1, :, 0] = 10
    stream = StreamData("train_02", features, np.zeros(3, dtype=np.int8))
    stats = {"mean": np.full(6, 2), "std": np.full(6, 2)}
    model = RecordingCumulativeModel().eval()

    result = ge.predict_stream_probs(model, stream, stats, protocol)

    inputs = model.calls[0][0].numpy()
    np.testing.assert_array_equal(inputs[0, :3, 0], [1, 2, 3])
    np.testing.assert_array_equal(inputs[0, :3, 88], [4, 4, 4])
    np.testing.assert_array_equal(inputs[0, 3:], np.zeros((2, 528)))
    np.testing.assert_allclose(result, 1 / (1 + np.exp(-np.array([1, 3, 6]))), rtol=1e-6)
    assert not model.training


@pytest.mark.parametrize("bad_output", ["shape", "nan", "inf"])
def test_inference_rejects_bad_logits_and_restores_training_mode(protocol, bad_output):
    class Broken(torch.nn.Module):
        def forward(self, inputs):
            if bad_output == "shape":
                return torch.zeros(inputs.shape[0], inputs.shape[1], 1)
            return torch.full(inputs.shape[:2], float(bad_output))

    stream = StreamData("train_00", np.zeros((6, 2, 88)), np.zeros(2, dtype=np.int8))
    model = Broken().train()
    with pytest.raises(ValueError, match="logits"):
        ge.predict_stream_probs(model, stream, {"mean": np.zeros(6), "std": np.ones(6)}, protocol)
    assert model.training


def _dataset_root(tmp_path, events, sizes=None):
    sizes = sizes or {"train_01": 1000, "train_02": 1000}
    for sid, n in sizes.items():
        path = tmp_path / "streams" / "train" / f"stream_{sid[-2:]}.h5"
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle.create_dataset("cir", shape=(3, n, 368), dtype="float32")
            handle.create_dataset("t", shape=(n,), dtype="float64")
    fields = ["stream_id", "t_start", "t_end", "quality", "needs_review", "ignore"]
    with (tmp_path / "streams_events.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(events)
    return tmp_path


@pytest.fixture
def subset_root(tmp_path):
    return _dataset_root(tmp_path, [
        ("train_01", 2, 3, "normal", 0, 0),
        ("train_01", 2.5, 3.5, "low", 0, 0),
        ("train_01", 14, 15, "normal", "true", 0),
        ("train_01", 17, 18, "normal", 0, "yes"),
        ("train_02", 6, 7, "normal", 0, 0),
        # None of these values may be parsed for the train_01/train_02 subset.
        ("train_00", "malformed", "also malformed", "low", "bad", "bad"),
        ("val_00", "malformed", "also malformed", "low", "bad", "bad"),
    ])


def _subset_probs():
    values = np.zeros(1000)
    for start, end, score in [(2, 3, .9), (4, 5, .8), (10, 11, .7),
                              (14, 15, .85), (17, 18, .9)]:
        values[int(start * 50):int(end * 50)] = score
    return values


def test_subset_scoring_uses_official_one_to_one_flagged_priority_and_correct_hours(
    subset_root, protocol, monkeypatch
):
    # Scoring can inspect HDF5 dataset shapes, but must never read CIR or t values.
    def forbid_values(*args, **kwargs):
        raise AssertionError("evaluation must read headers only")

    monkeypatch.setattr(h5py.Dataset, "__getitem__", forbid_values)
    report, predictions = ge.evaluate_stream_probs(
        {"train_01": _subset_probs(), "train_02": np.zeros(1000)}, .6, protocol, root=subset_root
    )

    primary = report["by_theta"]["0.3"]
    assert (primary["tp"], primary["fp"], primary["fn"]) == (1, 1, 1)
    assert primary["n_ignored_ground_truth"] == 3
    assert primary["n_ignored_predictions"] == 3
    assert primary["false_alarms_per_hour"] == pytest.approx(90)  # 1 / (40s / 3600)
    assert report["ranking_score"]["f1_mean"] == pytest.approx(.5)
    assert len(predictions) == 5
    assert all(isinstance(pred, Prediction) and pred.t_alarm is None for pred in predictions)
    # The 2..3 prediction also overlaps the widened low-quality zone; valid TP wins.
    assert predictions[0].t_start == 2


def test_scoring_one_stream_excludes_other_ground_truth_headers_and_hours(
    subset_root, protocol, monkeypatch
):
    seen = []
    original = ge.validate_raw_stream

    def traced(sid, root):
        seen.append(sid)
        return original(sid, root)

    monkeypatch.setattr(ge, "validate_raw_stream", traced)
    report, _ = ge.evaluate_stream_probs({"train_01": _subset_probs()}, .6, protocol, root=subset_root)
    primary = report["primary"]
    assert seen == ["train_01"]
    assert (primary["tp"], primary["fp"], primary["fn"]) == (1, 1, 0)
    assert primary["false_alarms_per_hour"] == pytest.approx(180)


def test_stream_without_predictions_still_counts_its_falls(subset_root, protocol):
    report, predictions = ge.evaluate_stream_probs(
        {"train_02": np.zeros(1000)}, .6, protocol, root=subset_root
    )
    assert predictions == []
    assert (report["primary"]["tp"], report["primary"]["fp"], report["primary"]["fn"]) == (0, 0, 1)


def test_official_matching_does_not_count_two_alarms_for_one_fall_as_two_tp(tmp_path, protocol):
    root = _dataset_root(tmp_path, [("train_01", 2, 4, "normal", 0, 0)])
    values = np.zeros(1000)
    values[100:140] = .9
    values[160:200] = .8
    report, _ = ge.evaluate_stream_probs({"train_01": values}, .6, protocol, root=root)
    assert (report["primary"]["tp"], report["primary"]["fp"], report["primary"]["fn"]) == (1, 1, 0)


def test_probability_length_must_match_original_header(subset_root, protocol):
    with pytest.raises(ValueError, match="HDF5 header"):
        ge.evaluate_stream_probs({"train_01": np.zeros(999)}, .5, protocol, root=subset_root)


@pytest.mark.parametrize("values", [np.zeros((2, 3)), np.array([np.nan]), np.array([1.1])])
def test_invalid_probability_arrays_are_rejected_before_filesystem_access(tmp_path, protocol, values):
    with pytest.raises(ValueError, match="probabilities"):
        ge.evaluate_stream_probs({"train_01": values}, .5, protocol, root=tmp_path / "missing")


def test_mixed_validation_id_is_rejected_before_any_filesystem_access(tmp_path, protocol):
    with pytest.raises(ValueError, match="TRAIN-only"):
        ge.evaluate_stream_probs(
            {"train_01": np.zeros(1000), "val_00": np.zeros(1000)}, .5, protocol,
            root=tmp_path / "missing",
        )


def test_threshold_objective_is_mean_of_three_official_f1s_not_primary_only(tmp_path, protocol):
    root = _dataset_root(tmp_path, [("train_01", 3, 4, "normal", 0, 0)])
    values = np.zeros(1000)
    values[:350] = .6  # IoU=1/7: TP at .1, FP/FN at .3 and .5.

    selected = ge.select_threshold({"train_01": values}, protocol, [.5, .8], root=root)

    assert selected["threshold"] == .5
    assert selected["report"]["ranking_score"]["f1_mean"] == pytest.approx(1 / 3)
    assert selected["trials"] == [
        {"threshold": .5, "f1_mean": pytest.approx(1 / 3), "tp": 0, "fp": 1, "fn": 1},
        {"threshold": .8, "f1_mean": 0.0, "tp": 0, "fp": 0, "fn": 1},
    ]


def test_threshold_tie_prefers_fewer_fp_before_higher_threshold(tmp_path, protocol):
    root = _dataset_root(tmp_path, [("train_01", 15, 16, "normal", 0, 0)])
    protocol["postprocess"]["lo_ratio"] = .5
    values = np.zeros(1000)
    values[100:150], values[150:250], values[250:300] = .9, .3, .9

    selected = ge.select_threshold({"train_01": values}, protocol, [.8, .4], root=root)

    assert selected["threshold"] == .4
    assert [trial["f1_mean"] for trial in selected["trials"]] == [0, 0]
    assert [trial["fp"] for trial in selected["trials"]] == [2, 1]


def test_full_threshold_tie_prefers_higher_hi_and_prepares_headers_once(tmp_path, protocol, monkeypatch):
    root = _dataset_root(tmp_path, [("train_01", 2, 3, "normal", 0, 0)])
    values = np.zeros(1000)
    values[100:150] = .9
    seen = []
    original = ge.validate_raw_stream

    def traced(sid, root):
        seen.append(sid)
        return original(sid, root)

    monkeypatch.setattr(ge, "validate_raw_stream", traced)
    selected = ge.select_threshold({"train_01": values}, protocol, [.8, .4, .6], root=root)
    assert selected["threshold"] == .8
    assert selected["report"]["ranking_score"]["f1_mean"] == 1
    assert seen == ["train_01"]


@pytest.mark.parametrize("thresholds", [[], [0], [True], [float("nan")], [1.01]])
def test_bad_threshold_grid_is_rejected_before_data_access(tmp_path, protocol, thresholds):
    with pytest.raises(ValueError, match="threshold"):
        ge.select_threshold({"train_01": np.zeros(1000)}, protocol, thresholds, root=tmp_path / "missing")
