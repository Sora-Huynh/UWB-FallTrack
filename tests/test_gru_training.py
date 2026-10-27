"""Small synthetic training tests; no challenge stream or outer test is read."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from uwb_falltrack.models.gru import training
from uwb_falltrack.modeling import get_fold, load_protocol
from uwb_falltrack.preprocess import CHANNEL_NAMES
from uwb_falltrack.submission import Prediction, read_submission
from uwb_falltrack.windows import StreamData


def stream(sid: str, labels) -> StreamData:
    labels = np.asarray(labels, dtype=np.int8)
    values = np.arange(6 * labels.size * 88, dtype=np.float32).reshape(6, labels.size, 88) / 1000
    return StreamData(sid, values, labels)


def unit_stats() -> dict:
    return {"mean": np.zeros(6, dtype=np.float32), "std": np.ones(6, dtype=np.float32)}


@pytest.mark.parametrize("value,available,expected", [
    ("auto", False, "cpu"), ("auto", True, "cuda:0"),
    ("cpu", False, "cpu"), ("cpu", True, "cpu"),
    ("cuda", True, "cuda:0"), ("cuda:0", True, "cuda:0"),
])
def test_device_resolution_without_cuda_allocations(monkeypatch, value, available, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    assert training.resolve_device(value) == torch.device(expected)


@pytest.mark.parametrize("value", ["cuda", "cuda:0"])
def test_explicit_unavailable_cuda_never_falls_back(monkeypatch, value):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="explicitly requested but is unavailable"):
        training.resolve_device(value)


@pytest.mark.parametrize("value", [None, 0, "", "mps", "cuda:1"])
def test_unknown_training_device_is_rejected(value):
    with pytest.raises(ValueError, match="device must be"):
        training.resolve_device(value)


def test_default_training_device_is_auto():
    assert training._effective_config({}, load_protocol())["training"]["device"] == "auto"


def test_class_counts_use_unique_original_frames_and_ignore_flagged():
    streams = [stream("train_03", [0, 0, 1, -1]), stream("train_04", [1, 0, -1])]
    result = training.count_fit_labels(streams)
    assert result == {
        "n_valid_negative": 3, "n_valid_positive": 2, "n_ignored": 2,
        "n_total": 7, "pos_weight": 1.5,
    }
    # An overlapping window dataset does not change the original-frame counts.
    training.FitWindowDataset(streams, unit_stats(), length=3, stride=1)
    assert training.count_fit_labels(streams) == result


def test_class_counts_reject_duplicate_streams():
    sample = stream("train_03", [0, 1, -1])
    with pytest.raises(ValueError, match="unique"):
        training.count_fit_labels([sample, sample])


@pytest.mark.parametrize("labels", [[0, -1, 0], [1, -1, 1], [-1, -1]])
def test_class_counts_require_both_valid_classes(labels):
    with pytest.raises(ValueError, match="positive and one valid negative"):
        training.count_fit_labels([stream("train_03", labels)])


def test_even_window_selection_is_independent_of_labels():
    negative = stream("train_03", [0] * 20)
    positive = stream("train_03", [1] * 20)
    first = training.FitWindowDataset([negative], unit_stats(), length=4, stride=4, max_windows_per_stream=3)
    second = training.FitWindowDataset([positive], unit_stats(), length=4, stride=4, max_windows_per_stream=3)
    assert first.indices == second.indices == [(0, 0), (0, 8), (0, 16)]
    assert first.window_counts["train_03"] == {
        "available": 5, "selected_before_ignore_filter": 3, "skipped_all_ignore": 0, "used": 3,
    }


def test_dataset_keeps_negative_positive_windows_and_ignores_padding():
    negative = stream("train_03", [0, 0, 0])
    positive = stream("train_04", [1, 1])
    ignored = stream("train_05", [-1] * 3)
    stats = {"mean": np.ones(6), "std": np.full(6, 2)}
    data = training.FitWindowDataset([negative, positive, ignored], stats, length=4, stride=2)
    assert len(data) == 2
    assert data.window_counts["train_05"]["skipped_all_ignore"] == 1
    x0, y0 = data[0]
    x1, y1 = data[1]
    assert x0.shape == x1.shape == (4, 528)
    assert x0.dtype == torch.float32
    assert y0.tolist() == [0, 0, 0, -1]
    assert y1.tolist() == [1, 1, -1, -1]
    assert data.label_occurrences["train_03"] == {"0": 3, "1": 0, "-1": 1, "padding_-1": 1}
    assert data.label_occurrences["train_04"] == {"0": 0, "1": 2, "-1": 2, "padding_-1": 2}
    expected = ((negative.features[:, :3] - 1) / 2).transpose(1, 0, 2).reshape(3, 528)
    np.testing.assert_allclose(x0[:3].numpy(), expected)
    assert torch.count_nonzero(x0[3]) == 0


def test_dataset_rejects_all_ignore_selection():
    with pytest.raises(ValueError, match="No fit windows"):
        training.FitWindowDataset([stream("train_03", [-1] * 5)], unit_stats(), length=4, stride=2)


@pytest.fixture
def training_case(tmp_path, monkeypatch):
    fold = get_fold(0)
    protocol = copy.deepcopy(load_protocol())
    protocol["window"] = {"length_frames": 4, "stride_frames": 2}
    config = {
        "seed": 42, "model": {"input_size": 528, "projection_size": 2, "hidden_size": 2},
        "training": {"epochs": 3, "batch_size": 4, "learning_rate": 0.001,
                     "max_windows_per_stream": 1, "num_threads": 1, "device": "cpu"},
        "thresholds": [0.1, 0.2, 0.3],
    }
    calls = {"prepare": [], "load": [], "normalize": [], "predict": [], "select": [], "evaluate": []}
    fit_streams = {sid: stream(sid, [0, 0, 0, 1, 0, -1, 0, 0]) for sid in fold.fit_stream_ids}
    # Tune labels deliberately have a radically different class balance.
    tune_streams = {sid: stream(sid, [1] * 8) for sid in fold.tune_stream_ids}
    stats = {
        **unit_stats(), "fold_id": fold.fold_id, "fit_stream_ids": list(fold.fit_stream_ids),
        "channels": list(CHANNEL_NAMES), "count_per_channel": 10 * 8 * 88,
        "cache_fingerprints": {sid: "a" * 64 for sid in fold.fit_stream_ids},
    }

    def prepare(sid, processed_dir, *, root, overwrite):
        assert sid in fold.fit_stream_ids + fold.tune_stream_ids
        assert sid != fold.test_stream_id and not sid.startswith("val_")
        assert overwrite is False
        calls["prepare"].append(sid)
        return Path(processed_dir) / f"{sid}.npy"

    def normalize(selected_fold, *, processed_dir, root):
        assert selected_fold == fold
        calls["normalize"].append(tuple(selected_fold.fit_stream_ids))
        return copy.deepcopy(stats)

    def load(selected_fold, sid, selected_stats, *, role, processed_dir, root):
        assert selected_fold == fold
        assert selected_stats["fit_stream_ids"] == list(fold.fit_stream_ids)
        assert sid in fold.stream_ids(role)
        assert role in ("fit", "tune")  # Outer test is forbidden even to the fake loader.
        calls["load"].append((sid, role))
        return fit_streams[sid] if role == "fit" else tune_streams[sid]

    def predict(model, selected_stream, selected_stats, selected_protocol, *, batch_size, device):
        assert selected_stream.stream_id in fold.tune_stream_ids
        assert selected_stream.n_frames == 8  # Entire tune stream, independent of fit cap.
        assert not torch.is_grad_enabled()
        assert model.training is False
        assert torch.device(device).type == "cpu"
        assert next(model.parameters()).device.type == "cpu"
        assert next(model.parameters()).dtype == torch.float32
        calls["predict"].append(selected_stream.stream_id)
        return np.linspace(0.1, 0.9, selected_stream.n_frames, dtype=np.float32)

    def report(fp):
        return {"ranking_score": {"f1_mean": 0.7},
                "by_theta": {"0.3": {"tp": 2, "fp": fp, "fn": 1}}}

    def select(probabilities, selected_protocol, thresholds, *, root):
        assert set(probabilities) == set(fold.tune_stream_ids)
        assert all(values.shape == (8,) for values in probabilities.values())
        epoch = len(calls["select"]) + 1
        calls["select"].append(epoch)
        # Epoch 2 wins on FP; epoch 3 ties and must not replace the earlier one.
        fp = 5 if epoch == 1 else 2
        return {"threshold": thresholds[epoch - 1], "report": report(fp),
                "trials": [{"threshold": thresholds[epoch - 1], "f1_mean": 0.7, "tp": 2, "fp": fp, "fn": 1}]}

    def evaluate(probabilities, threshold, selected_protocol, *, root):
        assert threshold == 0.2
        assert set(probabilities) == set(fold.tune_stream_ids)
        calls["evaluate"].append(threshold)
        return report(2), [Prediction(fold.tune_stream_ids[0], 0.02, 0.06, 0.8)]

    monkeypatch.setattr(training, "prepare_stream_cache", prepare)
    monkeypatch.setattr(training, "fit_norm_stats", normalize)
    monkeypatch.setattr(training, "load_fold_stream", load)
    monkeypatch.setattr(training, "predict_stream_probs", predict)
    monkeypatch.setattr(training, "select_threshold", select)
    monkeypatch.setattr(training, "evaluate_stream_probs", evaluate)
    return fold, protocol, config, calls


def test_run_training_uses_only_fit_and_tune_and_exports_best_epoch(training_case, tmp_path):
    fold, protocol, config, calls = training_case
    original_config = copy.deepcopy(config)
    out = tmp_path / "run"
    before_threads = torch.get_num_threads()
    result = training.run_training(fold, protocol, config, out,
                                   processed_dir=tmp_path / "features", root=tmp_path / "raw")
    assert torch.get_num_threads() == before_threads
    assert config == original_config
    assert calls["prepare"] == list(fold.fit_stream_ids + fold.tune_stream_ids)
    assert calls["normalize"] == [fold.fit_stream_ids]
    assert calls["load"] == ([(sid, "fit") for sid in fold.fit_stream_ids]
                             + [(sid, "tune") for sid in fold.tune_stream_ids])
    assert calls["predict"] == list(fold.tune_stream_ids) * 3
    assert calls["evaluate"] == [0.2]
    assert result["best_epoch"] == 2
    assert result["threshold"] == 0.2
    assert result["class_counts"] == {
        "n_valid_negative": 60, "n_valid_positive": 10, "n_ignored": 10,
        "n_total": 80, "pos_weight": 6.0,
    }
    assert result["data_guard"] == {"train_only": True, "outer_test_accessed": False, "validation_accessed": False}
    assert result["n_fit_windows"] == 10
    assert result["selected_window_label_occurrences"]["totals"] == {
        "0": 30, "1": 10, "-1": 0, "padding_-1": 0,
    }
    assert result["normalization_provenance"]["cache_fingerprints"] == {
        sid: "a" * 64 for sid in fold.fit_stream_ids
    }
    assert all(row["used"] == 1 for row in result["window_counts"].values())
    assert result["smoke_limit"]["is_capped"] is True
    assert result["runtime"]["device"] == "cpu"
    assert result["runtime"]["requested_device"] == "cpu"
    assert result["runtime"]["precision"] == "float32"
    assert set(result["runtime"]["backend_precision"]) == {
        "cuda.matmul.fp32_precision", "cudnn.rnn.fp32_precision",
    }
    assert result["runtime"]["pin_memory"] is False
    assert result["runtime"]["gpu_name"] is None
    assert result["runtime"]["peak_cuda_memory_allocated_bytes"] is None
    assert result["runtime"]["peak_cuda_memory_reserved_bytes"] is None
    assert json.loads((out / "run.json").read_text(encoding="utf-8")) == result
    assert all(Path(path).is_file() for path in result["artifacts"].values())
    saved = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    assert saved["epoch"] == 2 and saved["threshold"] == 0.2
    assert saved["pos_weight"] == 6.0
    assert saved["fold_id"] == 0
    assert saved["model_config"] == config["model"]
    assert all(tensor.device.type == "cpu" for tensor in saved["state_dict"].values())
    model = training.FrameGRU(**saved["model_config"])
    model.load_state_dict(saved["state_dict"], strict=True)
    with np.load(out / "tune_scores.npz", allow_pickle=False) as scores:
        assert set(scores.files) == set(fold.tune_stream_ids)
        assert all(scores[sid].shape == (8,) for sid in scores.files)
    assert read_submission(out / "predictions_tune.csv")[0].stream_id == fold.tune_stream_ids[0]
    with (out / "history.csv").open(newline="", encoding="utf-8") as handle:
        history = list(csv.DictReader(handle))
    assert [row["selected_checkpoint"] for row in history] == ["False", "True", "False"]
    assert all(float(row["train_loss"]) > 0 for row in history)
    assert [row["fp"] for row in json.loads((out / "threshold_trials.json").read_text())] == [2]


def test_nonempty_output_is_refused_before_data_access(training_case, tmp_path, monkeypatch):
    fold, protocol, config, calls = training_case
    out = tmp_path / "existing"
    out.mkdir()
    sentinel = out / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="new or empty"):
        training.run_training(fold, protocol, config, out)
    assert calls["prepare"] == []
    assert list(out.iterdir()) == [sentinel]
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_unavailable_explicit_cuda_fails_before_cache_or_output(training_case, tmp_path, monkeypatch):
    fold, protocol, config, calls = training_case
    config["training"]["device"] = "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out = tmp_path / "cuda_unavailable"
    with pytest.raises(RuntimeError, match="explicitly requested"):
        training.run_training(fold, protocol, config, out)
    assert calls["prepare"] == []
    assert not out.exists()


def test_cuda_initialization_precedes_peak_reset_and_data_io(training_case, tmp_path, monkeypatch):
    fold, protocol, config, calls = training_case
    out = tmp_path / "cuda_initialization_order"
    events = []

    class StopBeforeDataIO(RuntimeError):
        pass

    def initialize():
        assert not out.exists()
        events.append("init")

    def reset(device):
        assert device == torch.device("cuda:0")
        assert events == ["init"]
        events.append("reset")

    def stop(*args, **kwargs):
        assert events == ["init", "reset"]
        events.append("prepare")
        raise StopBeforeDataIO

    # No tensor allocation or real CUDA context is used by this ordering test.
    monkeypatch.setattr(training, "resolve_device", lambda value: torch.device("cuda:0"))
    monkeypatch.setattr(torch.cuda, "init", initialize)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(training, "prepare_stream_cache", stop)
    with pytest.raises(StopBeforeDataIO):
        training.run_training(fold, protocol, config, out)
    assert events == ["init", "reset", "prepare"]
    assert calls["prepare"] == []


@pytest.mark.parametrize("section,key,value", [
    ("training", "epochs", 0), ("training", "batch_size", 0),
    ("training", "max_windows_per_stream", 0), ("training", "learning_rate", float("nan")),
    ("training", "num_threads", 0), ("model", "input_size", 2),
    ("training", "device", "tpu"),
])
def test_invalid_config_stops_before_cache_or_output_writes(training_case, tmp_path, section, key, value):
    fold, protocol, config, calls = training_case
    config[section][key] = value
    out = tmp_path / "invalid"
    with pytest.raises(ValueError):
        training.run_training(fold, protocol, config, out)
    assert calls["prepare"] == []
    assert not out.exists()


def test_nonfinite_gradients_stop_before_optimizer_or_tune(training_case, tmp_path, monkeypatch):
    fold, protocol, config, calls = training_case
    real_model = training.FrameGRU

    def corrupt_gradients(**kwargs):
        model = real_model(**kwargs)
        next(model.parameters()).register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
        return model

    monkeypatch.setattr(training, "FrameGRU", corrupt_gradients)
    out = tmp_path / "bad_gradients"
    with pytest.raises(FloatingPointError, match="gradients"):
        training.run_training(fold, protocol, config, out,
                              processed_dir=tmp_path / "features", root=tmp_path / "raw")
    assert calls["predict"] == []
    assert not (out / "best.pt").exists()
    assert not (out / "run.json").exists()
