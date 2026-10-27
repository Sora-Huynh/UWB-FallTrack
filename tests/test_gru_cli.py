"""CLI contracts with fake trainers, checkpoints and stream loading; no raw data."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from uwb_falltrack.modeling import get_fold, load_protocol
from uwb_falltrack.model_configs.gru import CONFIG

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    filename = {"train_gru": "train.py", "predict_gru": "predict.py"}[name]
    spec = importlib.util.spec_from_file_location(
        f"test_cli_{name}", REPO_ROOT / "scripts" / "gru" / filename,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("args", [[], ["--smoke", "--full"], ["--full", "--epochs", "0"],
                                  ["--full", "--device", "tpu"]])
def test_training_requires_one_explicit_mode_before_loading_config(args, monkeypatch):
    cli = load_script("train_gru")
    monkeypatch.setattr(cli, "load_config", lambda *a: pytest.fail("Config must not load for invalid CLI arguments"))
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2


@pytest.mark.parametrize("mode,extra,epochs,cap", [
    ("--smoke", [], 2, 4), ("--full", [], 10, None),
    ("--smoke", ["--epochs", "3"], 3, 4),
])
def test_training_overrides_and_paths_are_forwarded(mode, extra, epochs, cap, tmp_path, monkeypatch, capsys):
    cli = load_script("train_gru")
    calls = []

    def train(fold, protocol, config, out_dir, **kwargs):
        calls.append((fold, protocol, config, out_dir, kwargs))
        return {"threshold": 0.35}

    monkeypatch.setattr(cli, "run_training", train)
    monkeypatch.setattr(cli, "resolve_device", lambda value: torch.device("cpu"))
    out = tmp_path / "mô_hình"
    raw, processed = tmp_path / "raw_missing", tmp_path / "cache_missing"
    assert cli.main([mode, "--fold", "0", "--out", str(out), "--data-root", str(raw),
                     "--processed-dir", str(processed), *extra]) == 0
    fold, protocol, config, path, kwargs = calls[0]
    assert fold == get_fold(0)
    assert config["training"]["epochs"] == epochs
    assert config["training"]["max_windows_per_stream"] == cap
    assert config["training"]["device"] == "auto"
    assert config["model"] == {"input_size": 528, "projection_size": 64, "hidden_size": 32}
    assert config["thresholds"] == [i / 20 for i in range(1, 20)]
    assert kwargs == {"processed_dir": processed, "root": raw}
    assert path == out and protocol == load_protocol()
    assert not raw.exists() and not processed.exists() and not out.exists()
    printed = capsys.readouterr().out
    assert printed.isascii()  # Windows consoles may use cp1252, even for Vietnamese paths.
    assert json.loads(printed)["mode"] == mode[2:]


@pytest.mark.parametrize("bad", [
    {"training": {"epochs": 0}}, {"training": {"learning_rate": float("nan")}},
    {"model": {"input_size": 12}}, {"thresholds": [0.5, 0.5]},
    {"training": {"clip_grad_norm": 1.0}}, ["not", "a", "mapping"],
    {"training": {"device": "tpu"}},
])
def test_invalid_yaml_config_stops_before_fold_or_trainer(bad, tmp_path, monkeypatch):
    cli = load_script("train_gru")
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    monkeypatch.setattr(cli, "get_fold", lambda *a: pytest.fail("Invalid config must stop before data work"))
    monkeypatch.setattr(cli, "run_training", lambda *a, **k: pytest.fail("Invalid config must not launch trainer"))
    assert cli.main(["--smoke", "--config", str(path)]) == 2


def test_yaml_unsafe_constructor_is_rejected(tmp_path, monkeypatch):
    cli = load_script("train_gru")
    path = tmp_path / "unsafe.yaml"
    path.write_text("!!python/object/apply:os.system ['echo must-not-run']", encoding="utf-8")
    monkeypatch.setattr(cli, "run_training", lambda *a, **k: pytest.fail("Unsafe YAML must not launch trainer"))
    assert cli.main(["--full", "--config", str(path)]) == 2


def test_default_output_directory_is_unique_and_uses_fold_and_mode():
    cli = load_script("train_gru")
    first, second = cli.default_output_dir(0, "smoke"), cli.default_output_dir(0, "smoke")
    assert first != second
    assert first.name.startswith("fold00_smoke_")
    assert not first.exists() and not second.exists()


@pytest.mark.parametrize("device", ["auto", "cpu", "cuda"])
def test_training_device_override_is_resolved_before_trainer(device, tmp_path, monkeypatch):
    cli = load_script("train_gru")
    config = copy.deepcopy(CONFIG)
    config["training"]["device"] = "cpu"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    calls = []

    def resolve(value):
        calls.append(("resolve", value))
        return torch.device("cuda:0" if value == "cuda" else "cpu")

    def train(fold, protocol, selected_config, out_dir, **kwargs):
        calls.append(("train", selected_config["training"]["device"]))
        return {}

    monkeypatch.setattr(cli, "resolve_device", resolve)
    monkeypatch.setattr(cli, "run_training", train)
    assert cli.main(["--full", "--config", str(config_path), "--device", device]) == 0
    assert calls == [("resolve", device), ("train", device)]


def test_training_unavailable_device_stops_before_fold_output_or_data(tmp_path, monkeypatch):
    cli = load_script("train_gru")
    out = tmp_path / "must_not_exist"

    def resolve(value):
        assert value == "cuda"
        raise ValueError("CUDA is unavailable")

    monkeypatch.setattr(cli, "resolve_device", resolve)
    monkeypatch.setattr(cli, "get_fold", lambda *a: pytest.fail("Unavailable device must stop before fold/data work"))
    monkeypatch.setattr(cli, "run_training", lambda *a, **k: pytest.fail("Unavailable GPU must not launch trainer"))
    assert cli.main(["--full", "--device", "cuda", "--out", str(out)]) == 2
    assert not out.exists()


@pytest.fixture
def fake_run(tmp_path):
    fold = get_fold(0)
    config = copy.deepcopy(CONFIG)
    run = {"fold_id": 0, "roles": fold.to_dict(), "protocol": load_protocol(),
           "effective_config": config, "threshold": 0.37, "best_epoch": 2}
    (tmp_path / "run.json").write_text(json.dumps(run), encoding="utf-8")
    checkpoint = {"state_dict": {}, "model_config": config["model"], "fold_id": 0,
                  "epoch": 2, "threshold": 0.37, "pos_weight": 4.0}
    return tmp_path, fold, run, checkpoint


@pytest.mark.parametrize("role", ["tune", "test"])
@pytest.mark.parametrize("device_arg,resolved_device,old_config", [
    (None, "cpu", False), ("cuda", "cuda:0", False), ("cpu", "cpu", True),
])
def test_prediction_uses_only_requested_role_and_frozen_threshold(
    role, device_arg, resolved_device, old_config, fake_run, monkeypatch, capsys,
):
    cli = load_script("predict_gru")
    path, fold, run, checkpoint = fake_run
    ids = fold.stream_ids(role)
    prepared, loaded, evaluated, torch_loads = [], [], [], []
    device_requests = []
    stats = {"mean": np.zeros(6), "std": np.ones(6)}
    if old_config:
        run["effective_config"]["training"].pop("device")
        (path / "run.json").write_text(json.dumps(run), encoding="utf-8")

    def resolve(value):
        device_requests.append(value)
        return torch.device(resolved_device)

    def checkpoint_load(file, **kwargs):
        torch_loads.append((file, kwargs))
        return checkpoint

    def norm_load(file, *, fold):
        assert file == path / "norm_stats.npz" and fold.fold_id == 0
        return stats

    def prepare(sid, processed_dir, **kwargs):
        assert sid in ids
        prepared.append(sid)

    def load(selected_fold, sid, selected_stats, **kwargs):
        assert selected_fold == fold and selected_stats is stats
        assert kwargs["role"] == role and sid in ids
        loaded.append(sid)
        return SimpleNamespace(stream_id=sid, n_frames=7)

    class FakeModel:
        def __init__(self, **kwargs):
            assert kwargs == checkpoint["model_config"]

        def load_state_dict(self, state, strict):
            assert state == {} and strict is True

        def eval(self):
            return self

    def predict(model, stream, selected_stats, protocol, **kwargs):
        assert selected_stats is stats and protocol == run["protocol"]
        assert kwargs == {"batch_size": 4, "device": torch.device(resolved_device)}
        return np.linspace(0.1, 0.8, stream.n_frames, dtype=np.float32)

    def evaluate(probabilities, hi, protocol, **kwargs):
        evaluated.append((set(probabilities), hi))
        assert hi == checkpoint["threshold"] and protocol == run["protocol"]
        return {"n_streams": len(ids), "fp": 0}, []

    monkeypatch.setattr(cli.torch, "load", checkpoint_load)
    monkeypatch.setattr(cli, "resolve_device", resolve)
    monkeypatch.setattr(cli, "load_norm_stats", norm_load)
    monkeypatch.setattr(cli, "prepare_stream_cache", prepare)
    monkeypatch.setattr(cli, "load_fold_stream", load)
    monkeypatch.setattr(cli, "FrameGRU", FakeModel)
    monkeypatch.setattr(cli, "predict_stream_probs", predict)
    monkeypatch.setattr(cli, "evaluate_stream_probs", evaluate)
    args = ["--run-dir", str(path), "--role", role]
    if device_arg is not None:
        args.extend(["--device", device_arg])
    assert cli.main(args) == 0
    assert device_requests == [device_arg if device_arg is not None else "auto"]
    assert prepared == loaded == list(ids)
    assert evaluated == [(set(ids), 0.37)]
    assert torch_loads == [(path / "best.pt", {"map_location": "cpu", "weights_only": True})]
    manifest = json.loads((path / f"{role}_manifest.json").read_text(encoding="utf-8"))
    assert manifest["stream_ids"] == list(ids)
    assert manifest["n_frames"] == {sid: 7 for sid in ids}
    assert manifest["n_predictions"] == 0 and manifest["threshold"] == 0.37
    assert manifest["device"] == resolved_device
    assert manifest["device_requested"] == (device_arg if device_arg is not None else "auto")
    assert (path / f"predictions_{role}.csv").read_text(encoding="utf-8").strip() == "stream_id,t_start,t_end,score,t_alarm"
    with np.load(path / f"{role}_scores.npz") as scores:
        assert set(scores.files) == set(ids)
    printed = capsys.readouterr().out
    assert printed.isascii()
    assert json.loads(printed)["role"] == role


@pytest.mark.parametrize("args", [[], ["--role", "fit"], ["--role", "val"], ["--role", "test", "--role", "val"],
                                  ["--role", "test", "--device", "tpu"]])
def test_prediction_requires_explicit_tune_or_test_role(args, tmp_path, monkeypatch):
    cli = load_script("predict_gru")
    monkeypatch.setattr(cli.torch, "load", lambda *a, **k: pytest.fail("Invalid arguments must not load checkpoint"))
    with pytest.raises(SystemExit) as error:
        cli.main(["--run-dir", str(tmp_path), *args])
    assert error.value.code == 2


@pytest.mark.parametrize("bad", ["threshold", "fold", "protocol"])
def test_invalid_saved_selection_stops_before_norm_or_cache(bad, fake_run, monkeypatch):
    cli = load_script("predict_gru")
    path, fold, run, checkpoint = fake_run
    checkpoint = copy.deepcopy(checkpoint)
    if bad == "threshold":
        checkpoint["threshold"] = float("nan")
    elif bad == "fold":
        checkpoint["fold_id"] = 1
    else:
        run["protocol"]["window"]["stride_frames"] = 1
        (path / "run.json").write_text(json.dumps(run), encoding="utf-8")
    monkeypatch.setattr(cli.torch, "load", lambda *a, **k: checkpoint)
    monkeypatch.setattr(cli, "resolve_device", lambda value: torch.device("cpu"))
    monkeypatch.setattr(cli, "load_norm_stats", lambda *a, **k: pytest.fail("Invalid checkpoint must stop before stats"))
    monkeypatch.setattr(cli, "prepare_stream_cache", lambda *a, **k: pytest.fail("Invalid checkpoint must stop before cache"))
    assert cli.main(["--run-dir", str(path), "--role", "test"]) == 2


def test_prediction_unavailable_device_stops_before_checkpoint_or_data(tmp_path, monkeypatch):
    cli = load_script("predict_gru")

    def resolve(value):
        assert value == "cuda"
        raise ValueError("CUDA is unavailable")

    monkeypatch.setattr(cli, "resolve_device", resolve)
    monkeypatch.setattr(cli.torch, "load", lambda *a, **k: pytest.fail("Unavailable device must stop before checkpoint"))
    monkeypatch.setattr(cli, "prepare_stream_cache", lambda *a, **k: pytest.fail("Unavailable device must stop before cache"))
    assert cli.main(["--run-dir", str(tmp_path), "--role", "test", "--device", "cuda"]) == 2
