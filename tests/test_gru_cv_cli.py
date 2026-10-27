"""Sequential CV orchestration with fake child processes, never model training."""
from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from uwb_falltrack.modeling import get_fold, load_protocol

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location(
        "test_cli_gru_cv", REPO_ROOT / "scripts" / "gru" / "cv.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_environment(cli, monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "resolve_device", lambda device: torch.device("cuda:0"))
    monkeypatch.setattr(cli, "source_provenance", lambda: {"files": {}, "sha256": "fixture"})
    monkeypatch.setattr(cli, "verify_source", lambda source: None)

    def validate(record, cv, fold):
        assert cv["config"]["training"]["max_windows_per_stream"] is None
        assert record["roles"] == fold.to_dict()
        return {"test_f1_mean": .25, "artifact_sha256": {}, "threshold": .5, "best_epoch": 1}

    monkeypatch.setattr(cli, "validate_completed_fold", validate)

    def aggregate(out_dir, **kwargs):
        state = json.loads((out_dir / "cv_run.json").read_text(encoding="utf-8"))
        assert state["status"] == "aggregating"
        assert all(row["status"] == "completed" for row in state["folds"])
        calls.append("aggregate")
        return {"report": {"ranking_score": {"f1_mean": .25}}, "folds": []}

    monkeypatch.setattr(cli, "aggregate_oof", aggregate)
    return calls


def test_runs_exactly_13_train_then_frozen_test_with_logs_outside_fold(tmp_path, monkeypatch):
    cli = load_script()
    calls = fake_environment(cli, monkeypatch)
    out = tmp_path / "cv"

    class Process:
        def __init__(self, command, **kwargs):
            state = json.loads((out / "cv_run.json").read_text(encoding="utf-8"))
            index = len(calls) // 2
            is_train = len(calls) % 2 == 0
            calls.append(command)
            assert command[:3] == [cli.sys.executable, "-X", "utf8"]
            expected_script = "train.py" if is_train else "predict.py"
            assert Path(command[3]) == REPO_ROOT / "scripts" / "gru" / expected_script
            assert "shell" not in kwargs
            assert "--device" in command and command[command.index("--device") + 1] == "cuda"
            assert kwargs["encoding"] == "utf-8"
            assert kwargs["stdout"].name.startswith(str(out / "logs"))
            assert state["folds"][index]["status"] == ("training" if is_train else "predicting")
            assert state["current_fold_id"] == index
            assert state["current_phase"] == ("training" if is_train else "predicting")
            if is_train:
                assert command[command.index("--fold") + 1] == str(index)
                assert "--full" in command and "--smoke" not in command
                assert command[command.index("--epochs") + 1] == "10"
                run_dir = Path(command[command.index("--out") + 1])
                assert not run_dir.exists()  # No log may make the trainer directory nonempty.
                snapshot = yaml.safe_load(Path(command[command.index("--config") + 1]).read_text(encoding="utf-8"))
                assert snapshot == state["config"]
                assert snapshot["training"]["epochs"] == 10
                assert snapshot["training"]["max_windows_per_stream"] is None
            else:
                assert command[command.index("--role") + 1] == "test"
                assert Path(command[command.index("--run-dir") + 1]).name == f"fold_{index:02d}"
            kwargs["stdout"].write('{"fake":true}\n')
            self.stderr = io.StringIO("fixture progress\n")

        def wait(self):
            return 0

    monkeypatch.setattr(cli.subprocess, "Popen", Process)
    assert cli.main(["--out", str(out)]) == 0
    assert len(calls) == 27 and calls[-1] == "aggregate"
    state = json.loads((out / "cv_run.json").read_text(encoding="utf-8"))
    assert state["status"] == "completed" and state["fold_ids"] == list(range(13))
    assert len(state["folds"]) == 13
    assert len(list((out / "logs").glob("*.log"))) == 26


def test_child_failure_is_persisted_and_stops_before_prediction_or_aggregation(tmp_path, monkeypatch):
    cli = load_script()
    calls = fake_environment(cli, monkeypatch)

    class FailedProcess:
        def __init__(self, command, **kwargs):
            calls.append(command)
            self.stderr = io.StringIO("fixture error\n")

        def wait(self):
            return 7

    monkeypatch.setattr(cli.subprocess, "Popen", FailedProcess)
    out = tmp_path / "failed"
    assert cli.main(["--out", str(out)]) == 2
    state = json.loads((out / "cv_run.json").read_text(encoding="utf-8"))
    assert len(calls) == 1
    assert state["status"] == state["folds"][0]["status"] == "failed"
    assert all(row["status"] == "pending" for row in state["folds"][1:])
    assert "code 7" in state["error"]


def test_device_or_config_failure_does_not_create_output(tmp_path, monkeypatch):
    cli = load_script()
    out = tmp_path / "not_created"
    monkeypatch.setattr(cli, "resolve_device", lambda value: (_ for _ in ()).throw(RuntimeError("CUDA unavailable")))
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **k: pytest.fail("No child may start"))
    assert cli.main(["--out", str(out)]) == 2
    assert not out.exists()
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("training: {batch_size: 0}", encoding="utf-8")
    monkeypatch.setattr(cli, "resolve_device", lambda *a: pytest.fail("Invalid config must fail first"))
    assert cli.main(["--out", str(out), "--config", str(invalid)]) == 2
    assert not out.exists()


def test_existing_output_is_preserved_and_resume_requires_out(tmp_path, monkeypatch):
    cli = load_script()
    fake_environment(cli, monkeypatch)
    marker = tmp_path / "user_file.txt"
    marker.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **k: pytest.fail("Existing output must not run"))
    assert cli.main(["--out", str(tmp_path)]) == 2
    assert marker.read_text(encoding="utf-8") == "keep"
    with pytest.raises(SystemExit):
        cli.main(["--resume"])


@pytest.mark.parametrize("changed", ["source", "snapshot_config"])
def test_source_or_snapshot_change_between_train_and_test_stops_without_test(changed, tmp_path, monkeypatch):
    cli = load_script()
    calls = fake_environment(cli, monkeypatch)
    checks = []

    def verify(source):
        checks.append(1)
        if len(checks) == 2 and changed == "source":
            raise ValueError("Source changed")

    monkeypatch.setattr(cli, "verify_source", verify)

    class Process:
        def __init__(self, command, **kwargs):
            calls.append(command)
            if changed == "snapshot_config":
                snapshot = Path(command[command.index("--config") + 1])
                config = yaml.safe_load(snapshot.read_text(encoding="utf-8"))
                config["training"]["epochs"] = 1
                snapshot.write_text(yaml.safe_dump(config), encoding="utf-8")
            self.stderr = io.StringIO("")

        def wait(self):
            return 0

    monkeypatch.setattr(cli.subprocess, "Popen", Process)
    out = tmp_path / "source_changed"
    assert cli.main(["--out", str(out)]) == 2
    assert len(calls) == 1


def test_resume_skips_completed_folds_only_after_verification(tmp_path, monkeypatch):
    cli = load_script()
    calls = fake_environment(cli, monkeypatch)
    protocol = load_protocol()
    config = cli.load_settings(cli.DEFAULT_CONFIG, protocol, 10, "cuda")
    config_path = tmp_path / "config_snapshot.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    state = {"config": config, "protocol": protocol, "fold_ids": list(range(13)), "folds": [],
             "data_root": str(cli.DATA_ROOT.resolve()), "processed_dir": str(cli.PROCESSED_DIR.resolve()),
             "config_snapshot": str(config_path), "source_provenance": {"files": {}}}
    for index in range(13):
        fold = get_fold(index)
        prefix = tmp_path / "logs" / f"fold_{index:02d}"
        state["folds"].append({"fold_id": index, "roles": fold.to_dict(), "status": "completed",
                               "run_dir": str(tmp_path / f"fold_{index:02d}"),
                               "train_stdout": str(prefix) + "_train.stdout.json",
                               "train_stderr": str(prefix) + "_train.stderr.log",
                               "test_stdout": str(prefix) + "_test.stdout.json",
                               "test_stderr": str(prefix) + "_test.stderr.log"})
    (tmp_path / "cv_run.json").write_text(json.dumps(state), encoding="utf-8")
    verified = []
    monkeypatch.setattr(cli, "validate_completed_fold", lambda record, cv, fold: verified.append(fold.fold_id))
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **k: pytest.fail("Completed verified folds must be skipped"))
    assert cli.main(["--out", str(tmp_path), "--resume"]) == 0
    assert verified == list(range(13)) and calls == ["aggregate"]


def test_completed_fold_validation_detects_role_config_and_artifact_changes(tmp_path, monkeypatch):
    cli = load_script()
    fold = get_fold(0)
    config = cli.load_settings(cli.DEFAULT_CONFIG, load_protocol(), 10, "cuda")
    cv = {"config": config, "protocol": load_protocol(), "epochs": 10}
    record = {"run_dir": str(tmp_path)}
    run = {"fold_id": 0, "roles": fold.to_dict(), "effective_config": config,
           "protocol": cv["protocol"], "threshold": .5, "best_epoch": 2}
    manifest = {"fold_id": 0, "role": "test", "stream_ids": ["train_00"], "threshold": .5,
                "checkpoint_epoch": 2, "protocol": cv["protocol"], "n_frames": {"train_00": 4}}
    report = {"primary": {"tp": 1, "fp": 0, "fn": 0}, "ranking_score": {"f1_mean": 1.0}}
    for name, value in (("run.json", run), ("test_manifest.json", manifest), ("test_report.json", report)):
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    for name in ("best.pt", "norm_stats.npz", "predictions_test.csv", "history.csv",
                 "threshold_trials.json", "tune_report.json"):
        (tmp_path / name).write_text("fixture", encoding="utf-8")
    np.savez(tmp_path / "test_scores.npz", train_00=np.zeros(4))
    checkpoint = {"fold_id": 0, "model_config": config["model"], "threshold": .5, "epoch": 2}
    monkeypatch.setattr(torch, "load", lambda *a, **k: checkpoint)
    monkeypatch.setattr(cli, "load_norm_stats", lambda *a, **k: {})
    validated = cli.validate_completed_fold(record, cv, fold)
    assert validated["test_f1_mean"] == 1.0
    record.update(validated)
    assert cli.validate_completed_fold(record, cv, fold) == validated
    (tmp_path / "test_report.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="artifacts changed"):
        cli.validate_completed_fold(record, cv, fold)


def test_source_inventory_rejects_added_file_without_calling_git(tmp_path, monkeypatch):
    cli = load_script()
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    source = tmp_path / "src" / "example.py"
    source.parent.mkdir()
    source.write_text("value = 1\n", encoding="utf-8")
    provenance = {"files": {"src/example.py": cli._sha(source)}}
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: pytest.fail("Verification must not run Git"))
    cli.verify_source(provenance)
    (source.parent / "new_module.py").write_text("value = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inventory changed"):
        cli.verify_source(provenance)
