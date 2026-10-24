"""Lightweight CLI checks: explicit TRAIN selection and metadata-only preflight."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from yaml import YAMLError

from uwb_falltrack import modeling
from uwb_falltrack.io import stream_path


REPO_ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_cli_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def raw_headers(tmp_path):
    """Create empty-on-disk HDF5 datasets; signal arrays are never materialized."""
    root = tmp_path / "raw"
    for index, sid in enumerate(modeling.TRAIN_STREAM_IDS):
        path = stream_path(sid, root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle.create_dataset("cir", shape=(3, 32 + index, 368), dtype="float32")
            handle.create_dataset("t", shape=(32 + index,), dtype="float64")
    return root


def test_checker_reads_only_train_headers_and_missing_cache_is_nonfatal(raw_headers, tmp_path, monkeypatch, capsys):
    cli = load_script("check_modeling_protocol")
    seen = []
    opened = []
    real_validate = modeling.validate_raw_stream
    real_h5_file = h5py.File

    def validate(stream_id, root):
        assert stream_id.startswith("train_")
        seen.append(stream_id)
        return real_validate(stream_id, root=root)

    def no_array_load(*args, **kwargs):
        pytest.fail("Metadata-only checker must not load NumPy cache arrays.")

    def header_only_file(path, *args, **kwargs):
        assert Path(path).parent == raw_headers / "streams" / "train"
        opened.append(Path(path))
        return real_h5_file(path, *args, **kwargs)

    def no_dataset_read(*args, **kwargs):
        pytest.fail("Metadata-only checker must not read HDF5 dataset values.")

    monkeypatch.setattr(cli, "validate_raw_stream", validate)
    monkeypatch.setattr(np, "load", no_array_load)
    monkeypatch.setattr(h5py, "File", header_only_file)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", no_dataset_read)
    # The fixture has no val directory: accidental val access would also fail.
    assert cli.main(["--fold", "0", "--data-root", str(raw_headers),
                     "--processed-dir", str(tmp_path / "missing")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert seen == list(modeling.TRAIN_STREAM_IDS)
    assert opened == [stream_path(sid, root=raw_headers) for sid in modeling.TRAIN_STREAM_IDS]
    assert result["mode"] == "metadata_only"
    assert result["protocol_valid"] is True
    assert result["ready_for_training"] is False
    assert result["missing_caches"] == list(modeling.TRAIN_STREAM_IDS)
    assert result["raw_streams"][0]["shape"] == [3, 32, 368]
    assert len(result["raw_streams"]) == 13
    assert not (tmp_path / "missing").exists()


def test_checker_does_not_certify_training_from_file_presence(raw_headers, tmp_path, capsys):
    cli = load_script("check_modeling_protocol")
    processed = tmp_path / "processed"
    processed.mkdir()
    for sid in modeling.TRAIN_STREAM_IDS:
        # Presence alone is deliberately insufficient: these files are not valid caches.
        (processed / f"{sid}.npy").touch()
        (processed / f"{sid}.json").write_text("{}", encoding="utf-8")
    assert cli.main(["--data-root", str(raw_headers), "--processed-dir", str(processed)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["missing_caches"] == []
    assert result["missing_cache_metadata"] == []
    assert result["ready_for_training"] is False


def test_checker_invalid_fold_stops_before_raw_io(monkeypatch, capsys):
    cli = load_script("check_modeling_protocol")
    monkeypatch.setattr(cli, "validate_raw_stream", lambda *a, **kw: pytest.fail("Unexpected raw I/O."))
    assert cli.main(["--fold", "13"]) == 2
    captured = capsys.readouterr()
    assert "failed" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_checker_missing_raw_is_a_clean_error(tmp_path, capsys):
    cli = load_script("check_modeling_protocol")
    assert cli.main(["--data-root", str(tmp_path / "missing")]) == 2
    captured = capsys.readouterr()
    assert "failed" in captured.err
    assert "Traceback" not in captured.err


def test_checker_invalid_protocol_is_a_clean_error(monkeypatch, capsys):
    cli = load_script("check_modeling_protocol")

    def fail():
        raise YAMLError("Malformed modeling protocol")

    monkeypatch.setattr(cli, "load_protocol", fail)
    monkeypatch.setattr(cli, "validate_raw_stream", lambda *a, **kw: pytest.fail("Unexpected raw I/O."))
    assert cli.main([]) == 2
    captured = capsys.readouterr()
    assert "Malformed modeling protocol" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("bad_id", ["val_00", "test_00", "train_13", "train_0", "../train_00"])
def test_preparer_validates_entire_selection_before_io(tmp_path, monkeypatch, capsys, bad_id):
    cli = load_script("prepare_modeling")
    destination = tmp_path / "must_not_exist"
    monkeypatch.setattr(cli, "prepare_stream_cache", lambda *a, **kw: pytest.fail("No cache may be prepared."))
    assert cli.main(["--streams", "train_00", bad_id, "--processed-dir", str(destination)]) == 2
    captured = capsys.readouterr()
    assert "failed" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""
    assert not destination.exists()


def test_preparer_rejects_duplicate_ids_before_io(monkeypatch, capsys):
    cli = load_script("prepare_modeling")
    monkeypatch.setattr(cli, "prepare_stream_cache", lambda *a, **kw: pytest.fail("No cache may be prepared."))
    assert cli.main(["--streams", "train_00", "train_00"]) == 2
    assert "unique" in capsys.readouterr().err


@pytest.mark.parametrize("selection", [[], ["--all-train", "--streams", "train_00"]])
def test_preparer_requires_one_explicit_selection(selection):
    cli = load_script("prepare_modeling")
    with pytest.raises(SystemExit) as error:
        cli.main(selection)
    assert error.value.code == 2


@pytest.mark.parametrize("overwrite", [False, True])
def test_preparer_all_train_passes_only_train_ids_and_requested_paths(tmp_path, monkeypatch, capsys, overwrite):
    cli = load_script("prepare_modeling")
    calls = []
    root = tmp_path / "raw"
    processed = tmp_path / "processed"

    def prepare(stream_id, processed_dir, *, root, overwrite):
        calls.append((stream_id, processed_dir, root, overwrite))
        return processed_dir / f"{stream_id}.npy"

    monkeypatch.setattr(cli, "prepare_stream_cache", prepare)
    args = ["--all-train", "--data-root", str(root), "--processed-dir", str(processed)]
    if overwrite:
        args.append("--overwrite")
    assert cli.main(args) == 0
    assert calls == [(sid, processed, root, overwrite) for sid in modeling.TRAIN_STREAM_IDS]
    result = json.loads(capsys.readouterr().out)
    assert [row["stream_id"] for row in result["streams"]] == list(modeling.TRAIN_STREAM_IDS)
    assert result["normalization_fitted"] is False
    assert not processed.exists()  # CLI delegates writing entirely to the helper.


def test_preparer_reports_io_error_without_traceback(monkeypatch, capsys):
    cli = load_script("prepare_modeling")

    def fail(*args, **kwargs):
        raise FileNotFoundError("TRAIN input missing")

    monkeypatch.setattr(cli, "prepare_stream_cache", fail)
    assert cli.main(["--streams", "train_02"]) == 2
    captured = capsys.readouterr()
    assert "TRAIN input missing" in captured.err
    assert "Traceback" not in captured.err
