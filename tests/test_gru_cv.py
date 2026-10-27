"""Synthetic thirteen-fold artifact tests; no challenge data or training."""
from __future__ import annotations

import copy
import csv
import json

import h5py
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from abc2027.evaluate import evaluate, validate_predictions
from uwb_falltrack.models.gru import cv
from uwb_falltrack.models.gru.training import _effective_config
from uwb_falltrack.modeling import get_fold, load_protocol, save_norm_stats
from uwb_falltrack.models.gru import FrameGRU
from uwb_falltrack.postprocess import events_from_probs
from uwb_falltrack.submission import Prediction, write_submission


def _json(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _make_case(tmp_path, epochs=10, device="cuda", resolved="cuda:0"):
    out, root = tmp_path / "cv", tmp_path / "raw"
    out.mkdir()
    (root / "streams" / "train").mkdir(parents=True)
    protocol = copy.deepcopy(load_protocol())
    protocol["window"] = {"length_frames": 100, "stride_frames": 50}
    protocol["postprocess"].update(smooth_frames=1, lo_ratio=1, merge_gap_s=0, min_len_s=.02)
    config = _effective_config({
        "model": {"input_size": 528, "projection_size": 2, "hidden_size": 2},
        "training": {"epochs": epochs, "max_windows_per_stream": None, "device": device},
        "thresholds": [.4, .6],
    }, protocol)
    ground = [
        {"stream_id": "train_00", "t_start": 1, "t_end": 2, "ignore": False},
        {"stream_id": "train_00", "t_start": 1.5, "t_end": 2.5, "ignore": True},
        *[{"stream_id": "train_01", "t_start": start, "t_end": start + 1, "ignore": False}
          for start in (1, 3, 5)],
        {"stream_id": "train_02", "t_start": 2, "t_end": 3, "ignore": True},
    ]
    with (root / "streams_events.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stream_id", "t_start", "t_end", "quality", "needs_review", "ignore"])
        for row in ground:
            writer.writerow([row["stream_id"], row["t_start"], row["t_end"],
                             "low" if row["ignore"] else "normal", "false", "false"])
        writer.writerow(["val_00", "must-not-parse", "must-not-parse", "low", "bad", "bad"])
    state = FrameGRU(**config["model"]).state_dict()
    cv_folds = []
    for index in range(13):
        fold = get_fold(index)
        sid = fold.test_stream_id
        folder = out / f"fold_{index:02d}"
        folder.mkdir()
        n = 400 + 2 * index
        with h5py.File(root / "streams" / "train" / f"stream_{index:02d}.h5", "w") as handle:
            handle.create_dataset("cir", shape=(3, n, 368), dtype="float32")
            handle.create_dataset("t", shape=(n,), dtype="float64")
        scores = np.zeros(n, dtype=np.float32)
        if index == 0:
            scores[50:100] = .9
        elif index == 2:
            scores[100:150] = .9  # Flagged event: no FP, even with a positive prediction.
        events = [Prediction(stream_id=sid, **event)
                  for event in events_from_probs(scores, .6, **{
                      "smooth": 1, "lo_ratio": 1, "merge_gap_s": 0, "min_len_s": .02, "rate_hz": 50,
                  })]
        write_submission(events, folder / "predictions_test.csv")
        predictions = validate_predictions(folder / "predictions_test.csv", {sid: n / 50})
        report = evaluate([event for event in ground if event["stream_id"] == sid], predictions, {sid: n / 50})
        _json(folder / "test_report.json", report)
        np.savez_compressed(folder / "test_scores.npz", **{sid: scores})
        stats = {
            "mean": np.zeros(6, dtype=np.float32), "std": np.ones(6, dtype=np.float32),
            "fold_id": index, "fit_stream_ids": list(fold.fit_stream_ids),
            "channels": protocol["feature"]["channels"], "count_per_channel": 88 * n,
            "cache_fingerprints": {key: "a" * 64 for key in fold.fit_stream_ids},
        }
        save_norm_stats(stats, folder / "norm_stats.npz")
        tune_metrics = {"ranking_score": {"f1_mean": 1.0},
                        "by_theta": {"0.3": {"tp": 1, "fp": 0, "fn": 0}}}
        run = {
            "analysis_mode": "single_fold_gru_fit_tune", "fold_id": index, "roles": fold.to_dict(),
            "protocol": protocol, "effective_config": config, "best_epoch": 1, "threshold": .6,
            "tune_metrics": tune_metrics, "runtime": {"device": resolved},
            "data_guard": {"train_only": True, "outer_test_accessed": False, "validation_accessed": False},
            "smoke_limit": {"is_capped": False, "max_windows_per_stream": None},
            "normalization_provenance": {
                key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in stats.items()
            },
        }
        _json(folder / "run.json", run)
        torch.save({"state_dict": state, "model_config": config["model"], "fold_id": index,
                    "epoch": 1, "threshold": .6, "pos_weight": 1.0}, folder / "best.pt")
        history = [
            {"epoch": epoch, "threshold": .6, "tune_f1_mean": 1.0, "tune_tp": 1, "tune_fp": 0,
             "tune_fn": 0, "selected_checkpoint": epoch == 1}
            for epoch in range(1, epochs + 1)
        ]
        with (folder / "history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        _json(folder / "threshold_trials.json", [
            {"threshold": threshold, "f1_mean": 1.0, "tp": 1, "fp": 0, "fn": 0}
            for threshold in config["thresholds"]
        ])
        _json(folder / "test_manifest.json", {
            "schema_version": 1, "fold_id": index, "role": "test", "stream_ids": [sid],
            "n_frames": {sid: n}, "n_predictions": len(predictions), "threshold": .6,
            "threshold_source": cv.THRESHOLD_SOURCE, "checkpoint_epoch": 1,
            "checkpoint": str((folder / "best.pt").resolve()),
            "normalization": str((folder / "norm_stats.npz").resolve()), "protocol": protocol,
            "artifacts": {key: str((folder / filename).resolve()) for key, filename in (
                ("predictions", "predictions_test.csv"), ("report", "test_report.json"),
                ("scores", "test_scores.npz"), ("manifest", "test_manifest.json"),
            )},
        })
        cv_folds.append({"fold_id": index, "roles": fold.to_dict(), "status": "completed",
                         "run_dir": str(folder.resolve())})
    _json(out / "cv_run.json", {"epochs": epochs, "resolved_device": resolved,
                               "fold_ids": list(range(13)), "protocol": protocol,
                               "config": config, "folds": cv_folds, "source_provenance": {"sha": "frozen"}})
    return out, root


@pytest.fixture
def case(tmp_path):
    return _make_case(tmp_path)


def test_oof_pools_counts_not_mean_fold_f1_and_retains_zero_event_streams(case, monkeypatch):
    out, root = case

    def forbid_dataset_values(*args, **kwargs):
        raise AssertionError("OOF must use HDF5 headers only")

    monkeypatch.setattr(h5py.Dataset, "__getitem__", forbid_dataset_values)
    result = cv.aggregate_oof(out, root=root)

    assert result["n_folds"] == 13 and result["epochs"] == 10
    assert result["stream_ids"] == [f"train_{i:02d}" for i in range(13)]
    assert result["n_predictions"] == 2
    assert result["report"]["primary"]["tp"] == 1
    assert result["report"]["primary"]["fp"] == 0
    assert result["report"]["primary"]["fn"] == 3
    assert result["report"]["primary"]["n_ignored_predictions"] == 1
    assert result["report"]["primary"]["n_ignored_ground_truth"] == 2
    assert result["report"]["ranking_score"]["f1_mean"] == pytest.approx(.4)
    mean_fold = np.mean([fold["f1_mean"] for fold in result["folds"]])
    assert mean_fold == pytest.approx(1 / 13)
    assert result["report"]["ranking_score"]["f1_mean"] != pytest.approx(mean_fold)
    assert result["data_guard"]["oof_threshold_tuning"] is False
    assert result["source_provenance"] == {"sha": "frozen"}
    assert all(row["csv_roundtrip_verified"] for row in result["folds"])
    assert len(result["n_frames"]) == 13
    assert result["folds"][1]["n_predictions"] == 0
    assert _read(out / "oof_report.json") == result["report"]
    manifest = _read(out / "oof_manifest.json")
    assert manifest["stream_ids"] == result["stream_ids"] and manifest["n_frames"] == result["n_frames"]
    with np.load(out / "oof_scores.npz", allow_pickle=False) as scores:
        assert scores.files == result["stream_ids"]
        assert scores["train_01"].shape == (402,)
        assert not scores["train_01"].any()
    predictions = validate_predictions(out / "oof_predictions.csv",
                                       {sid: n / 50 for sid, n in result["n_frames"].items()})
    assert {prediction["stream_id"] for prediction in predictions} == {"train_00", "train_02"}
    with (out / "fold_summary.csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 13


def test_identical_positive_epoch_override_is_supported(tmp_path):
    out, root = _make_case(tmp_path, epochs=2)
    assert cv.aggregate_oof(out, root=root)["epochs"] == 2


@pytest.mark.parametrize("device,resolved", [("cpu", "cpu"), ("auto", "cpu"), ("auto", "cuda:0")])
def test_explicit_cpu_and_uniform_auto_devices_are_supported(tmp_path, device, resolved):
    out, root = _make_case(tmp_path, epochs=1, device=device, resolved=resolved)
    assert cv.aggregate_oof(out, root=root)["resolved_device"] == resolved


def test_auto_folds_cannot_mix_resolved_cpu_and_gpu(tmp_path):
    out, root = _make_case(tmp_path, epochs=1, device="auto", resolved="cpu")
    path = out / "fold_12" / "run.json"
    run = _read(path)
    run["runtime"]["device"] = "cuda:0"
    _json(path, run)
    with pytest.raises(ValueError, match="same resolved device"):
        cv.aggregate_oof(out, root=root)


def test_cv_manifest_resolved_device_must_match_folds(case):
    out, root = case
    state = _read(out / "cv_run.json")
    state["resolved_device"] = "cpu"
    _json(out / "cv_run.json", state)
    with pytest.raises(ValueError, match="resolved_device disagrees"):
        cv.aggregate_oof(out, root=root)


def test_missing_fold_is_rejected_before_raw_access(case):
    out, root = case
    (out / "fold_12").rename(out / "not_a_fold")
    with pytest.raises(ValueError, match="exactly thirteen"):
        cv.aggregate_oof(out, root=root / "missing")
    assert not (out / "oof_report.json").exists()


def test_unexpected_extra_fold_is_rejected(case):
    out, root = case
    (out / "fold_13").mkdir()
    with pytest.raises(ValueError, match="unexpected"):
        cv.aggregate_oof(out, root=root)


@pytest.mark.parametrize("mutation,message", [
    ("duplicate_stream", "only train_12"),
    ("fold_identity", "fold identity"),
    ("threshold", "threshold/checkpoint"),
    ("threshold_source", "threshold/checkpoint"),
    ("config", "identical protocol and configuration"),
    ("epochs", "history must cover"),
    ("cap", "all fit windows"),
    ("protocol", "identical protocol and configuration"),
    ("normalizer", "normalization mean"),
    ("wrong_report", "CSV roundtrip changed fp"),
    ("incomplete_cv", "incomplete or mismatched"),
])
def test_incompatible_or_leaking_fold_metadata_is_rejected(case, mutation, message):
    out, root = case
    folder = out / "fold_12"
    run_path, manifest_path = folder / "run.json", folder / "test_manifest.json"
    run, manifest = _read(run_path), _read(manifest_path)
    if mutation == "duplicate_stream":
        manifest["stream_ids"] = ["train_00"]
    elif mutation == "fold_identity":
        manifest["fold_id"] = 0
    elif mutation == "threshold":
        manifest["threshold"] = .4
    elif mutation == "threshold_source":
        manifest["threshold_source"] = "selected on test"
    elif mutation == "config":
        run["effective_config"]["training"]["learning_rate"] = .002
    elif mutation == "epochs":
        run["effective_config"]["training"]["epochs"] = 9
    elif mutation == "cap":
        run["effective_config"]["training"]["max_windows_per_stream"] = 4
    elif mutation == "protocol":
        run["protocol"]["postprocess"]["merge_gap_s"] = .1
        manifest["protocol"] = run["protocol"]
    elif mutation == "normalizer":
        run["normalization_provenance"]["mean"][0] = 1
    elif mutation == "wrong_report":
        report = _read(folder / "test_report.json")
        report["by_theta"]["0.3"]["fp"] += 1
        _json(folder / "test_report.json", report)
    else:
        state = _read(out / "cv_run.json")
        state["folds"][-1]["status"] = "predicting"
        _json(out / "cv_run.json", state)
    _json(run_path, run)
    _json(manifest_path, manifest)
    with pytest.raises(ValueError, match=message):
        cv.aggregate_oof(out, root=root)
    assert not (out / "oof_report.json").exists()


def test_truncated_scores_cannot_hide_behind_a_matching_manifest_length(case):
    out, root = case
    folder = out / "fold_12"
    with np.load(folder / "test_scores.npz", allow_pickle=False) as saved:
        truncated = saved["train_12"][:-1]
    np.savez_compressed(folder / "test_scores.npz", train_12=truncated)
    manifest = _read(folder / "test_manifest.json")
    manifest["n_frames"]["train_12"] = len(truncated)
    _json(folder / "test_manifest.json", manifest)
    with pytest.raises(ValueError, match="full original HDF5"):
        cv.aggregate_oof(out, root=root)


def test_prediction_csv_must_be_generated_by_its_frozen_threshold(case):
    out, root = case
    folder = out / "fold_12"
    write_submission([Prediction("train_12", 1, 2, .9)], folder / "predictions_test.csv")
    manifest = _read(folder / "test_manifest.json")
    manifest["n_predictions"] = 1
    _json(folder / "test_manifest.json", manifest)
    with pytest.raises(ValueError, match="CSV disagrees with frozen"):
        cv.aggregate_oof(out, root=root)


def test_threshold_tie_rule_is_checked_even_if_all_metadata_repeats_wrong_hi(case):
    out, root = case
    folder = out / "fold_12"
    run, manifest = _read(folder / "run.json"), _read(folder / "test_manifest.json")
    run["threshold"], manifest["threshold"] = .4, .4
    _json(folder / "run.json", run)
    _json(folder / "test_manifest.json", manifest)
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    checkpoint["threshold"] = .4
    torch.save(checkpoint, folder / "best.pt")
    with (folder / "history.csv").open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    for row in history:
        row["threshold"] = .4
    with (folder / "history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    with pytest.raises(ValueError, match="frozen tune selection"):
        cv.aggregate_oof(out, root=root)
