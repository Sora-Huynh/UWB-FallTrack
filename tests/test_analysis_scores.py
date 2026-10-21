"""Boundary and independent reconciliation checks for Khanh's stage 01."""
import csv
from pathlib import Path

import h5py
import numpy as np
import pytest

from uwb_falltrack.analysis_scores import (
    CONFIG, TRAIN_STREAM_IDS, _cached_stream, _fingerprint, _group_rows, _train_metadata,
    alarms_from_scores, classify_alarms, evaluate_loso, fit_loso_thresholds, fit_threshold,
    frame_targets, load_grouping_provider, score_stream,
)
from uwb_falltrack.preprocess import fill_repeated_frames, frame_difference


def test_cache_fingerprint_tracks_csv_hdf5_config_and_grouping(tmp_path, monkeypatch):
    folder = tmp_path / "streams" / "train"
    folder.mkdir(parents=True)
    raw = folder / "stream_00.h5"
    raw.write_bytes(b"header")  # Fingerprinting reads identity, not the whole HDF5.
    for name in ("streams_events.csv", "streams_composition.csv"):
        (tmp_path / name).write_text("original", encoding="utf-8")
    provenance = {"provider": "fixture", "sha256": "a"}
    initial, _ = _fingerprint(tmp_path, "train_00", provenance)
    (tmp_path / "streams_events.csv").write_text("modified", encoding="utf-8")
    csv_changed, _ = _fingerprint(tmp_path, "train_00", provenance)
    assert csv_changed != initial  # Even same-length annotation changes invalidate.
    raw.write_bytes(b"new header")
    hdf5_changed, _ = _fingerprint(tmp_path, "train_00", provenance)
    assert hdf5_changed != csv_changed
    monkeypatch.setitem(CONFIG, "smooth_frames", 27)
    config_changed, _ = _fingerprint(tmp_path, "train_00", provenance)
    assert config_changed != hdf5_changed
    grouping_changed, _ = _fingerprint(tmp_path, "train_00", {**provenance, "sha256": "b"})
    assert grouping_changed != config_changed


def test_score_matches_direct_full_precision_formula_and_interpolation():
    from scipy.ndimage import uniform_filter1d
    rng = np.random.default_rng(8)
    raw = rng.normal(size=(3, 71, 368)).astype(np.float32)
    raw[:, 4:7] = raw[:, 3:4]
    expected = (frame_difference(fill_repeated_frames(raw)).astype(np.float64) ** 2).sum(axis=(0, 2))
    energy, scores = score_stream(raw, chunk_frames=7)
    np.testing.assert_allclose(energy, expected, rtol=1e-14, atol=1e-11)
    np.testing.assert_allclose(scores, uniform_filter1d(expected, 25), rtol=1e-14, atol=1e-11)
    assert energy[0] == 0


@pytest.mark.parametrize("gap,expected", [(39, 1), (40, 2)])
def test_merge_strict_gap_boundary(gap, expected):
    scores = np.zeros(60 + gap)
    scores[:30] = 1
    scores[30 + gap:] = 2
    alarms = alarms_from_scores(scores, .5)
    assert len(alarms) == expected
    if gap == 39:
        assert alarms[0]["t_end"] == len(scores) / 50
        assert alarms[0]["peak_frame"] == 30 + gap


def test_minimum_duration_applies_after_merging_and_end_is_exclusive():
    assert alarms_from_scores(np.ones(29), .5) == []
    assert alarms_from_scores(np.ones(30), .5)[0]["t_end"] == .6
    scores = np.r_[np.ones(10), np.zeros(10), np.ones(10)]
    assert alarms_from_scores(scores, .5)[0]["t_end"] == .6


def test_train_quantile_ties_and_flagged_exclusion():
    groups = np.array([0] * 10 + [1, 2])
    labels = frame_targets(groups, ["fall", "fall_flagged", "Marcher"])
    scores = np.r_[np.ones(10), -1000., 1e9]
    result = fit_threshold(scores, labels)
    assert result["value"] == 1
    assert result["actual_train_frame_recall"] == 1  # ties: >= can exceed 90%
    assert labels[-2] == -1
    with pytest.raises(ValueError):
        fit_threshold(scores[-2:], labels[-2:])
    values = np.arange(10.)
    assert fit_threshold(values, np.ones(10))["value"] == 0
    small = fit_threshold(np.arange(12.), np.ones(12))
    assert small["value"] == 1
    assert small["quantile_method"] == "lower"
    assert small["actual_train_frame_recall"] >= .9


def test_match_evaluable_first_ignore_second_and_duplicate_fp():
    from abc2027.evaluate import evaluate
    ground = [
        {"stream_id": "train_00", "t_start": 10., "t_end": 12., "ignore": False},
        {"stream_id": "train_00", "t_start": 13., "t_end": 14., "ignore": True},
        {"stream_id": "train_00", "t_start": 20., "t_end": 22., "ignore": False},
    ]
    intervals = [(10, 12, 9), (11.5, 12, 8), (20, 22, 7), (20, 22, 6), (0, 1, 5), (9, 11, 4)]
    predictions = [{"stream_id": "train_00", "t_start": a, "t_end": b,
                    "score": score, "t_alarm": a} for a, b, score in intervals]
    classifications = classify_alarms(ground, predictions)
    assert [r["status"] for r in classifications] == ["tp", "ignored", "tp", "fp", "fp", "fp"]
    # [9,11] only touches the expanded ignore zone at11, so remains an FP.
    official = evaluate(ground, predictions, {"train_00": 60}, .3)["primary"]
    assert official["tp"] == sum(r["status"] == "tp" for r in classifications)
    assert official["fp"] == sum(r["status"] == "fp" for r in classifications)
    assert official["n_ignored_predictions"] == sum(r["status"] == "ignored" for r in classifications)


def test_actual_duy_grouping_priority_on_synthetic_stream(tmp_path):
    """Exercise the real dependency; no copy of Duy's grouping logic lives here."""
    provider, metadata = load_grouping_provider()
    folder = tmp_path / "streams" / "train"
    folder.mkdir(parents=True)
    with h5py.File(folder / "stream_00.h5", "w") as handle:
        handle.create_dataset("cir", shape=(3, 500, 368), dtype="float32")
    pieces = [
        {"stream_id": "train_00", "segment_id": "s0", "kind": "adl", "label": "Marcher", "t_start": 0, "t_end": 5.2},
        {"stream_id": "train_00", "segment_id": "s1", "kind": "fall", "label": "Chute01", "t_start": 5., "t_end": 10.},
    ]
    with (tmp_path / "streams_composition.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=pieces[0])
        writer.writeheader()
        writer.writerows(pieces)
    fields = ["stream_id", "event_id", "t_start", "t_end", "fall_type", "quality", "needs_review", "ignore"]
    with (tmp_path / "streams_events.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(dict(zip(fields, ["train_00", "s1", 5., 5.5, "Chute01", "low", "false", "false"])))
    groups = provider.frame_groups("train_00", root=tmp_path)
    names = metadata["group_names"]
    assert names[groups[249]] == "join_adl_fall"
    assert names[groups[250]] == "fall_flagged"  # overrides join
    assert names[groups[275]] == "join_adl_fall"  # flagged end is exclusive
    assert names[groups[310]] == "post_fall"
    assert len(groups) == 500 and (groups >= 0).all()
    # Change only the private in-memory dependency's event object, not any teammate file.
    from dataclasses import replace
    provider._events(tmp_path)["s1"] = replace(provider._events(tmp_path)["s1"], quality="normal")
    assert names[provider.frame_groups("train_00", root=tmp_path)[250]] == "fall"


@pytest.mark.parametrize("stream_id", ["val_00", "test_00", "train_13", "invalid"])
def test_non_training_ids_rejected_before_cache_or_source_access(tmp_path, monkeypatch, stream_id):
    def forbidden_load(*args, **kwargs):
        pytest.fail("No cache may be loaded for an out-of-scope stream")
    monkeypatch.setattr(np, "load", forbidden_load)
    with pytest.raises(ValueError, match="TRAIN-only"):
        _fingerprint(tmp_path, stream_id, {})
    with pytest.raises(ValueError, match="TRAIN-only"):
        _cached_stream(tmp_path, tmp_path, stream_id, None, {}, [], False)


def _synthetic_training_scores():
    streams, ground = {}, []
    for i, sid in enumerate(TRAIN_STREAM_IDS):
        scores = np.zeros(600)
        labels = np.zeros(600, dtype=np.int8)
        groups = np.full(600, 2, dtype=np.int16)
        scores[100:140] = 10 + i
        labels[100:140] = 1
        groups[100:140] = 0
        scores[300:340] = 100  # an unambiguous false alarm, far from ignore zones
        scores[500:540] = 200
        labels[500:540] = -1
        groups[500:540] = 1
        streams[sid] = {"scores": scores, "energy": scores.copy(), "labels": labels, "groups": groups}
        ground.extend([{"stream_id": sid, "t_start": 2., "t_end": 2.8, "ignore": False},
                       {"stream_id": sid, "t_start": 10., "t_end": 10.8, "ignore": True}])
    return streams, ground


def test_loso_fits_only_other_twelve_positive_frame_scores():
    streams, _ = _synthetic_training_scores()
    folds = fit_loso_thresholds(streams)
    for sid in TRAIN_STREAM_IDS:
        fold = folds[sid]
        assert sid not in fold["fit_stream_ids"]
        assert set(fold["fit_stream_ids"]) == set(TRAIN_STREAM_IDS) - {sid}
        assert fold["n_training_fall_frames"] == 12 * 40
        assert fold["training_frame_recall"] >= .9
        other_positives = np.concatenate([d["scores"][d["labels"] == 1] for key, d in streams.items() if key != sid])
        assert fold["threshold"] == np.quantile(other_positives, .1, method="lower")
    first_threshold = folds["train_00"]["threshold"]
    streams["train_00"]["scores"][:] = 1e12
    assert fit_loso_thresholds(streams)["train_00"]["threshold"] == first_threshold
    with pytest.raises(ValueError, match="exactly the 13"):
        fit_loso_thresholds({**streams, "val_00": streams["train_00"]})


def test_oof_predictions_and_group_fp_reconcile_with_official(tmp_path):
    import csv
    streams, ground = _synthetic_training_scores()
    folds = fit_loso_thresholds(streams)
    report, rows, alarms = evaluate_loso(streams, folds, ground, ["fall", "fall_flagged", "Marcher"], tmp_path)
    assert report["primary"]["tp"] == 11
    assert report["primary"]["fp"] == 13
    assert report["primary"]["fn"] == 2
    assert report["primary"]["n_ignored_predictions"] == 13
    assert sum(row["tp"] for row in rows) == report["primary"]["tp"]
    assert sum(row["fp"] for row in rows) == report["primary"]["fp"]
    assert {row["split"] for row in alarms} == {"train_oof"}
    predictions = list(csv.DictReader((tmp_path / "predictions_train_oof.csv").open()))
    assert {row["stream_id"] for row in predictions} == set(TRAIN_STREAM_IDS)
    # All-13 handoff tau=11 would catch train_01, but its genuine OOF tau=12 does not.
    assert not any(row["stream_id"] == "train_01" and float(row["t_start"]) == 2 for row in predictions)
    group_rows = _group_rows("train_oof", streams, ["fall", "fall_flagged", "Marcher"], [], alarms,
                             {sid: f["threshold"] for sid, f in folds.items()}, 13 * 12 / 3600, {})
    assert sum(row["fp_count"] for row in group_rows) == 13
    assert sum(row["fp_per_split_hour"] for row in group_rows) == pytest.approx(report["primary"]["false_alarms_per_hour"])
    assert group_rows[1]["is_negative_group"] is False
    leaking = {sid: dict(fold) for sid, fold in folds.items()}
    leaking["train_00"]["fit_stream_ids"] = list(TRAIN_STREAM_IDS)
    with pytest.raises(ValueError, match="leaking"):
        evaluate_loso(streams, leaking, ground, ["fall", "fall_flagged", "Marcher"], tmp_path)


def test_shared_csv_validation_rows_not_parsed_or_used(tmp_path):
    (tmp_path / "streams_composition.csv").write_text("stream_id,label\ntrain_00,Marcher\nval_00,unused\n", encoding="utf-8")
    fields = ["stream_id", "event_id", "t_start", "t_end", "fall_type", "quality", "needs_review", "ignore"]
    with (tmp_path / "streams_events.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(dict(zip(fields, ["train_00", "a", 1, 2, "Chute01", "normal", "false", "false"])))
        writer.writerow(dict(zip(fields, ["val_00", "b", "not a number", "not a number", "unused", "unused", "unused", "unused"])))
    composition, events = _train_metadata(tmp_path)
    assert [row["stream_id"] for row in composition] == ["train_00"]
    assert [event.stream_id for event in events] == ["train_00"]
