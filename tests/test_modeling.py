"""Independent checks for split leakage, labels and fold-local normalization."""
import csv
import json
import os

import h5py
import numpy as np
import pytest

from uwb_falltrack import modeling as m
from uwb_falltrack.io import stream_path


@pytest.fixture
def tiny_data(tmp_path, monkeypatch):
    root = tmp_path / "raw"
    processed = tmp_path / "processed"
    rows = []
    for i, sid in enumerate(m.TRAIN_STREAM_IDS):
        path = stream_path(sid, root)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle.create_dataset("cir", data=np.full((3, 18 + i, 368), i, dtype=np.float32))
            handle.create_dataset("t", data=np.arange(18 + i) / 50)
        rows.extend([
            [sid, ".10", ".24", "normal", "false", "false"],
            [sid, ".18", ".30", "normal", "true", "false"],
        ])
    # A shared CSV may contain val rows; do not parse/use their annotations.
    rows.append(["val_00", "not-a-number", "not-a-number", "bad", "bad", "bad"])
    with (root / "streams_events.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stream_id", "t_start", "t_end", "quality", "needs_review", "ignore"])
        writer.writerows(rows)

    def features(cir, tau_s, pool):
        index = float(cir[0, 0, 0])
        values = (np.arange(6)[:, None, None] * .1 + index
                  + np.arange(cir.shape[1])[None, :, None] * .01
                  + np.arange(88)[None, None, :] * .001).astype(np.float32)
        values[0] = 2  # A constant channel must not produce division by zero.
        return values

    monkeypatch.setattr(m, "preprocess_stream", features)
    return root, processed, features


def prepare_fit(tiny_data):
    root, processed, feature_fn = tiny_data
    fold = m.get_fold(0)
    expected = []
    for sid in fold.fit_stream_ids:
        m.prepare_stream_cache(sid, processed, root)
        with h5py.File(stream_path(sid, root), "r") as handle:
            expected.append(feature_fn(handle["cir"][:], 1, 2))
    return fold, expected


def test_all_folds_have_disjoint_roles_and_each_stream_is_held_once():
    folds = m.load_folds()
    assert [fold.test_stream_id for fold in folds] == list(m.TRAIN_STREAM_IDS)
    for i, fold in enumerate(folds):
        assert len(fold.fit_stream_ids) == 10
        assert fold.tune_stream_ids == tuple(f"train_{(i+j)%13:02d}" for j in (1, 2))
        roles = [set(fold.stream_ids(role)) for role in ("fit", "tune", "test")]
        assert not any(roles[a] & roles[b] for a, b in ((0, 1), (0, 2), (1, 2)))
        assert set.union(*roles) == set(m.TRAIN_STREAM_IDS)
    assert m.load_protocol()["window"] == {"length_frames": 1280, "stride_frames": 640}


def test_manifest_rejects_overlap_and_wrong_tune_order(tmp_path):
    manifest = json.loads((m.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    manifest["folds"][0]["fit_stream_ids"][0] = "train_01"
    path = tmp_path / "split.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="disjoint"):
        m.load_folds(path)
    fold = m.get_fold(0)
    with pytest.raises(ValueError, match="circular"):
        m.ModelFold(0, fold.fit_stream_ids, tuple(reversed(fold.tune_stream_ids)), "train_00")


@pytest.mark.parametrize("sid", ["val_00", "test_00", "train_13", "../train_00"])
def test_non_train_rejected_before_path_access(monkeypatch, sid):
    monkeypatch.setattr(m, "stream_path", lambda *a: pytest.fail("Unexpected I/O"))
    for function in (m.validate_raw_stream, m.load_frame_targets, m.prepare_stream_cache):
        with pytest.raises(ValueError, match="TRAIN-only"):
            function(sid)


def test_targets_match_half_open_events_and_valid_fall_wins(tiny_data):
    root, _, _ = tiny_data
    y = m.load_frame_targets("train_00", root=root)
    expected = np.zeros(18, dtype=np.int8)
    expected[9:15] = -1
    expected[5:12] = 1
    np.testing.assert_array_equal(y, expected)
    assert y.dtype == np.int8
    assert not (root / "streams_composition.csv").exists()


def test_normalization_uses_only_ten_fit_streams_and_weights_all_frames(tiny_data):
    root, processed, _ = tiny_data
    fold, arrays = prepare_fit(tiny_data)
    stats = m.fit_norm_stats(fold, processed, root, chunk_frames=7)
    reference = np.concatenate(arrays, axis=1).astype(np.float64)
    mean = reference.mean(axis=(1, 2))
    std = reference.std(axis=(1, 2))
    std[0] = 1
    np.testing.assert_allclose(stats["mean"], mean, rtol=1e-6)
    np.testing.assert_allclose(stats["std"], std, rtol=1e-5)
    assert stats["count_per_channel"] == reference.shape[1] * 88
    assert set(stats["cache_fingerprints"]) == set(fold.fit_stream_ids)
    for sid in (*fold.tune_stream_ids, fold.test_stream_id):
        assert not (processed / f"{sid}.npy").exists()
    assert not (processed / "norm_stats.npz").exists()


def test_normalizer_roundtrip_rejects_another_fold_and_global_stats(tiny_data, tmp_path):
    root, processed, _ = tiny_data
    fold, _ = prepare_fit(tiny_data)
    stats = m.fit_norm_stats(fold, processed, root)
    path = tmp_path / "fold_00" / "stats.npz"
    m.save_norm_stats(stats, path)
    restored = m.load_norm_stats(path, fold=fold)
    np.testing.assert_array_equal(restored["mean"], stats["mean"])
    assert restored["fit_stream_ids"] == list(fold.fit_stream_ids)
    with pytest.raises(ValueError, match="this fold"):
        m.load_norm_stats(path, fold=m.get_fold(1))
    with pytest.raises(ValueError, match="10 fit"):
        m.save_norm_stats({**stats, "fit_stream_ids": list(m.TRAIN_STREAM_IDS)}, path)


def test_loader_checks_role_and_keeps_raw_cache_until_get_window(tiny_data):
    from uwb_falltrack.windows import get_window

    root, processed, _ = tiny_data
    fold, arrays = prepare_fit(tiny_data)
    stats = m.fit_norm_stats(fold, processed, root)
    with pytest.raises(ValueError, match="fit role"):
        m.load_fold_stream(fold, "train_00", stats, role="fit", processed_dir=processed, root=root)
    stream = m.load_fold_stream(fold, "train_03", stats, role="fit", processed_dir=processed, root=root)
    np.testing.assert_array_equal(stream.features, arrays[0])
    x, y = get_window(stream, 0, stats, length=32)
    expected = (arrays[0] - stats["mean"][:, None, None]) / stats["std"][:, None, None]
    np.testing.assert_allclose(x[:, :stream.n_frames], expected, rtol=1e-5, atol=1e-6)
    assert np.all(x[:, stream.n_frames:] == 0)
    assert np.all(y[stream.n_frames:] == -1)


def test_cache_change_after_fitting_requires_new_normalizer(tiny_data):
    root, processed, _ = tiny_data
    fold, _ = prepare_fit(tiny_data)
    stats = m.fit_norm_stats(fold, processed, root)
    path = processed / "train_03.npy"
    before = path.stat()
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 100_000_000))
    with pytest.raises(ValueError, match="changed after"):
        m.load_fold_stream(fold, "train_03", stats, role="fit", processed_dir=processed, root=root)


def test_cache_reuse_and_preprocessing_provenance(tiny_data, monkeypatch):
    root, processed, _ = tiny_data
    path = m.prepare_stream_cache("train_00", processed, root)
    monkeypatch.setattr(m, "preprocess_stream", lambda *a, **k: pytest.fail("Cache should be reused"))
    assert m.prepare_stream_cache("train_00", processed, root) == path
    monkeypatch.setattr(m, "PREPROCESS_SHA256", "changed-source")
    with pytest.raises(ValueError, match="stale"):
        m.prepare_stream_cache("train_00", processed, root)


def test_cache_rejects_changed_raw_source_and_scaled_cache_kind(tiny_data):
    root, processed, _ = tiny_data
    m.prepare_stream_cache("train_00", processed, root)
    metadata_path = processed / "train_00.json"
    original = metadata_path.read_text(encoding="utf-8")
    metadata = json.loads(original)
    metadata["cache_kind"] = "already_normalized"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible"):
        m.prepare_stream_cache("train_00", processed, root)
    metadata_path.write_text(original, encoding="utf-8")
    path = stream_path("train_00", root)
    before = path.stat()
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 100_000_000))
    with pytest.raises(ValueError, match="stale"):
        m.prepare_stream_cache("train_00", processed, root)


@pytest.mark.parametrize("scores", [
    [[.2, .8]], [np.nan, .5], [np.inf, .5], [-.1, .5], [1.1, .5], [.5 + 1j, .5],
])
def test_invalid_dense_scores_rejected(scores):
    with pytest.raises(ValueError):
        m.validate_frame_scores(scores, 2)


def test_dense_scores_return_float32_without_changing_clock():
    np.testing.assert_array_equal(m.validate_frame_scores([0, .5, 1], 3), [0, .5, 1])
    assert m.validate_frame_scores([0, .5, 1], 3).dtype == np.float32
