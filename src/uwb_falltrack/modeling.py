"""Shared TRAIN-only inputs for the 10-fit / 2-tune / 1-test modeling protocol.

Feature caches are unscaled log amplitudes. This module validates their source,
fits normalization only on the fit streams, and leaves scaling to get_window.
No activity/composition metadata or validation stream is used by these helpers.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import h5py
import numpy as np
import yaml

from uwb_falltrack.io import DATA_ROOT, RATE_HZ, load_stream, stream_path
from uwb_falltrack.preprocess import (
    CHANNEL_NAMES, LOG_EPS, RANGE_KEEP, RunningStats, preprocess_stream,
)
from uwb_falltrack.windows import StreamData

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs" / "modeling"
DEFAULT_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
TRAIN_STREAM_IDS = tuple(f"train_{i:02d}" for i in range(13))
CACHE_KIND = "log_amplitude_unscaled"
N_FEATURE_BINS = 88
PREPROCESS_PARAMS = {
    "tau_s": 1.0, "pool": 2, "log_eps": LOG_EPS,
    "range_keep": [RANGE_KEEP.start, RANGE_KEEP.stop],
}
PREPROCESS_SHA256 = hashlib.sha256(
    Path(__file__).with_name("preprocess.py").read_bytes()
).hexdigest()


def require_train_id(stream_id: str) -> str:
    """Reject val, test and malformed IDs before any filesystem access."""
    if stream_id not in TRAIN_STREAM_IDS:
        raise ValueError(f"TRAIN-only protocol accepts train_00..train_12; got {stream_id!r}")
    return stream_id


@dataclass(frozen=True)
class ModelFold:
    fold_id: int
    fit_stream_ids: tuple[str, ...]
    tune_stream_ids: tuple[str, ...]
    test_stream_id: str

    def __post_init__(self) -> None:
        if type(self.fold_id) is not int or not 0 <= self.fold_id < 13:
            raise ValueError("fold_id must be an integer from 0 to 12")
        # Freeze caller-provided lists as well as the dataclass itself.
        object.__setattr__(self, "fit_stream_ids", tuple(self.fit_stream_ids))
        object.__setattr__(self, "tune_stream_ids", tuple(self.tune_stream_ids))
        ids = self.fit_stream_ids + self.tune_stream_ids + (self.test_stream_id,)
        for sid in ids:
            require_train_id(sid)
        if len(self.fit_stream_ids) != 10 or len(self.tune_stream_ids) != 2:
            raise ValueError("Every fold needs 10 fit, 2 tune and 1 test stream")
        if len(set(ids)) != 13 or set(ids) != set(TRAIN_STREAM_IDS):
            raise ValueError("Fold roles must be disjoint and cover exactly the 13 train streams")
        expected_test = TRAIN_STREAM_IDS[self.fold_id]
        expected_tune = tuple(TRAIN_STREAM_IDS[(self.fold_id + j) % 13] for j in (1, 2))
        if self.test_stream_id != expected_test or self.tune_stream_ids != expected_tune:
            raise ValueError("Fold roles must follow the declared circular 10/2/1 split")

    def stream_ids(self, role: str) -> tuple[str, ...]:
        if role == "fit":
            return self.fit_stream_ids
        if role == "tune":
            return self.tune_stream_ids
        if role == "test":
            return (self.test_stream_id,)
        raise ValueError("role must be 'fit', 'tune' or 'test'")

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold_id": self.fold_id, "fit_stream_ids": list(self.fit_stream_ids),
            "tune_stream_ids": list(self.tune_stream_ids), "test_stream_id": self.test_stream_id,
        }


def load_folds(path: Path | str | None = None) -> tuple[ModelFold, ...]:
    source = Path(path) if path is not None else CONFIG_DIR / "splits.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or type(data.get("schema_version")) is not int
            or data["schema_version"] != 1 or data.get("split") != "train"):
        raise ValueError("splits.json must have schema_version=1 and split='train'")
    rows = data.get("folds")
    if not isinstance(rows, list) or len(rows) != 13:
        raise ValueError("splits.json must contain exactly 13 folds")
    try:
        folds = tuple(ModelFold(**row) for row in rows)
    except (TypeError, KeyError) as exc:
        raise ValueError(f"Invalid fold fields: {exc}") from exc
    if {fold.fold_id for fold in folds} != set(range(13)):
        raise ValueError("Each fold_id must occur exactly once")
    return tuple(sorted(folds, key=lambda fold: fold.fold_id))


def get_fold(fold_id: int, splits_path: Path | str | None = None) -> ModelFold:
    if type(fold_id) is not int or not 0 <= fold_id < 13:
        raise ValueError("fold_id must be an integer from 0 to 12")
    return load_folds(splits_path)[fold_id]


def _positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def load_protocol(path: Path | str | None = None) -> dict[str, Any]:
    source = Path(path) if path is not None else CONFIG_DIR / "protocol.yaml"
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    try:
        if (type(data["schema_version"]) is not int or data["schema_version"] != 1
                or type(data["rate_hz"]) is not int or data["rate_hz"] != RATE_HZ):
            raise ValueError("Protocol requires schema_version=1 and rate_hz=50")
        if type(data["seed"]) is not int or data["seed"] < 0:
            raise ValueError("seed must be a nonnegative integer")
        feature = data["feature"]
        if (feature["channels"] != CHANNEL_NAMES or feature["n_bins"] != N_FEATURE_BINS
                or feature["cache_kind"] != CACHE_KIND):
            raise ValueError("Protocol feature layout must match the six unscaled 88-bin channels")
        length = _positive_int(data["window"]["length_frames"], "length_frames")
        stride = _positive_int(data["window"]["stride_frames"], "stride_frames")
        if stride > length:
            raise ValueError("stride_frames must not exceed length_frames")
        if (data["labels"] != {"fall": 1, "non_fall": 0, "ignore": -1}
                or any(type(v) is not int for v in data["labels"].values())):
            raise ValueError("Labels must be fall=1, non_fall=0, ignore=-1")
        post = data["postprocess"]
        _positive_int(post["smooth_frames"], "smooth_frames")
        if not np.isfinite(post["lo_ratio"]) or not 0 < post["lo_ratio"] <= 1:
            raise ValueError("lo_ratio must be in (0, 1]")
        for name in ("merge_gap_s", "min_len_s"):
            if not np.isfinite(post[name]) or post[name] < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if post["min_len_s"] == 0:
            raise ValueError("min_len_s must be positive")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid or missing protocol field: {exc}") from exc
    return data


def validate_raw_stream(stream_id: str, root: Path = DATA_ROOT) -> int:
    """Validate HDF5 shapes without loading CIR or timestamp values."""
    require_train_id(stream_id)
    with h5py.File(stream_path(stream_id, root), "r") as handle:
        if "cir" not in handle or "t" not in handle:
            raise ValueError(f"{stream_id}: HDF5 requires cir and t datasets")
        shape = handle["cir"].shape
        if len(shape) != 3 or shape[0] != 3 or shape[2] != 368 or shape[1] < 1:
            raise ValueError(f"{stream_id}: expected nonempty (3,T,368), got {shape}")
        if handle["t"].shape != (shape[1],):
            raise ValueError(f"{stream_id}: timestamp shape does not match CIR")
        return int(shape[1])


def _as_bool(value: str) -> bool:
    text = value.strip().lower()
    if text not in {"", "0", "1", "false", "true", "no", "yes"}:
        raise ValueError(f"Invalid annotation boolean: {value!r}")
    return text in {"1", "true", "yes"}


def load_frame_targets(stream_id: str, n_frames: int | None = None,
                       root: Path = DATA_ROOT) -> np.ndarray:
    """Targets from events only; valid falls win over overlapping flagged falls."""
    require_train_id(stream_id)
    n_frames = validate_raw_stream(stream_id, root) if n_frames is None else n_frames
    _positive_int(n_frames, "n_frames")
    good = np.zeros(n_frames, dtype=bool)
    bad = np.zeros(n_frames, dtype=bool)
    with (Path(root) / "streams_events.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"stream_id", "t_start", "t_end", "quality", "needs_review", "ignore"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("streams_events.csv is missing required annotation columns")
        for row in reader:
            if row["stream_id"] != stream_id:
                continue
            start, end = float(row["t_start"]), float(row["t_end"])
            if not (np.isfinite(start) and np.isfinite(end) and 0 <= start < end
                    and end <= n_frames / RATE_HZ + 1e-6):
                raise ValueError(f"{stream_id}: invalid annotation interval [{start}, {end}]")
            flagged = (_as_bool(row["ignore"]) or row["quality"].strip().lower() == "low"
                       or _as_bool(row["needs_review"]))
            a, b = max(0, int(round(start * RATE_HZ))), min(n_frames, int(round(end * RATE_HZ)))
            (bad if flagged else good)[a:b] = True
    targets = np.zeros(n_frames, dtype=np.int8)
    targets[bad] = -1
    targets[good] = 1
    return targets


def _source_identity(stream_id: str, root: Path) -> dict[str, int]:
    stat = stream_path(stream_id, root).stat()
    return {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _cache_info(stream_id: str, processed_dir: Path, root: Path):
    require_train_id(stream_id)
    path = Path(processed_dir) / f"{stream_id}.npy"
    metadata_path = path.with_suffix(".json")
    if not path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            f"{stream_id}: cache and metadata required in {processed_dir}; "
            f"run python scripts/prepare_modeling.py --streams {stream_id}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = {
        "schema_version": 1, "stream_id": stream_id, "cache_kind": CACHE_KIND,
        "channels": CHANNEL_NAMES, "preprocess": PREPROCESS_PARAMS,
        "preprocess_sha256": PREPROCESS_SHA256,
        "source": _source_identity(stream_id, root),
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{stream_id}: stale or incompatible cache metadata; prepare with --overwrite")
    features = np.load(path, mmap_mode="r", allow_pickle=False)
    n_frames = validate_raw_stream(stream_id, root)
    expected_shape = (6, n_frames, N_FEATURE_BINS)
    if features.shape != expected_shape or features.dtype != np.dtype("float32"):
        raise ValueError(f"{stream_id}: expected float32 {expected_shape}, got {features.dtype} {features.shape}")
    if metadata.get("shape") != list(expected_shape):
        raise ValueError(f"{stream_id}: cache shape disagrees with metadata")
    stat = path.stat()
    identity = {"metadata": metadata, "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return features, fingerprint


def _atomic_array(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as handle:
            temporary = Path(handle.name)
            writer(handle)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare_stream_cache(stream_id: str, processed_dir: Path = DEFAULT_PROCESSED_DIR,
                         root: Path = DATA_ROOT, overwrite: bool = False) -> Path:
    """Prepare one train stream with the fixed pipeline; never fit global stats."""
    require_train_id(stream_id)
    processed_dir = Path(processed_dir)
    path = processed_dir / f"{stream_id}.npy"
    if path.exists() and not overwrite:
        cached, _ = _cache_info(stream_id, processed_dir, root)
        del cached
        return path
    validate_raw_stream(stream_id, root)
    before = _source_identity(stream_id, root)
    cir, _ = load_stream(stream_id, root)
    features = preprocess_stream(cir, tau_s=PREPROCESS_PARAMS["tau_s"], pool=PREPROCESS_PARAMS["pool"])
    del cir
    if features.shape != (6, validate_raw_stream(stream_id, root), N_FEATURE_BINS) or features.dtype != np.float32:
        raise ValueError(f"{stream_id}: preprocessing must return float32 (6,T,88)")
    if not np.isfinite(features).all():
        raise ValueError(f"{stream_id}: nonfinite preprocessed features")
    if _source_identity(stream_id, root) != before:
        raise ValueError(f"{stream_id}: source changed while preparing cache")
    metadata = {
        "schema_version": 1, "stream_id": stream_id, "cache_kind": CACHE_KIND,
        "channels": CHANNEL_NAMES, "preprocess": PREPROCESS_PARAMS, "source": before,
        "preprocess_sha256": PREPROCESS_SHA256,
        "shape": list(features.shape),
    }
    _atomic_array(path, lambda handle: np.save(handle, features, allow_pickle=False))
    text = json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8")
    _atomic_array(path.with_suffix(".json"), lambda handle: handle.write(text))
    return path


def _validate_stats(stats: dict[str, Any], fold: ModelFold | None = None) -> None:
    for name in ("mean", "std"):
        value = np.asarray(stats.get(name))
        if value.shape != (6,) or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
            raise ValueError(f"Normalization {name} must be a finite six-value vector")
    if np.any(np.asarray(stats["std"]) <= 0):
        raise ValueError("Normalization std must be positive")
    ids = tuple(stats.get("fit_stream_ids", ()))
    if len(ids) != 10 or len(set(ids)) != 10:
        raise ValueError("Normalization must identify exactly 10 fit streams")
    for sid in ids:
        require_train_id(sid)
    if stats.get("channels") != CHANNEL_NAMES:
        raise ValueError("Normalization channel order is incompatible")
    fold_id = stats.get("fold_id")
    if type(fold_id) is not int or not 0 <= fold_id < 13:
        raise ValueError("Normalization must identify a fold_id from 0 to 12")
    _positive_int(stats.get("count_per_channel"), "count_per_channel")
    fingerprints = stats.get("cache_fingerprints", {})
    if (not isinstance(fingerprints, dict) or set(fingerprints) != set(ids)
            or any(not isinstance(v, str) or len(v) != 64 for v in fingerprints.values())):
        raise ValueError("Normalization must record a fingerprint for each fit cache")
    if fold is not None and (stats.get("fold_id") != fold.fold_id or set(ids) != set(fold.fit_stream_ids)):
        raise ValueError("Normalization was not fitted on this fold's 10 fit streams")


def fit_norm_stats(fold: ModelFold, processed_dir: Path = DEFAULT_PROCESSED_DIR,
                   root: Path = DATA_ROOT, chunk_frames: int = 4096) -> dict[str, Any]:
    """Read exactly the ten fit caches, accumulating bounded float64 chunks."""
    _positive_int(chunk_frames, "chunk_frames")
    running = RunningStats()
    fingerprints = {}
    for sid in fold.fit_stream_ids:
        features, fingerprint = _cache_info(sid, Path(processed_dir), root)
        for start in range(0, features.shape[1], chunk_frames):
            block = features[:, start:start + chunk_frames]
            if not np.isfinite(block).all():
                raise ValueError(f"{sid}: cache contains nonfinite values")
            running.update(block)
        fingerprints[sid] = fingerprint
        del features
    if running.count < 1:
        raise ValueError("No fit samples available for normalization")
    mean = running.total / running.count
    variance = np.maximum(running.total_sq / running.count - mean * mean, 0)
    std = np.sqrt(variance)
    # A constant channel is centered but not divided by zero.
    std = np.where(std > 1e-6, std, 1.0)
    stats = {
        "mean": mean.astype(np.float32), "std": std.astype(np.float32),
        "fold_id": fold.fold_id, "fit_stream_ids": list(fold.fit_stream_ids),
        "channels": list(CHANNEL_NAMES), "count_per_channel": running.count,
        "cache_fingerprints": fingerprints,
    }
    _validate_stats(stats, fold)
    return stats


def save_norm_stats(stats: dict[str, Any], path: Path) -> None:
    _validate_stats(stats)
    metadata = {key: value for key, value in stats.items() if key not in {"mean", "std"}}
    text = json.dumps(metadata, sort_keys=True)
    _atomic_array(Path(path), lambda handle: np.savez(
        handle, mean=np.asarray(stats["mean"]), std=np.asarray(stats["std"]),
        metadata=np.asarray(text),
    ))


def load_norm_stats(path: Path, *, fold: ModelFold) -> dict[str, Any]:
    """Load a saved normalizer only when it identifies this fold's fit streams."""
    with np.load(path, allow_pickle=False) as saved:
        stats = json.loads(str(saved["metadata"].item()))
        stats.update(mean=saved["mean"].copy(), std=saved["std"].copy())
    _validate_stats(stats, fold)
    return stats


def load_fold_stream(fold: ModelFold, stream_id: str, stats: dict[str, Any], *,
                     role: str, processed_dir: Path = DEFAULT_PROCESSED_DIR,
                     root: Path = DATA_ROOT) -> StreamData:
    """Read unscaled mmap + targets. Stats validate provenance; get_window scales."""
    require_train_id(stream_id)
    if stream_id not in fold.stream_ids(role):
        raise ValueError(f"{stream_id} is not in fold {fold.fold_id}'s {role} role")
    _validate_stats(stats, fold)
    features, fingerprint = _cache_info(stream_id, Path(processed_dir), root)
    expected = stats.get("cache_fingerprints", {}).get(stream_id)
    if expected is not None and expected != fingerprint:
        raise ValueError(f"{stream_id}: fit cache changed after normalization was fitted")
    for start in range(0, features.shape[1], 4096):
        if not np.isfinite(features[:, start:start + 4096]).all():
            raise ValueError(f"{stream_id}: cache contains nonfinite values")
    targets = load_frame_targets(stream_id, features.shape[1], root)
    return StreamData(stream_id=stream_id, features=features, labels=targets)


def validate_frame_scores(scores: np.ndarray, n_frames: int) -> np.ndarray:
    """Validate dense 0..1 model outputs; raw energy scores use their own scale."""
    _positive_int(n_frames, "n_frames")
    scores = np.asarray(scores)
    if scores.shape != (n_frames,) or scores.dtype.kind not in "fiu":
        raise ValueError(f"Expected one numeric score per frame, shape ({n_frames},)")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Frame scores must be finite and in [0,1]")
    return scores.astype(np.float32, copy=False)
