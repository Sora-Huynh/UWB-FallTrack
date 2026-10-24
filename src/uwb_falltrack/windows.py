"""NumPy windows and centre-owned stitching for dense frame predictions.

Features are raw, unnormalised (C, T, F) caches. The caller supplies statistics
fitted on its learning streams. Padding is applied AFTER normalisation: feature
padding is zero and label padding is -1, so it can be masked out of the loss.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

WINDOW_FRAMES = 1280
STRIDE_FRAMES = 640


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


@dataclass
class StreamData:
    """One raw cache and its -1/0/1 frame labels, without loading or splitting.

    Structural checks do not scan a large memory-mapped feature cache; finite
    feature values are checked when the requested window is materialised.
    """

    stream_id: str
    features: np.ndarray
    labels: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.stream_id, str) or not self.stream_id.strip():
            raise ValueError("stream_id must be a nonempty string")
        self.features = np.asarray(self.features)
        self.labels = np.asarray(self.labels)
        if self.features.ndim != 3 or any(size == 0 for size in self.features.shape):
            raise ValueError("features must have nonempty shape (C, T, F)")
        if self.features.dtype.kind not in "fiu":
            raise ValueError("features must contain real numeric values")
        if self.labels.shape != (self.features.shape[1],):
            raise ValueError("labels must have shape (T,), matching features")
        if self.labels.dtype.kind not in "iu" or not np.isin(self.labels, (-1, 0, 1)).all():
            raise ValueError("labels must contain only integer -1, 0, or 1")
        self.labels = self.labels.astype(np.int8, copy=False)

    @property
    def n_frames(self) -> int:
        return self.features.shape[1]


def get_window(
    stream: StreamData, start: int, stats: dict, length: int = WINDOW_FRAMES
) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 (C, length, F) features and int8 (length,) labels.

    Start identifies an actual frame, 0 <= start < T. The tail may extend beyond
    T and is padded. Mean/std each have shape (C,); std is strictly positive.
    """
    if not isinstance(stream, StreamData):
        raise TypeError("stream must be a StreamData instance")
    length = _positive_int(length, "length")
    if isinstance(start, (bool, np.bool_)) or not isinstance(start, Integral):
        raise ValueError("start must be an integer frame index")
    start = int(start)
    if not 0 <= start < stream.n_frames:
        raise ValueError(f"{stream.stream_id}: start must lie in [0, {stream.n_frames})")
    channels, _, bins = stream.features.shape
    try:
        mean = np.asarray(stats["mean"], dtype=np.float64)
        std = np.asarray(stats["std"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("stats must provide numeric mean and std arrays") from exc
    if mean.shape != (channels,) or std.shape != (channels,):
        raise ValueError(f"mean and std must each have shape ({channels},)")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("mean/std must be finite and every std must be positive")
    valid = min(length, stream.n_frames - start)
    raw = np.asarray(stream.features[:, start:start + valid, :], dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError(f"{stream.stream_id}: requested features contain NaN or infinity")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        normalised = ((raw - mean[:, None, None]) / std[:, None, None]).astype(np.float32)
    if not np.isfinite(normalised).all():
        raise ValueError("normalised features are not finite float32 values")
    features = np.zeros((channels, length, bins), dtype=np.float32)
    labels = np.full(length, -1, dtype=np.int8)
    features[:, :valid, :] = normalised
    labels[:valid] = stream.labels[start:start + valid]
    return features, labels


def sliding_starts(
    n_frames: int, length: int = WINDOW_FRAMES, stride: int = STRIDE_FRAMES
) -> list[int]:
    """Cover a nonempty stream and anchor the final long window at T-length.

    Streams no longer than one window return [0]. Stride must not exceed length.
    """
    n_frames = _positive_int(n_frames, "n_frames")
    length = _positive_int(length, "length")
    stride = _positive_int(stride, "stride")
    if stride > length:
        raise ValueError("stride must not exceed length; otherwise coverage has gaps")
    if n_frames <= length:
        return [0]
    starts = list(range(0, n_frames - length + 1, stride))
    last = n_frames - length
    if starts[-1] != last:
        starts.append(last)
    return starts


def stitch(
    n_frames: int, starts, window_preds: np.ndarray,
    length: int = WINDOW_FRAMES, stride: int = STRIDE_FRAMES,
) -> np.ndarray:
    """Return float64 (T,) predictions using window centres, not averaging.

    Adjacent starts a,b split ownership at (a + length + b) // 2, using their
    actual overlap, including an irregular final step. First/last windows own
    the stream edges. Starts must increase strictly and cover without gaps.
    Padding predictions must be finite but are not copied. Stride is checked
    for API compatibility; ownership is determined by the actual starts.
    """
    n_frames = _positive_int(n_frames, "n_frames")
    length = _positive_int(length, "length")
    _positive_int(stride, "stride")
    indices = np.asarray(starts)
    if indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu":
        raise ValueError("starts must be a nonempty one-dimensional integer sequence")
    indices = [int(value) for value in indices]
    if indices[0] != 0 or any(value < 0 or value >= n_frames for value in indices):
        raise ValueError("starts must begin at 0 and identify actual stream frames")
    if any(right <= left for left, right in zip(indices, indices[1:])):
        raise ValueError("starts must be strictly increasing with no duplicates")
    if any(right - left > length for left, right in zip(indices, indices[1:])):
        raise ValueError("windows leave an uncovered gap")
    if indices[-1] + length < n_frames:
        raise ValueError("windows do not cover the stream tail")
    predictions = np.asarray(window_preds)
    if predictions.shape != (len(indices), length) or predictions.dtype.kind not in "fiu":
        raise ValueError(f"window_preds must be a real numeric array with shape ({len(indices)}, {length})")
    if not np.isfinite(predictions).all():
        raise ValueError("window_preds contains NaN or infinity")
    boundaries = [0]
    boundaries.extend(min(n_frames, (left + length + right) // 2)
                      for left, right in zip(indices, indices[1:]))
    boundaries.append(n_frames)
    result = np.empty(n_frames, dtype=np.float64)
    for index, start in enumerate(indices):
        lo, hi = boundaries[index:index + 2]
        if not start <= lo <= hi <= min(n_frames, start + length):
            raise ValueError("window ownership would leave uncovered frames")
        result[lo:hi] = predictions[index, lo - start:hi - start]
    return result
