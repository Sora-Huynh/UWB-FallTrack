"""Windows over the cached ``(6, T, 88)`` features, for training and prediction.

Labels are per frame, never per window: 1 inside an evaluated fall, 0 elsewhere, and -1 inside a
flagged fall (masked: it counts neither as a fall nor as a non-fall). They come from
``streams_events.csv`` only, so train and validation streams are handled the same way.

Training windows are sampled: a share contains a whole evaluated fall at a random position (the
falls cover only about 1.6% of the frames), the rest start at random, and an optional share is drawn
from chosen frame groups (hard negatives; training streams only, since groups come from the
composition file). Prediction uses sliding windows and keeps the centre of each one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from uwb_falltrack.io import DATA_ROOT, load_events, frame_labels
from uwb_falltrack.preprocess import normalize

WINDOW_FRAMES = 1280        # 25.6 s at 50 Hz: before the fall, the fall, and lying still after it
STRIDE_FRAMES = 640         # sliding step for prediction; the centre half of each window is kept
PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"


@dataclass
class StreamData:
    """One stream: raw (not normalised) features as a memory map, frame labels and fall intervals."""
    stream_id: str
    features: np.ndarray                      # (6, T, 88) float32, log amplitude, memory-mapped
    labels: np.ndarray                        # (T,) int8: 1 fall, 0 non-fall, -1 masked (flagged)
    falls: list[tuple[int, int]]              # evaluated falls as [start, stop) frame indices
    groups: np.ndarray | None = None          # (T,) int16 frame groups (training streams only)

    @property
    def n_frames(self) -> int:
        return self.labels.shape[0]


def load_stream_data(stream_id: str, processed_dir: Path = PROCESSED_DIR, root: Path = DATA_ROOT,
                     with_groups: bool = False) -> StreamData:
    features = np.load(Path(processed_dir) / f"{stream_id}.npy", mmap_mode="r")
    n = features.shape[1]
    events = [e for e in load_events(root=root) if e.stream_id == stream_id]
    good = frame_labels([e for e in events if not e.flagged], n).astype(bool)
    bad = frame_labels([e for e in events if e.flagged], n).astype(bool)
    labels = np.zeros(n, dtype=np.int8)
    labels[bad & ~good] = -1
    labels[good] = 1
    falls = _runs(good)
    groups = None
    if with_groups:
        from uwb_falltrack.analysis import frame_groups      # refuses validation streams
        groups = frame_groups(stream_id, root=root)
    return StreamData(stream_id, features, labels, falls, groups)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def load_norm_stats(processed_dir: Path = PROCESSED_DIR) -> dict[str, np.ndarray]:
    return dict(np.load(Path(processed_dir) / "norm_stats.npz"))


def get_window(stream: StreamData, start: int, stats: dict[str, np.ndarray],
               length: int = WINDOW_FRAMES) -> tuple[np.ndarray, np.ndarray]:
    """Normalised features ``(6, length, 88)`` and labels ``(length,)`` from ``start``."""
    if not 0 <= start <= stream.n_frames - length:
        raise ValueError(f"{stream.stream_id}: window [{start}, {start + length}) outside 0..{stream.n_frames}")
    x = normalize(np.asarray(stream.features[:, start:start + length]), stats)
    return x, stream.labels[start:start + length].copy()


@dataclass
class WindowSampler:
    """Draws ``(stream index, start frame)`` pairs for training.

    ``pos_fraction`` of the windows contain a whole evaluated fall at a uniformly random position;
    ``hard_fraction`` start around a random frame of one of ``hard_groups`` (group names, weighted)
    and contain no fall frame at all, evaluated or flagged, so they are true negatives;
    the rest start uniformly at random over all frames.
    """
    streams: list[StreamData]
    length: int = WINDOW_FRAMES
    pos_fraction: float = 0.5
    hard_fraction: float = 0.0
    hard_groups: dict[str, float] = field(default_factory=dict)
    seed: int = 2027

    def __post_init__(self):
        if self.pos_fraction + self.hard_fraction > 1:
            raise ValueError("pos_fraction + hard_fraction must not exceed 1")
        self.rng = np.random.default_rng(self.seed)
        self.falls = [(i, a, b) for i, s in enumerate(self.streams) for a, b in s.falls
                      if b - a <= self.length]
        lengths = np.array([s.n_frames - self.length + 1 for s in self.streams], dtype=np.float64)
        self.stream_weights = lengths / lengths.sum()
        self.hard_frames: dict[str, list[tuple[int, np.ndarray]]] = {}
        if self.hard_fraction > 0:
            from uwb_falltrack.analysis import GROUP_INDEX
            for name in self.hard_groups:
                per_stream = []
                for i, s in enumerate(self.streams):
                    if s.groups is None:
                        raise ValueError("hard negatives need frame groups (load with with_groups=True)")
                    idx = np.flatnonzero(s.groups == GROUP_INDEX[name])
                    if idx.size:
                        per_stream.append((i, idx))
                if per_stream:
                    self.hard_frames[name] = per_stream

    def _positive(self) -> tuple[int, int]:
        i, a, b = self.falls[self.rng.integers(len(self.falls))]
        lo, hi = max(0, b - self.length), min(a, self.streams[i].n_frames - self.length)
        return i, int(self.rng.integers(lo, hi + 1))

    def _hard(self, max_tries: int = 1000) -> tuple[int, int]:
        """A window around a frame of a hard group, containing no fall frame (evaluated or flagged)."""
        names = list(self.hard_frames)
        w = np.array([self.hard_groups[n] for n in names], dtype=np.float64)
        for _ in range(max_tries):
            per_stream = self.hard_frames[names[self.rng.choice(len(names), p=w / w.sum())]]
            sizes = np.array([idx.size for _, idx in per_stream], dtype=np.float64)
            i, idx = per_stream[self.rng.choice(len(per_stream), p=sizes / sizes.sum())]
            frame = int(idx[self.rng.integers(idx.size)])
            start = int(np.clip(frame - int(self.rng.integers(self.length)), 0, self.streams[i].n_frames - self.length))
            if not self.streams[i].labels[start:start + self.length].any():
                return i, start
        raise RuntimeError("could not find a fall-free window around the requested hard groups")

    def _random(self) -> tuple[int, int]:
        i = int(self.rng.choice(len(self.streams), p=self.stream_weights))
        return i, int(self.rng.integers(self.streams[i].n_frames - self.length + 1))

    def sample(self, n: int) -> list[tuple[int, int, str]]:
        """``n`` windows as ``(stream index, start, kind)`` with kind in positive/hard/random."""
        kinds = self.rng.choice(["positive", "hard", "random"], size=n,
                                p=[self.pos_fraction, self.hard_fraction, 1 - self.pos_fraction - self.hard_fraction])
        if self.hard_fraction > 0 and not self.hard_frames:
            raise ValueError("no frames found for the requested hard groups")
        draw = {"positive": self._positive, "hard": self._hard, "random": self._random}
        return [(*draw[k](), str(k)) for k in kinds]


def sliding_starts(n_frames: int, length: int = WINDOW_FRAMES, stride: int = STRIDE_FRAMES) -> list[int]:
    """Window starts covering the whole stream; the last window ends exactly at ``n_frames``."""
    if n_frames < length:
        raise ValueError("stream shorter than one window")
    starts = list(range(0, n_frames - length + 1, stride))
    if starts[-1] != n_frames - length:
        starts.append(n_frames - length)
    return starts


def stitch(n_frames: int, starts: list[int], window_preds: np.ndarray, length: int = WINDOW_FRAMES,
           stride: int = STRIDE_FRAMES) -> np.ndarray:
    """Per-frame predictions from overlapping windows, keeping the centre of each window.

    Window ``k`` owns the frames between the midpoints of its overlaps with its neighbours, so each
    frame is predicted by the window in which it lies furthest from the edges. The first and last
    windows also own the stream edges.
    """
    window_preds = np.asarray(window_preds)
    if window_preds.shape != (len(starts), length):
        raise ValueError("window_preds must have shape (len(starts), length)")
    out = np.full(n_frames, np.nan, dtype=np.float64)
    for k, s in enumerate(starts):
        lo = 0 if k == 0 else (starts[k - 1] + length + s) // 2
        hi = n_frames if k == len(starts) - 1 else (s + length + starts[k + 1]) // 2
        lo, hi = max(lo, s), min(hi, s + length)
        out[lo:hi] = window_preds[k, lo - s:hi - s]
    if np.isnan(out).any():
        raise AssertionError("stitching left frames without a prediction")
    return out
