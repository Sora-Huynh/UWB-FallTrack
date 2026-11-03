"""Load ABC2027 UWB streams and their fall annotations."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from uwb_falltrack.config import DATA_ROOT  # noqa: F401  (re-exported)

RATE_HZ = 50
N_RADARS = 3
N_BINS = 368



@dataclass(frozen=True)
class FallEvent:
    stream_id: str
    event_id: str
    t_start: float
    t_end: float
    fall_type: str
    quality: str
    needs_review: bool
    ignore: bool

    @property
    def flagged(self) -> bool:
        """True when the official test scoring treats this fall as an ignore zone."""
        return self.ignore or self.quality == "low" or self.needs_review


def _as_bool(text: str) -> bool:
    return text.strip().lower() in {"1", "true", "yes"}


def stream_path(stream_id: str, root: Path = DATA_ROOT) -> Path:
    """``val_03`` -> ``<root>/streams/val/stream_03.h5``."""
    split, index = stream_id.rsplit("_", 1)
    return Path(root) / "streams" / split / f"stream_{index}.h5"


def list_streams(split: str, root: Path = DATA_ROOT) -> list[str]:
    """Stream ids of one split, e.g. ``["val_00", ..., "val_04"]``."""
    files = sorted((Path(root) / "streams" / split).glob("stream_*.h5"))
    return [f"{split}_{path.stem.split('_')[1]}" for path in files]


def streams_in(folder: Path) -> dict[str, Path]:
    """``stream_XX.h5`` files of any folder, with the ids of the official ``abc2027.evaluate.stream_durations``:
    ``test_XX`` in a folder named ``train``, ``val`` or ``test``, ``stream_XX`` in any other folder; a
    folder without stream files is scanned one level down."""
    folder = Path(folder)
    files = sorted(folder.glob("stream_*.h5"))
    if not files:
        return {sid: p for child in sorted(d for d in folder.iterdir() if d.is_dir()) for sid, p in streams_in(child).items()}
    split = folder.name if folder.name in {"train", "val", "test"} else "stream"
    return {f"{split}_{int(path.stem.split('_')[1]):02d}": path for path in files}


def load_stream_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return ``cir`` with shape ``(3, T, 368)`` float32 and ``t`` in seconds."""
    with h5py.File(path, "r") as handle:
        return handle["cir"][:], handle["t"][:]


def load_stream(stream_id: str, root: Path = DATA_ROOT) -> tuple[np.ndarray, np.ndarray]:
    return load_stream_file(stream_path(stream_id, root))


def load_events(split: str | None = None, root: Path = DATA_ROOT) -> list[FallEvent]:
    """Annotated falls from ``streams_events.csv``, optionally restricted to one split."""
    with (Path(root) / "streams_events.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    events = [
        FallEvent(
            stream_id=row["stream_id"],
            event_id=row["event_id"],
            t_start=float(row["t_start"]),
            t_end=float(row["t_end"]),
            fall_type=row["fall_type"],
            quality=row["quality"],
            needs_review=_as_bool(row["needs_review"]),
            ignore=_as_bool(row["ignore"]),
        )
        for row in rows
    ]
    if split is not None:
        events = [event for event in events if event.stream_id.startswith(f"{split}_")]
    return events


def frame_labels(events: list[FallEvent], n_frames: int, rate_hz: int = RATE_HZ) -> np.ndarray:
    """Binary mask of length ``n_frames``: 1 inside an annotated fall, 0 elsewhere."""
    labels = np.zeros(n_frames, dtype=np.uint8)
    for event in events:
        start = max(0, int(round(event.t_start * rate_hz)))
        end = min(n_frames, int(round(event.t_end * rate_hz)))
        labels[start:end] = 1
    return labels


def stream_labels(stream_id: str, n_frames: int, root: Path = DATA_ROOT) -> np.ndarray:
    """``(T,)`` int8 per frame: 1 inside an evaluated fall, 0 elsewhere, -1 inside a flagged fall
    (low quality, needs review or ignore: masked, neither a fall nor a non-fall)."""
    events = [e for e in load_events(root=root) if e.stream_id == stream_id]
    good = frame_labels([e for e in events if not e.flagged], n_frames).astype(bool)
    bad = frame_labels([e for e in events if e.flagged], n_frames).astype(bool)
    labels = np.zeros(n_frames, dtype=np.int8)
    labels[bad & ~good] = -1
    labels[good] = 1
    return labels
