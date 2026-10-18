"""Load ABC2027 UWB streams and their fall annotations."""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

RATE_HZ = 50
N_RADARS = 3
N_BINS = 368

# The challenge package is unpacked under data/raw; UWB_DATA_ROOT overrides it.
DATA_ROOT = Path(
    os.environ.get(
        "UWB_DATA_ROOT",
        Path(__file__).resolve().parents[2] / "data" / "raw" / "abc2027_uwb_train_v1",
    )
)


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


def load_stream(stream_id: str, root: Path = DATA_ROOT) -> tuple[np.ndarray, np.ndarray]:
    """Return ``cir`` with shape ``(3, T, 368)`` float32 and ``t`` in seconds."""
    with h5py.File(stream_path(stream_id, root), "r") as handle:
        return handle["cir"][:], handle["t"][:]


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
