"""Read and write submission CSVs in the official format."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

COLUMNS = ["stream_id", "t_start", "t_end", "score", "t_alarm"]


@dataclass(frozen=True)
class Prediction:
    stream_id: str
    t_start: float
    t_end: float
    score: float
    t_alarm: float | None = None


def write_submission(predictions: list[Prediction], path: Path) -> None:
    """Write predictions sorted by stream and start time; ``t_start < t_end`` is enforced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for p in sorted(predictions, key=lambda p: (p.stream_id, p.t_start)):
            if not p.t_start < p.t_end:
                raise ValueError(f"{p.stream_id}: t_start {p.t_start} must be before t_end {p.t_end}")
            alarm = p.t_start if p.t_alarm is None else p.t_alarm
            writer.writerow([p.stream_id, f"{p.t_start:.3f}", f"{p.t_end:.3f}", f"{p.score:.6f}", f"{alarm:.3f}"])


def read_submission(path: Path) -> list[Prediction]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return [
            Prediction(
                stream_id=row["stream_id"],
                t_start=float(row["t_start"]),
                t_end=float(row["t_end"]),
                score=float(row["score"]),
                t_alarm=float(row["t_alarm"]) if row.get("t_alarm") else None,
            )
            for row in csv.DictReader(handle)
        ]
