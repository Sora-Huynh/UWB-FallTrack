"""Frame groups for error analysis: which activity, join or fall phase each frame belongs to.

Built from ``streams_composition.csv`` and ``streams_events.csv``. These files describe how the
train and validation streams were assembled; they are for analysis only and must never be a model
input (the test streams come without them).

Analysis uses the training streams only: the validation streams are kept for the final evaluation
(``docs/train_only_redesign.md``). ``joins`` and ``frame_groups`` refuse a validation stream unless
``allow_validation=True``, which is meant for the error analysis after the final evaluation.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np

from uwb_falltrack.io import DATA_ROOT, RATE_HZ, load_events, stream_path

JOIN_HALF_WIDTH_S = 1.0     # a join zone covers this many seconds on each side of the join centre

ADL_LABELS = [
    "Boire", "Dormir", "Enfiler_une_veste", "Faire_menage", "Faire_pates", "Faire_the",
    "Faire_vaisselle", "Laver_dents", "Laver_mains", "Lire_livre", "Manger", "Marcher",
    "Mettre_des_chaussures", "Prendre_medicaments", "Utiliser_ordinateur",
]
OTHER_LABELS = ["Autre", "Empty"]

# Order = priority: when a frame matches several groups, the earliest one wins.
GROUPS: list[str] = [
    "fall",             # inside an evaluated fall
    "fall_flagged",     # inside a fall flagged as low quality, needs_review or ignore
    "join_adl_adl",     # within JOIN_HALF_WIDTH_S of a join, by the kinds of the two pieces
    "join_adl_fall",
    "join_fall_adl",
    "join_fall_fall",
    "join_other",       # any join involving an "other" piece (Autre / Empty)
    "pre_fall",         # fall piece, before the fall
    "post_fall",        # fall piece, after the fall (person on the floor)
    *ADL_LABELS,
    *OTHER_LABELS,
]
GROUP_INDEX = {name: i for i, name in enumerate(GROUPS)}

_JOIN_GROUP = {("adl", "adl"): "join_adl_adl", ("adl", "fall"): "join_adl_fall",
               ("fall", "adl"): "join_fall_adl", ("fall", "fall"): "join_fall_fall"}


@lru_cache(maxsize=None)
def _pieces(root: Path = DATA_ROOT) -> dict[str, list[dict]]:
    """Composition rows per stream, sorted by start time."""
    with (Path(root) / "streams_composition.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_stream: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_stream[row["stream_id"]].append(row)
    for pieces in by_stream.values():
        pieces.sort(key=lambda r: float(r["t_start"]))
    return dict(by_stream)


@lru_cache(maxsize=None)
def _events(root: Path = DATA_ROOT) -> dict:
    return {event.event_id: event for event in load_events(root=root)}


def stream_length(stream_id: str, root: Path = DATA_ROOT) -> int:
    """Number of frames ``T`` of a stream, read from the HDF5 header only."""
    with h5py.File(stream_path(stream_id, root), "r") as handle:
        return handle["cir"].shape[1]


def _frames(t_start: float, t_end: float, n_frames: int, rate_hz: int = RATE_HZ) -> slice:
    """Frames ``[round(t_start * rate), round(t_end * rate))``, as in ``io.frame_labels``."""
    return slice(max(0, int(round(t_start * rate_hz))), min(n_frames, int(round(t_end * rate_hz))))


def _check_split(stream_id: str, allow_validation: bool) -> None:
    if stream_id.startswith("val") and not allow_validation:
        raise ValueError(f"{stream_id} is a validation stream; analysis uses the training streams only "
                         "(pass allow_validation=True only for the final evaluation)")


def joins(stream_id: str, root: Path = DATA_ROOT, allow_validation: bool = False) -> list[dict]:
    """Joins of a stream: ``time`` (centre of the crossfade, s), ``group``, ``before`` and ``after`` piece ids."""
    _check_split(stream_id, allow_validation)
    pieces = _pieces(root)[stream_id]
    out = []
    for prev, nxt in zip(pieces, pieces[1:]):
        kinds = (prev["kind"], nxt["kind"])
        out.append({
            "time": (float(nxt["t_start"]) + float(prev["t_end"])) / 2,
            "overlap_s": float(prev["t_end"]) - float(nxt["t_start"]),
            "group": _JOIN_GROUP.get(kinds, "join_other"),
            "before": prev["segment_id"],
            "after": nxt["segment_id"],
        })
    return out


def frame_groups(stream_id: str, root: Path = DATA_ROOT, allow_validation: bool = False) -> np.ndarray:
    """Group index of every frame, shape ``(T,)`` int16, indices into ``GROUPS``.

    Groups are painted from the lowest to the highest priority, so the highest one wins:
    activity label -> pre/post fall -> join zones -> flagged fall -> evaluated fall.
    """
    _check_split(stream_id, allow_validation)
    n_frames = stream_length(stream_id, root)
    groups = np.full(n_frames, -1, dtype=np.int16)
    pieces = _pieces(root)[stream_id]
    events = _events(root)

    # 1. activity label of each piece (fall pieces are refined in step 2)
    for piece in pieces:
        label = piece["label"]
        if piece["kind"] == "fall":
            label = "pre_fall"
        elif label not in GROUP_INDEX:
            raise ValueError(f"{stream_id}: unknown label {label!r}")
        groups[_frames(float(piece["t_start"]), float(piece["t_end"]), n_frames)] = GROUP_INDEX[label]

    # 2. fall pieces: frames after the fall are post_fall (frames before stay pre_fall)
    for piece in pieces:
        if piece["kind"] == "fall":
            event = events[piece["segment_id"]]
            groups[_frames(event.t_end, float(piece["t_end"]), n_frames)] = GROUP_INDEX["post_fall"]

    # 3. join zones
    for join in joins(stream_id, root, allow_validation):
        zone = _frames(join["time"] - JOIN_HALF_WIDTH_S, join["time"] + JOIN_HALF_WIDTH_S, n_frames)
        groups[zone] = GROUP_INDEX[join["group"]]

    # 4. falls: flagged first, then evaluated, so an evaluated fall always wins
    stream_events = [events[p["segment_id"]] for p in pieces if p["kind"] == "fall"]
    for flagged, name in ((True, "fall_flagged"), (False, "fall")):
        for event in stream_events:
            if event.flagged == flagged:
                groups[_frames(event.t_start, event.t_end, n_frames)] = GROUP_INDEX[name]

    if (groups < 0).any():
        raise ValueError(f"{stream_id}: {(groups < 0).sum()} frames not covered by any piece")
    return groups
