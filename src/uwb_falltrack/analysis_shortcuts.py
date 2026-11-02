"""Train-only shortcut diagnostics; no composition field is a predictor.

Use the unnormalised log-amplitude cache written by scripts/lightgbm_3layer/run_preprocessing.py.
Only frame-difference channels enter the diagnostics. Range is in pooled-bin
units, not metres. No official event-level score is computed here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d, minimum_filter1d, maximum_filter1d
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from uwb_falltrack.analysis import ADL_LABELS, GROUPS, frame_groups, _events, _pieces
from uwb_falltrack.io import RATE_HZ, list_streams
from uwb_falltrack.preprocess import CHANNEL_NAMES

POSITION_COLUMNS = [f"position_r{r}" for r in range(3)]
ENERGY_COLUMNS = ["log_energy_total"]
RADAR_ENERGY_COLUMNS = [f"log_energy_r{r}" for r in range(3)]
MODEL_COLUMNS = {
    "position": POSITION_COLUMNS,
    "energy_total": ENERGY_COLUMNS,
    "energy_per_radar": RADAR_ENERGY_COLUMNS,
    "position_plus_energy": POSITION_COLUMNS + ENERGY_COLUMNS,
}


def motion_features(log_features: np.ndarray, log_eps: float = 1e-7,
                    smooth_frames: int = 25, chunk_frames: int = 4096) -> pd.DataFrame:
    """Undo log, square amplitude, smooth moments, then compute centroids.

    Input is the ORIGINAL .npy cache (6,T,88), never load_features() output.
    C[r,t] = smooth(sum_b b*A[r,t,b]^2) / smooth(sum_b A[r,t,b]^2).
    Each centroid uses only that radar's motion; amplitude scale cancels.
    Only channels 0..2 are read. Chunking bounds temporary RAM use.
    """
    x = log_features
    if x.ndim != 3 or x.shape[0] != 6 or x.shape[2] != 88 or x.shape[1] == 0:
        raise ValueError("Expected nonempty unnormalised cache (6,T,88)")
    if not np.isfinite(log_eps) or log_eps <= 0:
        raise ValueError("log_eps must be finite and positive")
    if smooth_frames < 1 or int(smooth_frames) != smooth_frames or chunk_frames < 1:
        raise ValueError("Invalid smoothing/chunk size")
    n = x.shape[1]
    energy = np.empty((3, n), dtype=np.float64)
    moment = np.empty_like(energy)
    bins = np.arange(88, dtype=np.float64)
    for start in range(0, n, chunk_frames):
        stop = min(n, start + chunk_frames)
        block = np.asarray(x[:3, start:stop], dtype=np.float64)
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite frame-difference cache")
        with np.errstate(over="raise", invalid="raise"):
            power = np.maximum(np.exp(block) - log_eps, 0.0) ** 2
        energy[:, start:stop] = power.sum(axis=2)
        moment[:, start:stop] = power @ bins
    energy = uniform_filter1d(energy, size=int(smooth_frames), axis=1, mode="nearest")
    moment = uniform_filter1d(moment, size=int(smooth_frames), axis=1, mode="nearest")
    # log(float32(eps)) roundoff must not produce a spurious centre for silence.
    valid = energy > 88 * (log_eps * 1e-5) ** 2
    position = np.full_like(energy, np.nan)
    np.divide(moment, energy, out=position, where=valid)
    position = np.clip(position, 0, 87)
    out = {POSITION_COLUMNS[r]: position[r] for r in range(3)}
    out.update({RADAR_ENERGY_COLUMNS[r]: np.log(np.maximum(energy[r], 1e-20)) for r in range(3)})
    out[ENERGY_COLUMNS[0]] = np.log(np.maximum(energy.sum(axis=0), 1e-20))
    return pd.DataFrame(out)


def build_table(root: Path, processed_dir: Path, stride: int = 5,
                smooth_frames: int = 25, expected_streams: int = 13):
    """Sample a fixed time grid, not a label-dependent sample. Return rows and counts.

    Metadata supplies targets, provenance and exclusion masks only. Flagged fall
    pieces are excluded IN FULL (also pre/post) from the pre_fall diagnostic.
    Neither EMA, segment ids nor activity labels enter MODEL_COLUMNS.
    """
    root, processed_dir = Path(root), Path(processed_dir)
    if stride < 1 or int(stride) != stride:
        raise ValueError("stride must be a positive integer")
    streams = list_streams("train", root)
    if len(streams) != expected_streams or any(not s.startswith("train_") for s in streams):
        raise ValueError(f"Expected {expected_streams} train streams; found {streams}")
    params = json.loads((processed_dir / "params.json").read_text(encoding="utf-8"))
    if params.get("channels") != CHANNEL_NAMES or params.get("pool") != 2 or params.get("range_keep") != [4, 180]:
        raise ValueError("Cache settings differ from the documented (6,T,88) pipeline")
    pieces, events = _pieces(root), _events(root)
    tables, counts = [], []
    for sid in streams:
        cache_path = processed_dir / f"{sid}.npy"
        if not cache_path.is_file():
            raise FileNotFoundError(f"Missing {cache_path}; run scripts/lightgbm_3layer/run_preprocessing.py with your data")
        x = np.load(cache_path, mmap_mode="r", allow_pickle=False)
        g = frame_groups(sid, root=root)
        if x.shape[1] != len(g):
            raise ValueError(f"{sid}: cache and annotation lengths disagree")
        features = motion_features(x, float(params["log_eps"]), smooth_frames)
        ix = np.arange(0, len(g), stride, dtype=int)
        rows = features.iloc[ix].copy().reset_index(drop=True)
        rows["stream_id"], rows["frame"] = sid, ix
        rows["time_s"] = ix / RATE_HZ
        rows["group"] = np.asarray(GROUPS, dtype=object)[g[ix]]
        # Group priority can cut one segment into several runs. Keep true segment
        # ids for counts only; do not infer recording count from group runs.
        segment = np.full(len(g), "", dtype=object)
        clean_piece = np.ones(len(g), dtype=bool)
        for p in pieces[sid]:
            a = max(0, round(float(p["t_start"]) * RATE_HZ))
            b = min(len(g), round(float(p["t_end"]) * RATE_HZ))
            segment[a:b] = p["segment_id"]
            if p["kind"] == "fall" and events[p["segment_id"]].flagged:
                clean_piece[a:b] = False
        # Prevent pre_fall from seeing actual fall motion through centred smoothing.
        lo = minimum_filter1d(g, size=smooth_frames, mode="nearest")
        hi = maximum_filter1d(g, size=smooth_frames, mode="nearest")
        rows["context_pure"] = (lo[ix] == hi[ix])
        rows["segment_id"] = segment[ix]
        rows["clean_piece"] = clean_piece[ix]
        tables.append(rows)
        for name in GROUPS:
            selected = rows["group"].eq(name)
            counts.append(dict(stream_id=sid, group=name,
                               frames=int(np.sum(g == GROUPS.index(name))),
                               sampled_frames=int(selected.sum()),
                               represented_segments=int(rows.loc[selected, "segment_id"].nunique()),
                               clean_sampled_frames=int((selected & rows["clean_piece"]).sum())))
        del x, features
    return pd.concat(tables, ignore_index=True), pd.DataFrame(counts)


def select_task(table: pd.DataFrame, task: str) -> pd.DataFrame:
    """Tasks have identical samples for every competing model."""
    if task == "fall_vs_adl":
        positive, negative = "fall", ADL_LABELS
    elif task == "fall_vs_clean_background":
        positive, negative = "fall", ["pre_fall", "post_fall", *ADL_LABELS, "Autre", "Empty"]
    elif task == "pre_fall_vs_adl":
        positive, negative = "pre_fall", ADL_LABELS
    else:
        raise ValueError(f"Unknown task {task!r}")
    mask = table["group"].isin([positive, *negative]) & table["context_pure"]
    if task == "pre_fall_vs_adl":
        mask &= table["clean_piece"]
    out = table.loc[mask].copy().reset_index(drop=True)
    out["target"] = out["group"].eq(positive).astype(np.int8)
    if not len(out):
        raise ValueError(f"No eligible rows for {task}")
    return out


def evaluate_loso(rows: pd.DataFrame, model_names=("position", "energy_total",
                  "energy_per_radar", "position_plus_energy")):
    """Fixed-C logistic regression; imputer/scaler fit anew on each fold's train.

    Fold AUCs are primary. Pooled OOF AUC is descriptive because scores from
    different fitted models need not have the same calibration. Single-class
    folds are explicitly retained with NaN AUC, never silently dropped.
    """
    if not len(rows) or not rows["stream_id"].str.startswith("train_").all():
        raise ValueError("Only nonempty training-stream tables are allowed")
    if rows["stream_id"].nunique() < 2:
        raise ValueError("Need at least two distinct training streams")
    for name in model_names:
        if name not in MODEL_COLUMNS:
            raise ValueError(f"Unknown model {name}")
    rows = rows.reset_index(drop=True)
    y = rows["target"].to_numpy()
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("target must be binary")
    groups = rows["stream_id"].to_numpy()
    predictions = rows[["stream_id", "frame", "time_s", "group", "target"]].copy()
    metrics, coefficients = [], []
    for name in model_names:
        cols = MODEL_COLUMNS[name]
        predictions[name] = np.nan
        for train, test in LeaveOneGroupOut().split(rows, y, groups):
            sid = groups[test[0]]
            info = dict(model=name, stream_id=sid, n_train=len(train), n_test=len(test),
                        positives=int(y[test].sum()), negatives=int((y[test] == 0).sum()))
            if len(np.unique(y[train])) < 2:
                metrics.append(dict(**info, auc=np.nan, status="single_class_train"))
                continue
            pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                 StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced",
                                                                      max_iter=2000, random_state=42))
            pipe.fit(rows.iloc[train][cols], y[train])
            scores = pipe.predict_proba(rows.iloc[test][cols])[:, 1]
            predictions.loc[test, name] = scores
            auc = roc_auc_score(y[test], scores) if len(np.unique(y[test])) == 2 else np.nan
            metrics.append(dict(**info, auc=auc, status="ok" if np.isfinite(auc) else "single_class_test"))
            for col, coef in zip(cols, pipe[-1].coef_[0]):
                coefficients.append(dict(model=name, stream_id=sid, feature=col, coefficient=float(coef)))
    return pd.DataFrame(metrics), predictions, pd.DataFrame(coefficients)


def summarize_auc(metrics: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    summary = []
    for model, folds in metrics.groupby("model", sort=False):
        a = folds["auc"].dropna()
        usable = predictions[model].notna()
        pooled = (roc_auc_score(predictions.loc[usable, "target"], predictions.loc[usable, model])
                  if usable.any() and predictions.loc[usable, "target"].nunique() == 2 else np.nan)
        summary.append(dict(model=model, valid_folds=len(a), total_folds=len(folds),
                            macro_auc=a.mean(), sd_auc=a.std(ddof=1), min_auc=a.min(),
                            max_auc=a.max(), pooled_oof_auc=pooled))
    return pd.DataFrame(summary)


def per_activity_auc(predictions: pd.DataFrame, positive: str,
                     model_names=("position", "energy_total")) -> pd.DataFrame:
    """Hold-out fall/pre_fall vs each ADL, with support counts in each stream."""
    result = []
    for sid, stream in predictions.groupby("stream_id"):
        for activity in ADL_LABELS:
            subset = stream[stream["group"].isin([positive, activity])]
            for model in model_names:
                valid = subset[model].notna()
                y = subset.loc[valid, "group"].eq(positive)
                auc = roc_auc_score(y, subset.loc[valid, model]) if y.nunique() == 2 else np.nan
                result.append(dict(stream_id=sid, activity=activity, model=model,
                                   positives=int(y.sum()), negatives=int((~y).sum()), auc=auc))
    return pd.DataFrame(result)
