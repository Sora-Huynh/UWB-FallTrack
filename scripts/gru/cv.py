"""Run all 13 GRU folds sequentially, then aggregate frozen held-out predictions.

Each child process releases its GPU memory on exit. Progress is mirrored to the
console; large JSON stdout is kept in log files outside each trainer directory.
Resume skips only completed, verified folds and never deletes partial runs.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

import numpy as np
import yaml

from uwb_falltrack.config import DATA_ROOT, PROCESSED_DIR, ROOT, model_dirs
from uwb_falltrack.modeling import (
    load_folds, load_norm_stats, load_protocol,
)

from uwb_falltrack.model_configs.gru import CONFIG, CONFIG_PATH

REPO_ROOT = ROOT
DEFAULT_CONFIG = CONFIG_PATH
REQUIRED_ARTIFACTS = (
    "run.json", "best.pt", "norm_stats.npz", "test_manifest.json",
    "test_report.json", "predictions_test.csv", "test_scores.npz",
    "history.csv", "threshold_trials.json", "tune_report.json",
)


def _now() -> str:
    return datetime.now(timezone(timedelta(hours=7))).isoformat()


def _positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def _console(message: str) -> None:
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(message.encode(encoding, errors="backslashreplace").decode(encoding), flush=True)


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_settings(path: Path, protocol: dict, epochs: int, device: str) -> dict:
    from uwb_falltrack.models.gru.training import _effective_config

    config = (copy.deepcopy(CONFIG) if Path(path).resolve() == CONFIG_PATH.resolve()
              else yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if not isinstance(config, dict) or set(config) - {"seed", "model", "training", "thresholds"}:
        raise ValueError("GRU config must be a mapping with only seed/model/training/thresholds")
    config = copy.deepcopy(config)
    if not isinstance(config.get("training", {}), dict):
        raise ValueError("training must be a mapping")
    config["training"] = {**config.get("training", {}), "epochs": epochs,
                          "device": device, "max_windows_per_stream": None}
    return _effective_config(config, protocol)


def resolve_device(value: str):
    from uwb_falltrack.models.gru.training import resolve_device as implementation
    return implementation(value)


def aggregate_oof(out_dir: Path, *, root: Path) -> dict:
    from uwb_falltrack.models.gru.cv import aggregate_oof as implementation
    return implementation(out_dir, root=root)


def _source_paths() -> tuple[Path, ...]:
    """Enumerate the same source inventory for capture and later verification."""
    paths = []
    for directory in ("src", "scripts", "configs"):
        paths.extend(path for path in (REPO_ROOT / directory).rglob("*")
                     if path.is_file() and path.suffix in {".py", ".yaml", ".json", ".toml"}
                     and "__pycache__" not in path.parts)
    paths.extend(REPO_ROOT.glob("requirements*.txt"))
    paths.extend((REPO_ROOT / "scripts" / "gru").glob("requirements*.txt"))
    if (REPO_ROOT / "pyproject.toml").exists():
        paths.append(REPO_ROOT / "pyproject.toml")
    return tuple(sorted(set(paths)))


def source_provenance() -> dict:
    """Hash the working tree, including uncommitted and new source files."""
    files = {path.relative_to(REPO_ROOT).as_posix(): _sha(path) for path in _source_paths()}
    git = {}
    for key, command in (("git_head", ["git", "rev-parse", "HEAD"]),
                         ("git_status", ["git", "status", "--porcelain"])):
        result = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", check=False)
        git[key] = result.stdout.strip() if result.returncode == 0 else None
    return {**git, "files": files,
            "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def verify_source(provenance: dict) -> None:
    current = {path.relative_to(REPO_ROOT).as_posix() for path in _source_paths()}
    if current != set(provenance["files"]):
        raise ValueError("Source inventory changed during the CV run; use a new run after review")
    for relative, expected in provenance["files"].items():
        path = REPO_ROOT / relative
        if not path.is_file() or _sha(path) != expected:
            raise ValueError(f"Source changed during the CV run: {relative}; use a new run after review")


def verify_frozen_run(cv: dict) -> None:
    verify_source(cv["source_provenance"])
    if yaml.safe_load(Path(cv["config_snapshot"]).read_text(encoding="utf-8")) != cv["config"]:
        raise ValueError("Frozen config snapshot changed during the CV run")


def run_logged(command: list[str], stdout_path: Path, stderr_path: Path, label: str) -> None:
    """Run without a shell, teeing progress but keeping summary JSON off screen."""
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(command, cwd=REPO_ROOT, stdout=stdout, stderr=subprocess.PIPE,
                                   text=True, encoding="utf-8", errors="replace", bufsize=1)
        try:
            assert process.stderr is not None
            for line in process.stderr:
                stderr.write(line)
                stderr.flush()
                _console(f"[{label}] {line.rstrip()}")
            returncode = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
        finally:
            if process.stderr is not None:
                process.stderr.close()
    if returncode:
        raise RuntimeError(f"{label} exited with code {returncode}; see {stderr_path}")


def validate_completed_fold(record: dict, cv: dict, fold) -> dict:
    """Verify provenance and artifacts before accepting or resuming a fold."""
    import torch

    directory = Path(record["run_dir"])
    hashes = {}
    for name in REQUIRED_ARTIFACTS:
        path = directory / name
        if not path.is_file():
            raise ValueError(f"Fold {fold.fold_id}: missing {name}")
        hashes[name] = _sha(path)
    if record.get("artifact_sha256") and record["artifact_sha256"] != hashes:
        raise ValueError(f"Fold {fold.fold_id}: completed artifacts changed")
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    manifest = json.loads((directory / "test_manifest.json").read_text(encoding="utf-8"))
    report = json.loads((directory / "test_report.json").read_text(encoding="utf-8"))
    if (run["fold_id"] != fold.fold_id or run["roles"] != fold.to_dict()
            or run["effective_config"] != cv["config"] or run["protocol"] != cv["protocol"]):
        raise ValueError(f"Fold {fold.fold_id}: run config/protocol/roles differ")
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    if (checkpoint["fold_id"] != fold.fold_id or checkpoint["model_config"] != cv["config"]["model"]
            or checkpoint["threshold"] != run["threshold"] or checkpoint["epoch"] != run["best_epoch"]
            or not 1 <= checkpoint["epoch"] <= cv["epochs"]):
        raise ValueError(f"Fold {fold.fold_id}: checkpoint selection differs")
    if (manifest["role"] != "test" or manifest["stream_ids"] != [fold.test_stream_id]
            or manifest["fold_id"] != fold.fold_id or manifest["threshold"] != run["threshold"]
            or manifest["checkpoint_epoch"] != run["best_epoch"] or manifest["protocol"] != cv["protocol"]):
        raise ValueError(f"Fold {fold.fold_id}: held-out manifest differs")
    if not 0 < float(run["threshold"]) <= 1 or run["threshold"] not in cv["config"]["thresholds"]:
        raise ValueError("Checkpoint threshold must belong to the frozen tuning grid")
    load_norm_stats(directory / "norm_stats.npz", fold=fold)
    with np.load(directory / "test_scores.npz", allow_pickle=False) as scores:
        if scores.files != [fold.test_stream_id]:
            raise ValueError("Held-out scores must contain exactly this fold's test stream")
        values = scores[fold.test_stream_id]
        if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
                or np.any((values < 0) | (values > 1))
                or manifest["n_frames"] != {fold.test_stream_id: len(values)}):
            raise ValueError("Held-out scores do not match manifest")
    primary = report["primary"]
    if any(type(primary[name]) is not int or primary[name] < 0 for name in ("tp", "fp", "fn")):
        raise ValueError("Invalid held-out event counts")
    f1_mean = float(report["ranking_score"]["f1_mean"])
    if not math.isfinite(f1_mean) or not 0 <= f1_mean <= 1:
        raise ValueError("Invalid held-out F1 mean")
    return {"artifact_sha256": hashes, "threshold": run["threshold"], "best_epoch": run["best_epoch"],
            "test_f1_mean": f1_mean, "test_counts": {key: primary[key] for key in ("tp", "fp", "fn")}}


def default_output_dir() -> Path:
    stamp = datetime.now(timezone(timedelta(hours=7))).strftime("%Y%m%d_%H%M%S_%f")
    return model_dirs("gru").results / f"cv13_{stamp}_{uuid4().hex[:8]}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="Fresh CV directory; defaults to a unique timestamped path.")
    parser.add_argument("--resume", action="store_true", help="Verify and skip completed folds in --out.")
    parser.add_argument("--epochs", type=_positive_int, default=10)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args(argv)
    if args.resume and args.out is None:
        parser.error("--resume requires --out")
    out_dir = (args.out or default_output_dir()).resolve()
    state_path = out_dir / "cv_run.json"
    cv = None
    active = None
    state_writable = False
    try:
        protocol = load_protocol()
        config = load_settings(args.config, protocol, args.epochs, args.device)
        resolved_device = str(resolve_device(args.device))
        folds = tuple(sorted(load_folds(), key=lambda fold: fold.fold_id))
        if [fold.fold_id for fold in folds] != list(range(13)):
            raise ValueError("CV requires exactly folds 0 through 12")
        if args.resume:
            cv = json.loads(state_path.read_text(encoding="utf-8"))
            if (cv["config"] != config or cv["protocol"] != protocol or cv["fold_ids"] != list(range(13))
                    or cv["data_root"] != str(args.data_root.resolve())
                    or cv["processed_dir"] != str(args.processed_dir.resolve())
                    or len(cv["folds"]) != 13):
                raise ValueError("Resume settings differ from cv_run.json")
            verify_frozen_run(cv)
            for fold, record in zip(folds, cv["folds"]):
                expected_dir = out_dir / f"fold_{fold.fold_id:02d}"
                if (record["fold_id"] != fold.fold_id or record["roles"] != fold.to_dict()
                        or Path(record["run_dir"]) != expected_dir):
                    raise ValueError("Resume fold roles or paths differ")
                prefix = out_dir / "logs" / f"fold_{fold.fold_id:02d}"
                for name, suffix in (("train_stdout", "_train.stdout.json"), ("train_stderr", "_train.stderr.log"),
                                     ("test_stdout", "_test.stdout.json"), ("test_stderr", "_test.stderr.log")):
                    if record[name] != str(prefix) + suffix:
                        raise ValueError("Resume log paths differ")
                if record["status"] == "completed":
                    validate_completed_fold(record, cv, fold)
                elif expected_dir.exists() and any(expected_dir.iterdir()):
                    raise ValueError(f"Fold {fold.fold_id} is incomplete; preserve it and choose a fresh --out")
        else:
            if out_dir.exists() and any(out_dir.iterdir()):
                raise ValueError("CV output must be fresh or empty; use --resume only for verified completed folds")
            provenance = source_provenance()
            out_dir.mkdir(parents=True, exist_ok=True)
            config_path = out_dir / "config_snapshot.yaml"
            config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            _write_json(out_dir / "protocol_snapshot.json", protocol)
            _write_json(out_dir / "splits_snapshot.json", {"folds": [fold.to_dict() for fold in folds]})
            for relative in provenance["files"]:
                target = out_dir / "source_snapshot" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO_ROOT / relative, target)
            records = []
            for fold in folds:
                prefix = out_dir / "logs" / f"fold_{fold.fold_id:02d}"
                records.append({"fold_id": fold.fold_id, "roles": fold.to_dict(), "status": "pending",
                                "run_dir": str(out_dir / f"fold_{fold.fold_id:02d}"),
                                "train_stdout": str(prefix) + "_train.stdout.json",
                                "train_stderr": str(prefix) + "_train.stderr.log",
                                "test_stdout": str(prefix) + "_test.stdout.json",
                                "test_stderr": str(prefix) + "_test.stderr.log"})
            cv = {"schema_version": 1, "status": "running", "started_at": _now(),
                  "current_fold_id": None, "current_phase": "initializing",
                  "epochs": args.epochs, "device": args.device, "resolved_device": resolved_device,
                  "config": config, "protocol": protocol, "fold_ids": list(range(13)), "folds": records,
                  "data_root": str(args.data_root.resolve()), "processed_dir": str(args.processed_dir.resolve()),
                  "config_snapshot": str(config_path), "source_provenance": provenance}
        cv["status"] = "running"
        cv["updated_at"] = _now()
        state_writable = True
        _write_json(state_path, cv)
        for fold, record in zip(folds, cv["folds"]):
            active = record
            if record["status"] == "completed":
                _console(f"[fold {fold.fold_id:02d}/12] verified; skipping completed fold")
                continue
            verify_frozen_run(cv)
            record.update(status="training", started_at=_now())
            cv.update(current_fold_id=fold.fold_id, current_phase="training", updated_at=_now())
            _write_json(state_path, cv)
            _console(f"[fold {fold.fold_id:02d}/12] training {args.epochs} epochs, all fit windows")
            common = ["--data-root", cv["data_root"], "--processed-dir", cv["processed_dir"]]
            train = [sys.executable, "-X", "utf8", str(REPO_ROOT / "scripts" / "gru" / "train.py"),
                     "--fold", str(fold.fold_id), "--full", "--epochs", str(args.epochs),
                     "--device", args.device, "--config", cv["config_snapshot"], "--out", record["run_dir"], *common]
            run_logged(train, Path(record["train_stdout"]), Path(record["train_stderr"]),
                       f"fold {fold.fold_id:02d} train")
            verify_frozen_run(cv)
            record["status"] = "predicting"
            cv.update(current_phase="predicting", updated_at=_now())
            _write_json(state_path, cv)
            predict = [sys.executable, "-X", "utf8", str(REPO_ROOT / "scripts" / "gru" / "predict.py"),
                       "--run-dir", record["run_dir"], "--role", "test", "--device", args.device, *common]
            run_logged(predict, Path(record["test_stdout"]), Path(record["test_stderr"]),
                       f"fold {fold.fold_id:02d} test")
            record.update(validate_completed_fold(record, cv, fold))
            record.update(status="completed", finished_at=_now())
            cv.update(current_phase="fold_completed", updated_at=_now())
            _write_json(state_path, cv)
            _console(f"[fold {fold.fold_id:02d}/12] complete; test F1_mean={record['test_f1_mean']:.4f}")
        active = None
        verify_frozen_run(cv)
        cv["status"] = "aggregating"
        cv.update(current_fold_id=None, current_phase="aggregating", updated_at=_now())
        _write_json(state_path, cv)
        aggregate = aggregate_oof(out_dir, root=args.data_root)
        cv.update(status="completed", current_phase="completed", finished_at=_now(), oof=aggregate)
        _write_json(state_path, cv)
        _console(f"All 13 folds complete. Results: {out_dir}")
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, yaml.YAMLError, KeyboardInterrupt) as exc:
        if state_writable and cv is not None and state_path.exists():
            cv.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error=str(exc), updated_at=_now())
            if active is not None and active["status"] != "completed":
                active["status"] = cv["status"]
            _write_json(state_path, cv)
        _console(f"GRU CV stopped: {exc}")
        return 130 if isinstance(exc, KeyboardInterrupt) else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
