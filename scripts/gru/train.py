"""Train one GRU fold with an explicit smoke or full fit-window selection.

Only the fold's fit and tune streams are accessed. A smoke run limits fitting
to four windows per fit stream and two epochs; tune inference remains complete.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4

import yaml

from uwb_falltrack.config import DATA_ROOT, PROCESSED_DIR, ROOT, model_dirs
from uwb_falltrack.modeling import get_fold, load_protocol

from uwb_falltrack.model_configs.gru import CONFIG, CONFIG_PATH

REPO_ROOT = ROOT
DEFAULT_CONFIG = CONFIG_PATH


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def load_config(path: Path, protocol: dict) -> dict:
    """Safely parse and validate settings before the trainer can access data."""
    from uwb_falltrack.models.gru.training import _effective_config

    value = (copy.deepcopy(CONFIG) if Path(path).resolve() == CONFIG_PATH.resolve()
             else yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise ValueError("GRU YAML must contain a mapping")
    if set(value) - {"seed", "model", "training", "thresholds"}:
        raise ValueError("Unknown top-level GRU config setting")
    # Full CLI runs default to all fit windows, even with a partial custom YAML.
    merged = copy.deepcopy(value)
    training = merged.get("training", {})
    if not isinstance(training, dict):
        raise ValueError("training must be a mapping")
    merged["training"] = {"epochs": 10, "max_windows_per_stream": None, **training}
    return _effective_config(merged, protocol)


def run_training(*args, **kwargs):
    """Import Torch-dependent training only when requested by this command."""
    from uwb_falltrack.models.gru.training import run_training as implementation
    return implementation(*args, **kwargs)


def resolve_device(value: str):
    from uwb_falltrack.models.gru.training import resolve_device as implementation
    return implementation(value)


def default_output_dir(fold_id: int, mode: str) -> Path:
    stamp = datetime.now(timezone(timedelta(hours=7))).strftime("%Y%m%d_%H%M%S_%f")
    return model_dirs("gru").results / f"fold{fold_id:02d}_{mode}_{stamp}_{uuid4().hex[:8]}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fold", type=int, choices=range(13), default=0)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--out", type=Path, help="New or empty run directory.")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true", help="Two epochs, at most four windows per fit stream.")
    modes.add_argument("--full", action="store_true", help="Use the model settings (all fit windows by default).")
    parser.add_argument("--epochs", type=_positive_int, help="Explicit epoch override after mode selection.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"),
                        help="Override training.device; auto prefers an available CUDA GPU.")
    args = parser.parse_args(argv)

    try:
        protocol = load_protocol()
        config = load_config(args.config, protocol)
        if args.smoke:
            config["training"].update(epochs=2, max_windows_per_stream=4)
        if args.epochs is not None:
            config["training"]["epochs"] = args.epochs
        if args.device is not None:
            config["training"]["device"] = args.device
        # A missing requested GPU must fail before the trainer can create output or read data.
        resolve_device(config["training"]["device"])
        fold = get_fold(args.fold)
        mode = "smoke" if args.smoke else "full"
        out_dir = args.out if args.out is not None else default_output_dir(fold.fold_id, mode)
        summary = run_training(
            fold, protocol, config, out_dir,
            processed_dir=args.processed_dir, root=args.data_root,
        )
        print(json.dumps({"mode": mode, "run_dir": str(out_dir.resolve()), "run": summary},
                         ensure_ascii=True, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, yaml.YAMLError) as exc:
        print(f"GRU training failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
