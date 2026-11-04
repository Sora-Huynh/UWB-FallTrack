# Run from the project root after pip install -e .
import argparse
from pathlib import Path

from uwb_falltrack.config import model_dirs
from uwb_falltrack.models.cnn_lstm_workflow import aggregate_oof, choose_device, train_fold


def main():
    parser = argparse.ArgumentParser(description="Train the standalone CNN-BiLSTM model.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fold", type=int, choices=range(13))
    group.add_argument("--all-folds", action="store_true")
    group.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--run-dir", type=Path, default=model_dirs("cnn_lstm").results / "run_01")
    args = parser.parse_args()
    if args.aggregate_only:
        aggregate_oof(args.run_dir)
        return
    device = choose_device(args.device)
    for i in range(13) if args.all_folds else [args.fold]:
        train_fold(i, args.run_dir, device, args.epochs, args.batch_size)
    if args.all_folds:
        aggregate_oof(args.run_dir)


if __name__ == "__main__":
    main()
