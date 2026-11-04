# Predict the held-out train stream or the val/test streams using CNN-BiLSTM.
import argparse
from pathlib import Path

from uwb_falltrack.models.cnn_lstm_workflow import choose_device, infer_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Predict fall events using CNN-BiLSTM.")
    parser.add_argument("--fold-dir", required=True, type=Path)
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    infer_checkpoint(args.fold_dir, args.split, args.out, choose_device(args.device), args.batch_size)


if __name__ == "__main__":
    main()
