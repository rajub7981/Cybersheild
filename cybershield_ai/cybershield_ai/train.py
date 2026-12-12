"""Train the CyberShield AI models and save them to ./models.

Examples
--------
    python train.py                                   # synthetic data (default)
    python train.py --samples 60000 --stealth 0.15    # larger / harder synthetic set
    python train.py --dataset data/Monday.csv data/Friday-DDos.csv --max-rows 300000
        # real CIC-IDS2017 "MachineLearningCVE" CSVs (download separately)
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from src.config import METRICS_PATH, MODEL_PATH
from src.models import train_detector
from src.pipeline import save_detector, train_default
from src.preprocessing import DataError, load_flow_csv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, default=30000, help="synthetic rows to generate")
    ap.add_argument("--stealth", type=float, default=0.08, help="fraction of stealthy synthetic attacks")
    ap.add_argument("--trees", type=int, default=150, help="Random Forest trees")
    ap.add_argument("--features", type=int, default=16, help="features kept by selection")
    ap.add_argument("--dataset", nargs="+", help="labelled CSV file(s) to train on instead of synthetic data")
    ap.add_argument("--max-rows", type=int, default=300000, help="row cap per CSV when using --dataset")
    args = ap.parse_args()

    try:
        if args.dataset:
            frames = []
            for path in args.dataset:
                df, info = load_flow_csv(path, max_rows=args.max_rows)
                if not info["has_labels"]:
                    raise DataError(f"{path} has no Label column.")
                print(f"Loaded {path}: {info['rows']:,} rows")
                frames.append(df)
            data = pd.concat(frames, ignore_index=True)
            detector = train_detector(data, k_features=args.features, n_estimators=args.trees,
                                      data_source=f"User dataset ({len(data):,} rows, {len(args.dataset)} file(s))")
            save_detector(detector)
        else:
            print(f"Generating {args.samples:,} synthetic flows and training ...")
            detector = train_default(args.samples, args.stealth, args.trees, args.features)
    except (DataError, ValueError, OSError) as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1

    m = detector.metrics["test"]
    print(f"\nHold-out test set ({m['n_samples']:,} flows)")
    print(f"  accuracy           {m['accuracy']:.4f}")
    print(f"  precision (wtd)    {m['precision_weighted']:.4f}")
    print(f"  recall    (wtd)    {m['recall_weighted']:.4f}")
    print(f"  F1        (wtd)    {m['f1_weighted']:.4f}")
    if "shifted_test" in detector.metrics:
        s = detector.metrics["shifted_test"]
        print(f"Stress test (25% stealth attacks): accuracy {s['accuracy']:.4f}, F1 {s['f1_weighted']:.4f}")
    print(f"\nSaved model   -> {MODEL_PATH}\nSaved metrics -> {METRICS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
