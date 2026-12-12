"""Write a synthetic, labelled flow dataset to CSV.

    python generate_dataset.py                       # data/demo_traffic.csv, 6000 rows
    python generate_dataset.py --samples 20000 --out data/big.csv --stealth 0.15

The output is SYNTHETIC (see src/data_generator.py). It uses a different random
seed from the training data, so it is safe for demonstrating the Upload workflow.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import DEMO_DATASET_PATH, DEMO_SEED
from src.data_generator import generate_dataset


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, default=6000)
    ap.add_argument("--stealth", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=DEMO_SEED)
    ap.add_argument("--out", type=Path, default=DEMO_DATASET_PATH)
    args = ap.parse_args()

    df = generate_dataset(args.samples, stealth_frac=args.stealth, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} synthetic flows to {args.out}")
    print(df["Label"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
