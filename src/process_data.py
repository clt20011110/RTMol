"""Split a training parquet file into fixed-size round shards."""

import argparse
import os
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Shard a training parquet into per-round chunks.")
    parser.add_argument("--input", required=True, help="Path to input train.parquet")
    parser.add_argument("--output_dir", required=True, help="Directory to save train_{i}.parquet shards")
    parser.add_argument("--shard_size", type=int, default=640, help="Number of samples per shard")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    df = pd.read_parquet(args.input).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    num_batches = len(df) // args.shard_size
    for i in range(num_batches):
        batch_df = df.iloc[i * args.shard_size : (i + 1) * args.shard_size]
        batch_df.to_parquet(os.path.join(args.output_dir, f"train_{i}.parquet"), index=False)
    print(f"Saved {num_batches} shards ({args.shard_size} rows each) to {args.output_dir}")


if __name__ == "__main__":
    main()
