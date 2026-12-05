"""Convert Uni-Mol CSV representations into the parquet layout used by UniCure.

UniCure loads drug embeddings as a DataFrame indexed by drug name with
string columns "0".."511" (see `preprocessing.py`, which looks drugs up via
`.index`).  `run_unimol_repr_csv.py` emits a flat CSV instead
(`drug, SMILES, unimol_000 ... unimol_511`), so this script bridges the two.

Usage:
    python convert_to_parquet.py \
        --input_csv  ./drugs_unimol.csv \
        --output_parquet ./data/lincs2020/lincs2020_unimol_emb.parquet \
        --name_col drug
"""

import argparse
import sys

import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert Uni-Mol CSV output to UniCure parquet layout."
    )
    parser.add_argument("--input_csv", required=True,
                        help="CSV produced by run_unimol_repr_csv.py")
    parser.add_argument("--output_parquet", required=True,
                        help="Destination parquet path")
    parser.add_argument("--name_col", default="drug",
                        help="Column holding the drug name used as the index (default: drug)")
    parser.add_argument("--prefix", default="unimol_",
                        help="Prefix of the embedding columns (default: unimol_)")
    parser.add_argument("--drop_na", action="store_true",
                        help="Drop rows whose embedding contains NaN (failed SMILES)")
    return parser.parse_args()


def main():
    args = parse_args()

    df = pd.read_csv(args.input_csv)

    if args.name_col not in df.columns:
        sys.exit(f"[ERROR] Column '{args.name_col}' not found. "
                 f"Available columns: {list(df.columns)[:8]} ...")

    emb_cols = [c for c in df.columns if c.startswith(args.prefix)]
    if not emb_cols:
        sys.exit(f"[ERROR] No columns start with '{args.prefix}'. "
                 f"Available columns: {list(df.columns)[:8]} ...")

    # Keep the embedding columns in their original order (unimol_000 .. unimol_511).
    emb = df[emb_cols].apply(pd.to_numeric, errors="coerce").astype(np.float64)
    names = df[args.name_col].astype(str).str.strip()

    emb.index = pd.Index(names, name=None)
    emb.index.name = None

    n_before = len(emb)
    if args.drop_na:
        emb = emb.dropna(how="any")
    n_dup = int(emb.index.duplicated().sum())
    if n_dup:
        print(f"[WARN] {n_dup} duplicated drug names; keeping the first occurrence.")
        emb = emb[~emb.index.duplicated(keep="first")]

    # UniCure reads these as string column labels "0".."511".
    emb.columns = [str(i) for i in range(emb.shape[1])]

    emb.to_parquet(args.output_parquet)

    print(f"[INFO] {n_before} rows -> {len(emb)} rows x {emb.shape[1]} dims")
    print(f"[INFO] index: drug names, columns: '0'..'{emb.shape[1] - 1}', dtype: float64")
    print(f"[INFO] Saved -> {args.output_parquet}")


if __name__ == "__main__":
    main()
