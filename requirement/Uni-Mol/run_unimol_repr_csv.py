"""Generate Uni-Mol representations for a list of SMILES.

Reads a CSV with one compound per row and writes a CSV of 512-dimensional
Uni-Mol vectors (columns `unimol_000`..`unimol_511`) alongside the input
columns. Use `convert_to_parquet.py` to turn the result into the parquet
layout expected by UniCure.

Usage:
    python run_unimol_repr_csv.py \
        --input_csv  example_smiles.csv \
        --output_csv drugs_unimol.csv \
        --use_cuda

Weights: `unimol_tools` downloads the pre-trained checkpoint from HuggingFace
(`dptech/Uni-Mol-Models`) on first use. For offline runs, place
`mol_pre_all_h_220816.pt` and `mol.dict.txt` in one directory and point the
`UNIMOL_WEIGHT_DIR` environment variable at it.
"""

import argparse
import os

import numpy as np
import pandas as pd
from tqdm import tqdm
from unimol_tools import UniMolRepr


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", type=str, required=True, help="input CSV path")
    parser.add_argument("--output_csv", type=str, required=True, help="output CSV path")
    parser.add_argument("--smiles_col", type=str, default="SMILES", help="SMILES column name (default: SMILES)")
    parser.add_argument("--model_name", type=str, default="unimolv1", choices=["unimolv1", "unimolv2"],
                        help="unimolv1 gives the 512-dim vectors used by UniCure")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="internal batch size; lower it (2 or 1) if the GPU runs out of memory")
    parser.add_argument("--use_cuda", action="store_true", help="run on GPU")
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.input_csv):
        raise FileNotFoundError(f"Input file not found: {args.input_csv}")

    df = pd.read_csv(args.input_csv)
    if args.smiles_col not in df.columns:
        raise ValueError(f"Column '{args.smiles_col}' not found. Available columns: {list(df.columns)}")

    smiles_series = df[args.smiles_col].astype(str).fillna("")

    # unimol_tools reads UNIMOL_WEIGHT_DIR at import time; if it is unset or the
    # files are missing, the weights are downloaded to its default directory.
    model = UniMolRepr(
        data_type="molecule",
        model_name=args.model_name,
        batch_size=args.batch_size,
        use_cuda=args.use_cuda,
    )

    repr_list = []
    dim = None

    for i, smi in tqdm(enumerate(smiles_series), total=len(smiles_series), desc="Extracting"):
        smi = smi.strip()
        if not smi:
            repr_list.append(None)
            continue

        try:
            out = model.get_repr([smi], return_atomic_reprs=False)
            vec = np.array(out["cls_repr"][0], dtype=np.float32)
            if dim is None:
                dim = vec.shape[0]
            repr_list.append(vec)
        except Exception as e:
            print(f"[WARN] row {i} failed, SMILES={smi}, err={e}")
            repr_list.append(None)

    if dim is None:
        raise RuntimeError("No molecule was encoded successfully; check the input SMILES.")

    # Failed rows are kept as NaN so they stay visible instead of silently
    # shrinking the table.
    emb = np.full((len(df), dim), np.nan, dtype=np.float32)
    for i, vec in enumerate(repr_list):
        if vec is not None:
            emb[i] = vec

    emb_cols = [f"unimol_{i:03d}" for i in range(dim)]
    emb_df = pd.DataFrame(emb, columns=emb_cols)

    out_df = pd.concat([df.reset_index(drop=True), emb_df], axis=1)
    out_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    print(f"Done. Output: {args.output_csv}, shape={out_df.shape}")


if __name__ == "__main__":
    main()
