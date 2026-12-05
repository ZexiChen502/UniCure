# Drug Embedding Generation with Uni-Mol

UniCure represents each chemical perturbation with a **512-dimensional Uni-Mol
representation**. This guide explains how to generate those vectors for drugs
that are not already covered by the embeddings shipped with the released data,
and how to store them in the layout the training code expects.

> **Note** — The `*_unimol_emb.parquet` files distributed with the core data
> folders (`data/lincs2020/`, `data/sciplex/`, `data/PTC/`) already contain the
> embeddings used in the paper. You only need this guide for **new or custom
> compounds**, or if you want to regenerate the representations yourself.

---

## 1. What UniCure expects

`preprocessing.py` loads drug embeddings once per stage and looks drugs up by
their **index label**:

```python
drug_embeddings = pd.read_parquet('./data/lincs2020/lincs2020_unimol_emb.parquet')
missing_drugs = [d for d in drug_names_list if d not in drug_embeddings.index]
```

So the parquet must satisfy:

| Property | Value |
|---|---|
| Rows | one per drug |
| Index | drug name, **no name** (`index.name is None`), unique |
| Columns | `"0"`, `"1"`, … `"511"` (string labels) |
| Values | `float64` |
| NaNs | none |

The pipeline below produces exactly this layout.

---

## 2. Install `unimol_tools`

`unimol_tools` is packaged separately from UniCure and has its own dependency
tree, so a dedicated environment is recommended:

```bash
conda create -n unimol python=3.10
conda activate unimol
pip install unimol_tools
```

`unimol_tools` pulls in RDKit and the conformer generator it needs; no manual
step is required beyond the install.

---

## 3. About the pre-trained weights

`unimol_tools` downloads the pre-trained checkpoint on first use from
HuggingFace (`dptech/Uni-Mol-Models`) into its own `weights/` directory. The
files involved are:

| File | Size | Purpose |
|---|---|---|
| `mol_pre_all_h_220816.pt` | 182 MB | pre-trained Uni-Mol encoder |
| `mol.dict.txt` | <1 KB | atom/bond vocabulary |

**Online (default).** Nothing to do — the first `UniMolRepr(...)` call fetches
them automatically.

**Offline / shared cluster.** Download `mol_pre_all_h_220816.pt` and
`mol.dict.txt` from
[huggingface.co/dptech/Uni-Mol-Models](https://huggingface.co/dptech/Uni-Mol-Models),
put them in one directory, and point `UNIMOL_WEIGHT_DIR` at it:

```bash
# Linux / macOS
export UNIMOL_WEIGHT_DIR=/path/to/unimol_weights

# Windows (PowerShell)
$env:UNIMOL_WEIGHT_DIR = "G:\UniCure\requirement\Uni-Mol\model_weight"
```

`unimol_tools` reads this variable at import time
(`WEIGHT_DIR = os.environ.get('UNIMOL_WEIGHT_DIR', ...)`), skips the download
when the files are present, and raises no error if the network is unavailable.

---

## 4. Generate the representations

Two scripts in `requirement/Uni-Mol/` do the work:

| Script | Role |
|---|---|
| `run_unimol_repr_csv.py` | SMILES CSV → flat CSV of 512-dim vectors |
| `convert_to_parquet.py` | flat CSV → UniCure parquet layout |

### 4.1 Prepare the input

A CSV with one row per compound. The SMILES column defaults to `SMILES`;
`example_smiles.csv` is a two-row template:

```csv
drug,SMILES
vorinostat,CC(=O)NC1=CC=C(C=C1)NC(=O)O
imatinib,CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CC=CC=N5
```

### 4.2 Compute embeddings

```bash
python requirement/Uni-Mol/run_unimol_repr_csv.py \
    --input_csv  requirement/Uni-Mol/example_smiles.csv \
    --output_csv ./drugs_unimol.csv \
    --smiles_col SMILES \
    --model_name unimolv1 \
    --batch_size 4 \
    --use_cuda
```

Options worth knowing:

- `--model_name unimolv1` is the model used in the paper (512 dims).
  `unimolv2` produces a different dimensionality and is **not** drop-in
  compatible with the released checkpoints.
- `--batch_size 4` is conservative; raise it if you have headroom (smaller is
  safer on ~8 GB GPUs).
- `--use_cuda` runs on GPU. CPU works but is ~10× slower.
- Molecules that fail to parse are written as `NaN` rows and reported with a
  `[WARN]` line; they are not silently dropped.

The output is a flat CSV:

```
drug,SMILES,unimol_000,unimol_001,...,unimol_511
```

### 4.3 Convert to the UniCure parquet layout

```bash
python requirement/Uni-Mol/convert_to_parquet.py \
    --input_csv ./drugs_unimol.csv \
    --output_parquet ./data/lincs2020/lincs2020_unimol_emb.parquet \
    --name_col drug \
    --drop_na
```

This sets the drug name as the index, renames the columns to `"0".."511"`,
casts to `float64`, and removes rows whose embedding failed (all-NaN). Duplicate
drug names are collapsed to the first occurrence with a warning.

`--drop_na` is optional: without it the NaN rows stay in the file and
`preprocessing.py` will report them as missing drugs at load time.

### 4.4 Verify

```python
import pandas as pd
emb = pd.read_parquet('./data/lincs2020/lincs2020_unimol_emb.parquet')
assert emb.shape[1] == 512
assert emb.index.is_unique and emb.index.name is None
assert not emb.isna().any().any()
print(emb.shape)          # (n_drugs, 512)
print(emb.index[:3])      # drug names
```

---

## 5. Where each embedding file is used

| File | Consumed by | Lookup key |
|---|---|---|
| `data/lincs2020/lincs2020_unimol_emb.parquet` | `preprocessing.py` (LINCS stage 1/2), `quick_pred.py` | `cmap_name` |
| `data/sciplex/sciplex3_unimol_emb.parquet` | `preprocessing.py` (Sci-Plex3) | `drug` |
| `data/sciplex/sciplex4_unimol_emb.parquet` | `preprocessing.py` (Sci-Plex4) | `drug` |
| `data/PTC/drug_embedding_unimol.csv` | `finetune.py` (PTC cohorts) | `drug_name` column |

Note that the PTC file is a CSV with a `drug_name` column rather than a
parquet with a drug-name index; if you regenerate it, write it back in that
form (`drug_name` first, then `"0".."511"`).

---

## 6. Reproducing the released embeddings

The released `*_unimol_emb.parquet` files were produced with `unimolv1` from
the SMILES strings of the corresponding compound libraries. The name → SMILES
mapping itself is **not** redistributed in this repository, so a
byte-identical rebuild requires those source structures from the original
datasets:

- **LINCS / CMAP**: compound structures from the LINCS/CLUE resource
  (`cmap_name` → structure).
- **Sci-Plex 3 / 4**: structures for the screened compound library.
- **PTC**: `drug_name` → structure from the source cohort annotation.

Once you have a name → SMILES table, steps 4.2–4.3 above regenerate the
embeddings end to end. `requirement/library/DrugCentral/structures.smiles.tsv`
(INN → SMILES) is a convenient fallback for approved drugs, but it covers only
a fraction of the screening libraries, so it cannot substitute for the full
compound lists.

---

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: unimol_tools` | Install into the active env: `pip install unimol_tools` (see §2). |
| Download hangs or `ConnectionError` on first run | No HuggingFace access. Fetch the two weight files manually and set `UNIMOL_WEIGHT_DIR` (§3). |
| `KeyError: '<drug>'` in `preprocessing.py` | The drug is absent from the parquet index. Check name normalisation — the index must match `cmap_name` / `drug` exactly, including case and punctuation. |
| `RuntimeError` about `1923` vs `512` / shape mismatch | `unimolv2` was used, or a non-512-dim embedding file was substituted. Regenerate with `--model_name unimolv1`. |
| All-NaN rows in the output CSV | Invalid SMILES. The `[WARN]` lines name the offending row and error; fix or drop those compounds. |
| Very slow on CPU | Expected. Use `--use_cuda`; lower `--batch_size` only if you hit OOM. |
| Out-of-memory on GPU | Reduce `--batch_size` (e.g. 2 or 1). |

---

## 8. Reference

- Uni-Mol: <https://github.com/deepmodeling/Uni-Mol>
- `unimol_tools` weights: <https://huggingface.co/dptech/Uni-Mol-Models>
