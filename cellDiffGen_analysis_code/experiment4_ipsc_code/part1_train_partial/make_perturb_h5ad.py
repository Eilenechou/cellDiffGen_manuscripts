#!/usr/bin/env python3
"""
Build an AnnData (.h5ad) from 10x-style files:
- matrix.mtx(.gz)
- genes.tsv(.gz)  (or features.tsv)
- barcodes.tsv(.gz)
- cell_identities.csv(.gz)  (metadata)

Also fixes AnnData write errors caused by obs columns that contain non-serializable
Python objects (e.g., lists/dicts) such as `good_coverage`.
"""

import scanpy as sc
import pandas as pd
import numpy as np


def safe_stringify_obs_object_columns(adata, verbose=True):
    """
    Convert obs columns with dtype 'object' into strings so anndata/h5py can write them.
    This prevents: TypeError: Can't implicitly convert non-string objects to strings
    """
    obj_cols = adata.obs.select_dtypes(include=["object"]).columns.tolist()
    if verbose:
        print("obs object columns:", obj_cols)

    for c in obj_cols:
        # Convert NaN -> "", others -> str(...)
        adata.obs[c] = adata.obs[c].apply(lambda x: "" if pd.isna(x) else str(x))


def coerce_good_coverage_to_bool(adata, col="good_coverage", verbose=True):
    """
    OPTIONAL: If `good_coverage` exists, try to coerce it to boolean.
    If coercion fails, we leave it as string (after stringify step).
    """
    if col not in adata.obs.columns:
        return

    def to_bool(x):
        if pd.isna(x):
            return False
        if isinstance(x, (bool, np.bool_)):
            return bool(x)
        if isinstance(x, (int, np.integer)):
            return x != 0
        # handles strings, lists, dicts, etc.
        s = str(x).strip().lower()
        return s in {"true", "1", "yes", "y", "t"}

    try:
        adata.obs[col] = adata.obs[col].map(to_bool).astype(bool)
        if verbose:
            print(f"Coerced `{col}` to bool.")
    except Exception as e:
        if verbose:
            print(f"Could not coerce `{col}` to bool ({e}); keeping as string.")


def main():
    # ---- input paths ----
    mtx = "data/fig3_perturb_data/GSE133344_filtered_matrix.mtx.gz"
    genes = "data/fig3_perturb_data/GSE133344_filtered_genes.tsv.gz"
    barcodes = "data/fig3_perturb_data/GSE133344_filtered_barcodes.tsv.gz"
    meta = "data/fig3_perturb_data/GSE133344_filtered_cell_identities.csv.gz"

    # ---- output path ----
    output = "data/fig3_perturb_data/GSE133344_filtered.h5ad"

    print("1) Reading matrix (mtx) ...")
    # matrix is typically genes x cells -> transpose to cells x genes
    adata = sc.read_mtx(mtx).T

    print("2) Adding barcodes (obs_names) ...")
    bc = pd.read_csv(barcodes, header=None, sep="\t")[0].astype(str).values
    adata.obs_names = bc

    print("3) Adding genes/features (var_names) ...")
    g = pd.read_csv(genes, header=None, sep="\t")
    # common layouts: [gene_id, gene_name] or just one column
    if g.shape[1] >= 2:
        adata.var["gene_ids"] = g.iloc[:, 0].astype(str).values
        adata.var_names = g.iloc[:, 1].astype(str).values
    else:
        adata.var_names = g.iloc[:, 0].astype(str).values
    adata.var_names_make_unique()

    print("4) Merging metadata into obs ...")
    meta_df = pd.read_csv(meta)

    # guess barcode column name in metadata
    barcode_col = None
    for c in ["barcode", "barcodes", "cell", "cell_id", "cellid", "Cell", "CellID"]:
        if c in meta_df.columns:
            barcode_col = c
            break
    if barcode_col is None:
        barcode_col = meta_df.columns[0]  # fallback

    meta_df[barcode_col] = meta_df[barcode_col].astype(str)
    meta_df = meta_df.set_index(barcode_col)

    # join: index is barcode, aligns correctly
    adata.obs = adata.obs.join(meta_df, how="left")

    # ---- FIX: make obs serializable for h5ad ----
    print("5) Fixing obs columns for h5ad writing ...")
    # First, try to coerce good_coverage if present
    coerce_good_coverage_to_bool(adata, col="good_coverage", verbose=True)

    # Then stringify any remaining object columns (lists/dicts/mixed types)
    safe_stringify_obs_object_columns(adata, verbose=True)

    print("6) Saving h5ad ...")
    adata.write_h5ad(output)

    print("Done.")
    print(adata)


if __name__ == "__main__":
    main()
