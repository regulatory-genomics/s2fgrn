"""Gene-activity builders for ATAC and RNA matrices."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import polars as pl


def _write_activity(values, genes, labels, output=None):
    rows = []
    for label in sorted(np.unique(labels)):
        mask = labels == label
        matrix = values[mask]
        if hasattr(matrix, "toarray"):
            matrix = matrix.toarray()
        mean = np.asarray(matrix, dtype=float).mean(axis=0)
        rows.extend({"cell_type": str(label), "gene": str(g),
                     "gene_activity": float(v), "n_cells": int(mask.sum())}
                    for g, v in zip(genes, mean))
    frame = pl.DataFrame(rows)
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(output, compression="zstd")
    return frame


def gene_activity_from_atac(atac_h5ad, *, gene_annotation, upstream=2_000,
                            downstream=0, cell_type_column="cell_type",
                            output=None, use_x=False,
                            counting_strategy="paired-insertion"):
    """Compute gene-body-plus-upstream activity with SnapATAC2."""
    import snapatac2 as snap
    data = snap.read(str(atac_h5ad))
    matrix = None
    try:
        obs = data.obs[:]
        labels = np.asarray(obs[cell_type_column].to_numpy(), dtype=str)
        matrix = snap.pp.make_gene_matrix(
            data, gene_anno=gene_annotation, inplace=False, use_x=use_x,
            id_type="gene", upstream=upstream, downstream=downstream,
            include_gene_body=True, counting_strategy=counting_strategy,
        )
        values = matrix.X
        return _write_activity(values, np.asarray(matrix.var_names), labels, output)
    finally:
        if matrix is not None and getattr(matrix, "isbacked", False):
            matrix.close()
        data.close()


def gene_activity_from_rna(matrix_path, *, cell_type_column="cell_type",
                           output=None, layer=None):
    """Aggregate a cell-by-gene RNA expression matrix by cell type.

    The input is an AnnData ``.h5ad``.  If no cell-type annotation exists, all
    cells are treated as one ``cell_type='all'`` group.
    """
    import anndata as ad
    data = ad.read_h5ad(matrix_path, backed="r")
    try:
        labels = (np.asarray(data.obs[cell_type_column].astype(str))
                  if cell_type_column in data.obs else np.repeat("all", data.n_obs))
        x = data.layers[layer] if layer is not None else data.X
        if hasattr(x, "to_memory"):
            x = x.to_memory()
        return _write_activity(x, np.asarray(data.var_names), labels, output)
    finally:
        data.file.close() if getattr(data, "isbacked", False) else None
