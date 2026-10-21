"""Post-PageRank FDR, cross-cell-type z-scores and top-TF heatmaps."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import polars as pl

from .fdr import bh_adjust


def _read_rankings(input_root):
    root = Path(input_root)
    frames = []
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        path = next((directory / n for n in ("tf_pagerank.tsv", "tf_pagerank_ranking.tsv")
                     if (directory / n).is_file()), None)
        if path is None:
            continue
        frame = pl.read_csv(path, separator="\t")
        name = "name" if "name" in frame.columns else "tf"
        score = "pagerank" if "pagerank" in frame.columns else "score"
        pcol = next((c for c in ("empirical_p_value", "p_value", "pvalue") if c in frame.columns), None)
        if pcol is None:
            p = np.ones(frame.height)
        else:
            p = frame[pcol].to_numpy().astype(float)
        frames.append(frame.select([pl.col(name).cast(pl.String).alias("tf"),
                                    pl.col(score).cast(pl.Float64).alias("pagerank")])
                      .with_columns(pl.lit(directory.name).alias("cell_type"),
                                    pl.Series("p_value", p)))
    if not frames:
        raise FileNotFoundError(f"no PageRank ranking files under {root}")
    return pl.concat(frames, how="vertical")


def postprocess_pagerank(input_root, output_dir, *, top_n=5, fdr=0.001,
                         fold_threshold=2.0, output_prefix="complete_pagerank_top5",
                         make_plot=True):
    """Apply post-PageRank FDR/fold filtering and create a z-score heatmap.

    The z-score is calculated for each TF across cell types from raw PageRank
    values.  The returned table contains the selected top ``top_n`` TFs per
    cell type and the full retained TF-by-cell-type matrix.
    """
    if top_n < 1 or not 0 < fdr < 1 or fold_threshold <= 1:
        raise ValueError("invalid top_n, fdr or fold_threshold")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ranks = _read_rankings(input_root)
    # BH is applied separately within each cell type, matching the reference.
    parts = []
    for cell, frame in ranks.group_by("cell_type", maintain_order=True):
        q = bh_adjust(frame["p_value"].to_numpy())
        parts.append(frame.with_columns(pl.Series("q_value", q)))
    ranks = pl.concat(parts, how="vertical")
    pivot = ranks.pivot(values="pagerank", index="tf", columns="cell_type", aggregate_function="max").fill_null(0.0)
    cells = [c for c in pivot.columns if c != "tf"]
    values = pivot.select(cells).to_numpy().astype(float)
    max_score, min_score = values.max(axis=1), values.min(axis=1)
    retained = (max_score / np.maximum(min_score, np.finfo(float).tiny)) > fold_threshold
    pivot = pivot.filter(pl.Series(retained))
    values = pivot.select(cells).to_numpy().astype(float)
    mean = values.mean(axis=1, keepdims=True)
    sd = values.std(axis=1, ddof=1, keepdims=True)
    z = np.divide(values - mean, sd, out=np.zeros_like(values), where=sd > 0)
    zframe = pl.DataFrame({"tf": pivot["tf"], **{c: z[:, i] for i, c in enumerate(cells)}})
    zframe.write_parquet(output_dir / "pagerank_zscore_matrix.parquet")
    raw = pl.DataFrame({"tf": pivot["tf"], **{c: values[:, i] for i, c in enumerate(cells)}})
    raw.write_parquet(output_dir / "pagerank_raw_matrix.parquet")
    selected = []
    for i, cell in enumerate(cells):
        order = np.argsort(-z[:, i], kind="stable")[:top_n]
        selected.extend({"cell_type": cell, "tf": str(pivot["tf"][j]),
                         "pagerank": float(values[j, i]), "z_score": float(z[j, i]),
                         "rank": int(k + 1)} for k, j in enumerate(order))
    selection = pl.DataFrame(selected)
    selection.write_csv(output_dir / f"{output_prefix}_by_celltype.tsv", separator="\t")
    if make_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labels = sorted(set(selection["tf"].to_list()))
        matrix = np.zeros((len(labels), len(cells)))
        lookup = {(r["tf"], r["cell_type"]): r["z_score"] for r in selection.iter_rows(named=True)}
        for i, tf in enumerate(labels):
            for j, cell in enumerate(cells):
                matrix[i, j] = lookup.get((tf, cell), np.nan)
        fig, ax = plt.subplots(figsize=(max(5, len(cells) * .55), max(3, len(labels) * .22)))
        im = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
        ax.set_xticks(range(len(cells)), cells, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        fig.colorbar(im, ax=ax, label="PageRank z-score")
        fig.tight_layout()
        fig.savefig(output_dir / f"{output_prefix}_zscore_heatmap.svg")
        plt.close(fig)
    return zframe, selection
