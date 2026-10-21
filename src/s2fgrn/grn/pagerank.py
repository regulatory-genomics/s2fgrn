"""Activity-informed PageRank for TF--enhancer--gene networks.

The biological graph is TF -> enhancer -> gene.  For PageRank we reverse the
projected TF -> gene edges to gene -> TF, as in the TFGI workflow.  A TF--gene
edge is weighted by ``max_peak(GI * TF activity)`` and node personalization is
proportional to ``log1p(activity)``.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl


@dataclass(frozen=True)
class PageRankConfig:
    """Parameters for weighted personalized PageRank."""

    damping: float = 0.85
    tolerance: float = 1e-12
    max_iterations: int = 1000
    activity_pseudocount: float = 0.0
    projection: str = "max"

    def __post_init__(self) -> None:
        if not 0.0 < self.damping < 1.0:
            raise ValueError("damping must be between 0 and 1")
        if self.tolerance <= 0 or self.max_iterations < 1:
            raise ValueError("tolerance must be positive and max_iterations >= 1")
        if self.activity_pseudocount < 0:
            raise ValueError("activity_pseudocount must be non-negative")
        if self.projection != "max":
            raise ValueError("only max TF-gene projection is currently supported")


@dataclass
class PageRankResult:
    """Projected TF-gene graph and PageRank tables."""

    edges: pl.DataFrame
    nodes: pl.DataFrame
    tf_ranking: pl.DataFrame
    gene_ranking: pl.DataFrame
    metadata: dict[str, Any]


def _activity_table(activity: pl.DataFrame | str | Path) -> pl.DataFrame:
    if isinstance(activity, pl.DataFrame):
        frame = activity.clone()
    else:
        path = Path(activity)
        frame = pl.read_parquet(path) if path.suffix == ".parquet" else pl.read_csv(path, separator="\t")
    gene_col = next((c for c in ("gene_id", "gene", "target_gene", "gene_name") if c in frame.columns), None)
    # ``cell_type_id`` is the stable identifier used by the TFGI tables;
    # human-readable ``cell_type`` labels can contain spaces or punctuation.
    cell_col = next((c for c in ("cell_type_id", "cell_type", "celltype") if c in frame.columns), None)
    activity_col = next((c for c in ("activity", "gene_activity", "mean_gene_activity_equal_sample", "mean_activity") if c in frame.columns), None)
    if gene_col is None or activity_col is None:
        raise ValueError("gene activity must contain gene_id/gene and activity/gene_activity columns")
    columns = [pl.col(gene_col).cast(pl.String).alias("gene")]
    if cell_col is not None:
        columns.append(pl.col(cell_col).cast(pl.String).alias("cell_type"))
    columns.append(pl.col(activity_col).cast(pl.Float64).alias("activity"))
    result = frame.select(columns).filter(pl.col("gene").is_not_null() & pl.col("activity").is_finite() & (pl.col("activity") >= 0))
    keys = ["gene"] + (["cell_type"] if "cell_type" in result.columns else [])
    return result.group_by(keys).agg(pl.col("activity").mean())


def _pagerank(
    source: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    personalization: np.ndarray,
    config: PageRankConfig,
) -> tuple[np.ndarray, int, float, int]:
    import numpy as np

    n = personalization.size
    if n == 0 or weights.size == 0:
        raise ValueError("PageRank graph must contain nodes and positive edges")
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("PageRank edge weights must be finite and positive")
    out_weight = np.bincount(source, weights=weights, minlength=n)
    dangling = out_weight == 0
    p = np.asarray(personalization, dtype=np.float64)
    p = p / p.sum()
    rank = p.copy()
    for iteration in range(1, config.max_iterations + 1):
        contribution = np.zeros(n, dtype=np.float64)
        # ``target`` contains repeated TF indices; ``np.add.at`` is required
        # here because ordinary fancy-index ``+=`` drops repeated updates.
        np.add.at(
            contribution,
            target,
            rank[source] * weights / np.where(out_weight[source] > 0, out_weight[source], 1.0),
        )
        dangling_mass = rank[dangling].sum()
        new_rank = config.damping * (contribution + dangling_mass * p) + (1.0 - config.damping) * p
        error = float(np.abs(new_rank - rank).sum())
        rank = new_rank
        if error <= config.tolerance:
            return rank, iteration, error, int(dangling.sum())
    raise RuntimeError(f"PageRank did not converge after {config.max_iterations} iterations; final L1 error={error}")


def run_pagerank(
    triplets: pl.DataFrame | str | Path,
    gene_activity: pl.DataFrame | str | Path,
    *,
    config: PageRankConfig | None = None,
    cell_type: str | None = None,
) -> PageRankResult:
    """Project filtered triplets to TF-gene edges and run personalized PageRank.

    Required triplet columns are ``tf``, ``target_gene``,
    ``enhancer_gene_score`` and ``tf_binding_score``.  If a cell type column is
    present, activity is matched within cell type and the optional
    ``cell_type`` argument selects one network.
    """
    import numpy as np

    config = config or PageRankConfig()
    if isinstance(triplets, pl.DataFrame):
        frame = triplets.clone()
    else:
        path = Path(triplets)
        frame = pl.read_parquet(path) if path.suffix == ".parquet" else pl.read_csv(path, separator="\t")
    required = {"tf", "target_gene", "enhancer_gene_score", "tf_binding_score"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"triplets missing required columns: {sorted(missing)}")
    activity = _activity_table(gene_activity)
    activity_gene_values = set(activity["gene"].to_list())
    if cell_type is not None and "cell_type" in frame.columns:
        frame = frame.filter(pl.col("cell_type") == cell_type)
    elif cell_type is None and "cell_type" in frame.columns and frame["cell_type"].n_unique() > 1:
        raise ValueError(
            "triplets contain multiple cell types; call run_pagerank once per "
            "cell type or pass cell_type=..."
        )
    if frame.is_empty():
        raise ValueError("no triplets available for PageRank")
    target_key = "target_gene"
    if "target_gene_name" in frame.columns:
        id_overlap = len(set(frame["target_gene"].drop_nulls().to_list()) & activity_gene_values)
        name_overlap = len(set(frame["target_gene_name"].drop_nulls().to_list()) & activity_gene_values)
        if name_overlap > id_overlap:
            target_key = "target_gene_name"
    frame = frame.with_columns(pl.col(target_key).cast(pl.String).alias("_activity_target_gene"))
    if "cell_type" in frame.columns and "cell_type" in activity.columns:
        tf_activity = activity.rename({"gene": "tf_activity_gene", "activity": "tf_activity"})
        target_activity = activity.rename({"gene": "activity_gene", "activity": "target_activity"})
        frame = frame.join(
            tf_activity,
            left_on=["tf", "cell_type"],
            right_on=["tf_activity_gene", "cell_type"],
            how="left",
        ).join(
            target_activity,
            left_on=["_activity_target_gene", "cell_type"],
            right_on=["activity_gene", "cell_type"],
            how="left",
        )
    else:
        activity_map = activity.group_by("gene").agg(pl.col("activity").mean())
        frame = frame.join(
            activity_map.rename({"gene": "tf_activity_gene", "activity": "tf_activity"}),
            left_on="tf",
            right_on="tf_activity_gene",
            how="left",
        ).join(
            activity_map.rename({"gene": "activity_gene", "activity": "target_activity"}),
            left_on="_activity_target_gene",
            right_on="activity_gene",
            how="left",
        )
    frame = frame.with_columns(
        pl.col("tf_activity").fill_null(0.0),
        pl.col("target_activity").fill_null(0.0),
        (pl.col("enhancer_gene_score").cast(pl.Float64) * pl.col("tf_activity").cast(pl.Float64)).alias("triplet_weight"),
    ).filter(pl.col("triplet_weight").is_finite() & (pl.col("triplet_weight") > 0))
    group = ["tf", "target_gene", "_activity_target_gene"] + (["cell_type"] if "cell_type" in frame.columns else [])
    projected = frame.group_by(group).agg(
        pl.col("triplet_weight").max().alias("tf_gene_edge_weight"),
        pl.col("enhancer_gene_score").max().alias("max_gi_score"),
        pl.col("tf_activity").first().alias("tf_activity"),
        pl.col("target_activity").first().alias("target_activity"),
        pl.len().alias("supporting_triplets"),
    )
    projected = projected.filter(pl.col("tf_activity") > 0)
    if projected.is_empty():
        raise ValueError("no TF-gene edges have positive TF activity")

    tf_names = projected["tf"].unique().sort().to_list()
    gene_names = projected["target_gene"].unique().sort().to_list()
    node_names = [f"GENE::{x}" for x in gene_names] + [f"TF::{x}" for x in tf_names]
    node_index = {name: i for i, name in enumerate(node_names)}
    source = np.asarray([node_index[f"GENE::{x}"] for x in projected["target_gene"]], dtype=np.int64)
    target = np.asarray([node_index[f"TF::{x}"] for x in projected["tf"]], dtype=np.int64)
    weights = projected["tf_gene_edge_weight"].to_numpy().astype(np.float64)
    activities = np.zeros(len(node_names), dtype=np.float64)
    for gene, value in projected.select("target_gene", "target_activity").unique().iter_rows():
        activities[node_index[f"GENE::{gene}"]] = float(value)
    for tf, value in projected.select("tf", "tf_activity").unique().iter_rows():
        activities[node_index[f"TF::{tf}"]] = float(value)
    personalization = np.log1p(activities + config.activity_pseudocount)
    if personalization.sum() <= 0:
        personalization[:] = 1.0
    rank, iterations, error, dangling = _pagerank(source, target, weights, personalization, config)
    edge_output = projected.with_columns(
        pl.col("target_gene").alias("pagerank_source_gene"),
        pl.col("tf").alias("pagerank_target_tf"),
        pl.Series("pagerank_edge_weight", weights),
    )
    node_rows = pl.DataFrame({
        "node_id": node_names,
        "node_type": ["gene"] * len(gene_names) + ["tf"] * len(tf_names),
        "name": gene_names + tf_names,
        "activity": activities,
        "node_log1p_activity": np.log1p(activities + config.activity_pseudocount),
        "pagerank": rank,
    }).with_columns((pl.col("pagerank") / pl.col("pagerank").sum()).alias("pagerank_fraction"))
    tf_ranking = node_rows.filter(pl.col("node_type") == "tf").sort("pagerank", descending=True).with_row_index("rank", offset=1)
    gene_ranking = node_rows.filter(pl.col("node_type") == "gene").sort("pagerank", descending=True).with_row_index("rank", offset=1)
    metadata = {
        "method": "activity-informed personalized PageRank",
        "biological_direction": "TF -> enhancer -> gene",
        "pagerank_direction": "gene -> TF",
        "projection": "max_peak(enhancer_gene_score * TF activity)",
        "node_personalization": "normalized log1p(activity)",
        "config": asdict(config),
        "cell_type": cell_type,
        "counts": {"triplets_input": frame.height, "tf_gene_edges": projected.height, "nodes": len(node_names), "tf_nodes": len(tf_names), "gene_nodes": len(gene_names)},
        "pagerank_iterations": iterations,
        "pagerank_final_l1_error": error,
        "pagerank_dangling_nodes": dangling,
        "pagerank_sum": float(rank.sum()),
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    return PageRankResult(edge_output, node_rows, tf_ranking, gene_ranking, metadata)


def write_pagerank(result: PageRankResult, out_dir: str | Path, *, overwrite: bool = False) -> Path:
    """Write PageRank graph, rankings and metadata as Parquet/TSV/JSON."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"refusing to overwrite non-empty directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    result.edges.write_parquet(out / "tf_gene_edges.parquet", compression="zstd", statistics=True)
    result.nodes.write_parquet(out / "pagerank_nodes.parquet", compression="zstd", statistics=True)
    result.tf_ranking.write_parquet(out / "tf_pagerank.parquet", compression="zstd", statistics=True)
    result.gene_ranking.write_parquet(out / "gene_pagerank.parquet", compression="zstd", statistics=True)
    result.tf_ranking.write_csv(out / "tf_pagerank.tsv", separator="\t")
    result.gene_ranking.write_csv(out / "gene_pagerank.tsv", separator="\t")
    (out / "metadata.json").write_text(json.dumps(result.metadata, indent=2) + "\n")
    return out


def run_pagerank_by_cell_type(
    triplets: pl.DataFrame | str | Path,
    gene_activity: pl.DataFrame | str | Path,
    *,
    config: PageRankConfig | None = None,
) -> dict[str, PageRankResult]:
    """Run :func:`run_pagerank` independently for every triplet cell type."""
    if isinstance(triplets, pl.DataFrame):
        frame = triplets
    else:
        path = Path(triplets)
        frame = pl.read_parquet(path) if path.suffix == ".parquet" else pl.read_csv(path, separator="\t")
    if "cell_type" not in frame.columns:
        raise ValueError("run_pagerank_by_cell_type requires a cell_type column")
    return {
        str(cell): run_pagerank(frame, gene_activity, config=config, cell_type=str(cell))
        for cell in frame["cell_type"].unique().sort().to_list()
    }
