"""Build a filtered TF-enhancer-gene graph and optionally run PageRank.

The builder applies two ordered filters:

1. retain enhancer-target-gene edges whose score passes a configurable cutoff;
2. filter TF-binding calls either by a score quantile or by empirical p values
   calculated against TF-binding scores from closed-peak controls.

The output keeps the two biological edge types separate and also materializes a
canonical node table, a unified edge table, and TF-enhancer-gene triplets. When
gene activity is supplied, activity-informed personalized PageRank is run and
written under the output directory.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

TableLike = pl.DataFrame | pl.LazyFrame | str | Path

_E2G_ALIASES = {
    "gene": ("gene_id", "gene", "target_gene", "target_gene_id"),
    "gene_name": ("gene_name", "gene_symbol", "target_gene_name"),
    "chrom": ("enh_chrom", "enhancer_chrom", "peak_chrom", "chrom"),
    "start": ("enh_start", "enhancer_start", "peak_start", "start"),
    "end": ("enh_end", "enhancer_end", "peak_end", "end"),
    "score": ("score", "gi_score", "e2g_score", "enhancer_gene_score"),
    "cell_type": ("cell_type", "celltype"),
}

_BINDING_ALIASES = {
    "tf": ("tf", "cap", "tf_name"),
    "chrom": ("enhancer_chrom", "enh_chrom", "peak_chrom", "chrom"),
    "start": ("enhancer_start", "enh_start", "peak_start", "start"),
    "end": ("enhancer_end", "enh_end", "peak_end", "end"),
    "score": ("max_binding", "binding_score", "score"),
    "cell_type": ("cell_type", "celltype"),
    "open": ("is_open", "open", "is_accessible", "accessible"),
}


@dataclass(frozen=True)
class NetworkBuildConfig:
    """Column mapping and filtering configuration for :func:`build_grn`.

    Column names may be omitted to use common aliases. ``top_fraction`` keeps
    the requested score fraction. ``closed_control_fdr`` uses closed-peak
    scores as a grouped empirical null, calculates upper-tail p values, applies
    Benjamini-Hochberg correction, and retains edges at the requested FDR.

    The closed-control result tests whether a score is unusually high relative
    to closed peaks. It is not a ChIP-calibrated probability of TF occupancy.
    """

    enhancer_gene_cutoff: float = 1.0
    enhancer_gene_use_absolute_score: bool = False
    enhancer_gene_inclusive: bool = True
    binding_top_fraction: float = 0.10
    binding_group_by: tuple[str, ...] = ()
    binding_filter_method: str = "top_fraction"
    binding_fdr_threshold: float = 0.05
    binding_null_group_by: tuple[str, ...] = ("cell_type", "tf")
    binding_fdr_group_by: tuple[str, ...] = ("cell_type",)
    binding_min_control_count: int = 100
    binding_min_score: float | None = None

    enhancer_gene_score_column: str | None = None
    enhancer_gene_gene_column: str | None = None
    enhancer_gene_gene_name_column: str | None = None
    enhancer_gene_chrom_column: str | None = None
    enhancer_gene_start_column: str | None = None
    enhancer_gene_end_column: str | None = None
    enhancer_gene_cell_type_column: str | None = None

    binding_score_column: str | None = None
    binding_tf_column: str | None = None
    binding_chrom_column: str | None = None
    binding_start_column: str | None = None
    binding_end_column: str | None = None
    binding_cell_type_column: str | None = None
    binding_open_column: str | None = None

    def __post_init__(self) -> None:
        if self.enhancer_gene_cutoff < 0 and self.enhancer_gene_use_absolute_score:
            raise ValueError(
                "enhancer_gene_cutoff must be non-negative when absolute scores are used"
            )
        if not 0 < self.binding_top_fraction <= 1:
            raise ValueError("binding_top_fraction must be in (0, 1]")
        if self.binding_filter_method not in {"top_fraction", "closed_control_fdr"}:
            raise ValueError(
                "binding_filter_method must be 'top_fraction' or 'closed_control_fdr'"
            )
        if not 0 < self.binding_fdr_threshold <= 1:
            raise ValueError("binding_fdr_threshold must be in (0, 1]")
        if self.binding_min_control_count < 1:
            raise ValueError("binding_min_control_count must be at least 1")
        allowed_groups = {"cell_type", "tf"}
        for label, groups in (
            ("binding_group_by", self.binding_group_by),
            ("binding_null_group_by", self.binding_null_group_by),
            ("binding_fdr_group_by", self.binding_fdr_group_by),
        ):
            invalid = set(groups) - allowed_groups
            if invalid:
                raise ValueError(
                    f"{label} only accepts canonical columns 'cell_type' and 'tf'; "
                    f"got {sorted(invalid)}"
                )
            if len(set(groups)) != len(groups):
                raise ValueError(f"{label} contains duplicate columns")
        if (
            self.binding_filter_method == "closed_control_fdr"
            and "tf" not in self.binding_null_group_by
        ):
            raise ValueError("binding_null_group_by must include 'tf'")


@dataclass
class NetworkBuildResult:
    """Materialized tables produced by :func:`build_grn`."""

    nodes: pl.DataFrame
    edges: pl.DataFrame
    enhancer_gene_edges: pl.DataFrame
    tf_enhancer_edges: pl.DataFrame
    tf_binding_tests: pl.DataFrame
    triplets: pl.DataFrame
    binding_cutoffs: pl.DataFrame
    metadata: dict[str, Any]
    pagerank: Any | None = None


def _read_table(table: TableLike) -> pl.DataFrame:
    if isinstance(table, pl.DataFrame):
        return table.clone()
    if isinstance(table, pl.LazyFrame):
        return table.collect(engine="streaming")

    path = Path(table)
    if path.is_dir():
        files = sorted(path.rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no parquet files found under {path}")
        return pl.scan_parquet([str(file) for file in files]).collect(
            engine="streaming"
        )
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pl.read_parquet(path)
    if suffix in {".tsv", ".txt"}:
        return pl.read_csv(path, separator="\t")
    if suffix == ".csv":
        return pl.read_csv(path)
    raise ValueError(
        f"unsupported table format for {path}; expected parquet, TSV, CSV, or a "
        "directory containing parquet parts"
    )


def _resolve_column(
    columns: Sequence[str],
    requested: str | None,
    aliases: Sequence[str],
    label: str,
    *,
    required: bool = True,
) -> str | None:
    if requested is not None:
        if requested not in columns:
            raise ValueError(
                f"{label} column {requested!r} is missing; has {list(columns)}"
            )
        return requested
    for candidate in aliases:
        if candidate in columns:
            return candidate
    if required:
        raise ValueError(
            f"could not infer {label} column; tried {list(aliases)}, has {list(columns)}"
        )
    return None


def _canonicalize_enhancer_gene(
    source: pl.DataFrame, config: NetworkBuildConfig
) -> pl.DataFrame:
    columns = source.columns
    gene = _resolve_column(
        columns,
        config.enhancer_gene_gene_column,
        _E2G_ALIASES["gene"],
        "enhancer-gene target gene",
    )
    gene_name = _resolve_column(
        columns,
        config.enhancer_gene_gene_name_column,
        _E2G_ALIASES["gene_name"],
        "enhancer-gene target gene name",
        required=False,
    )
    chrom = _resolve_column(
        columns,
        config.enhancer_gene_chrom_column,
        _E2G_ALIASES["chrom"],
        "enhancer-gene chromosome",
    )
    start = _resolve_column(
        columns,
        config.enhancer_gene_start_column,
        _E2G_ALIASES["start"],
        "enhancer-gene start",
    )
    end = _resolve_column(
        columns,
        config.enhancer_gene_end_column,
        _E2G_ALIASES["end"],
        "enhancer-gene end",
    )
    score = _resolve_column(
        columns,
        config.enhancer_gene_score_column,
        _E2G_ALIASES["score"],
        "enhancer-gene score",
    )
    cell_type = _resolve_column(
        columns,
        config.enhancer_gene_cell_type_column,
        _E2G_ALIASES["cell_type"],
        "enhancer-gene cell type",
        required=False,
    )

    expressions = [
        pl.col(gene).cast(pl.String).alias("target_gene"),
        (
            pl.col(gene_name).cast(pl.String)
            if gene_name is not None
            else pl.col(gene).cast(pl.String)
        ).alias("target_gene_name"),
        pl.col(chrom).cast(pl.String).alias("enhancer_chrom"),
        pl.col(start).cast(pl.Int64).alias("enhancer_start"),
        pl.col(end).cast(pl.Int64).alias("enhancer_end"),
        pl.col(score).cast(pl.Float64).alias("enhancer_gene_score"),
    ]
    if cell_type is not None:
        expressions.append(pl.col(cell_type).cast(pl.String).alias("cell_type"))
    return source.select(expressions)


def _canonicalize_binding(
    source: pl.DataFrame,
    config: NetworkBuildConfig,
    *,
    include_open: bool = True,
) -> pl.DataFrame:
    columns = source.columns
    tf = _resolve_column(
        columns, config.binding_tf_column, _BINDING_ALIASES["tf"], "TF"
    )
    chrom = _resolve_column(
        columns,
        config.binding_chrom_column,
        _BINDING_ALIASES["chrom"],
        "TF-binding enhancer chromosome",
    )
    start = _resolve_column(
        columns,
        config.binding_start_column,
        _BINDING_ALIASES["start"],
        "TF-binding enhancer start",
    )
    end = _resolve_column(
        columns,
        config.binding_end_column,
        _BINDING_ALIASES["end"],
        "TF-binding enhancer end",
    )
    score = _resolve_column(
        columns,
        config.binding_score_column,
        _BINDING_ALIASES["score"],
        "TF-binding score",
        required=config.binding_score_column is not None,
    )
    cell_type = _resolve_column(
        columns,
        config.binding_cell_type_column,
        _BINDING_ALIASES["cell_type"],
        "TF-binding cell type",
        required=False,
    )
    open_column = (
        _resolve_column(
            columns,
            config.binding_open_column,
            _BINDING_ALIASES["open"],
            "TF-binding open status",
            required=config.binding_open_column is not None,
        )
        if include_open
        else None
    )

    expressions = [
        pl.col(tf).cast(pl.String).alias("tf"),
        pl.col(chrom).cast(pl.String).alias("enhancer_chrom"),
        pl.col(start).cast(pl.Int64).alias("enhancer_start"),
        pl.col(end).cast(pl.Int64).alias("enhancer_end"),
        (
            pl.col(score).cast(pl.Float64)
            if score is not None
            else pl.lit(1.0)
        ).alias("tf_binding_score"),
    ]
    if cell_type is not None:
        expressions.append(pl.col(cell_type).cast(pl.String).alias("cell_type"))
    if open_column is not None:
        expressions.append(pl.col(open_column).cast(pl.Boolean).alias("is_open"))
    return source.select(expressions)


def _enhancer_id_expr() -> pl.Expr:
    return pl.concat_str(
        [
            pl.lit("enhancer:"),
            pl.col("enhancer_chrom"),
            pl.lit(":"),
            pl.col("enhancer_start"),
            pl.lit("-"),
            pl.col("enhancer_end"),
        ]
    ).alias("enhancer_id")


def _filter_enhancer_gene(
    source: pl.DataFrame, config: NetworkBuildConfig
) -> pl.DataFrame:
    score_for_filter = (
        pl.col("enhancer_gene_score").abs()
        if config.enhancer_gene_use_absolute_score
        else pl.col("enhancer_gene_score")
    )
    comparator = (
        score_for_filter >= config.enhancer_gene_cutoff
        if config.enhancer_gene_inclusive
        else score_for_filter > config.enhancer_gene_cutoff
    )
    required = [
        "target_gene",
        "enhancer_chrom",
        "enhancer_start",
        "enhancer_end",
        "enhancer_gene_score",
    ]
    keys = ["target_gene", "enhancer_chrom", "enhancer_start", "enhancer_end"]
    if "cell_type" in source.columns:
        required.append("cell_type")
        keys.insert(0, "cell_type")

    return (
        source.filter(
            pl.all_horizontal([pl.col(column).is_not_null() for column in required])
            & pl.col("enhancer_gene_score").is_finite()
            & comparator
        )
        .with_columns(score_for_filter.alias("_filter_score"))
        .sort("_filter_score", descending=True)
        .unique(subset=keys, keep="first", maintain_order=True)
        .drop("_filter_score")
        .with_columns(
            _enhancer_id_expr(),
            pl.concat_str([pl.lit("gene:"), pl.col("target_gene")]).alias(
                "target_gene_id"
            ),
            pl.lit("enhancer_target_gene").alias("edge_type"),
        )
        .with_columns(
            pl.col("enhancer_id").alias("source"),
            pl.col("target_gene_id").alias("target"),
        )
    )


def _binding_key_columns(frame: pl.DataFrame) -> list[str]:
    columns = ["tf", "enhancer_chrom", "enhancer_start", "enhancer_end"]
    if "cell_type" in frame.columns:
        columns.insert(0, "cell_type")
    return columns


def _prepare_binding_candidates(
    binding: pl.DataFrame,
    enhancer_gene_edges: pl.DataFrame,
) -> pl.DataFrame:
    enhancer_columns = ["enhancer_chrom", "enhancer_start", "enhancer_end"]
    if "cell_type" in binding.columns and "cell_type" in enhancer_gene_edges.columns:
        enhancer_columns.insert(0, "cell_type")
    eligible = enhancer_gene_edges.select(enhancer_columns).unique()

    required = ["tf", "enhancer_chrom", "enhancer_start", "enhancer_end"]
    if "cell_type" in binding.columns:
        required.append("cell_type")
    binding_keys = _binding_key_columns(binding)

    candidates = (
        binding.filter(
            pl.all_horizontal([pl.col(column).is_not_null() for column in required])
            & pl.col("tf_binding_score").is_not_null()
            & pl.col("tf_binding_score").is_finite()
        )
        .join(eligible, on=enhancer_columns, how="semi")
        .sort("tf_binding_score", descending=True)
        .unique(subset=binding_keys, keep="first", maintain_order=True)
    )
    if candidates.is_empty():
        raise ValueError(
            "no TF-binding candidates overlap enhancer-gene edges after cutoff filtering"
        )
    return candidates


def _add_binding_edge_columns(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        _enhancer_id_expr(),
        pl.concat_str([pl.lit("tf:"), pl.col("tf")]).alias("tf_id"),
        pl.lit("tf_enhancer").alias("edge_type"),
    ).with_columns(
        pl.col("tf_id").alias("source"),
        pl.col("enhancer_id").alias("target"),
    )


def _filter_binding_top_fraction(
    candidates: pl.DataFrame,
    config: NetworkBuildConfig,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:

    group_by = list(config.binding_group_by)
    missing_groups = set(group_by) - set(candidates.columns)
    if missing_groups:
        raise ValueError(
            f"binding cutoff groups are missing from binding input: {sorted(missing_groups)}"
        )
    quantile = 1.0 - config.binding_top_fraction
    cutoff_expr = (
        pl.col("tf_binding_score")
        .quantile(quantile, interpolation="linear")
        .alias("tf_binding_cutoff")
    )
    if group_by:
        cutoffs = candidates.group_by(group_by).agg(
            cutoff_expr,
            pl.len().alias("n_binding_candidates"),
        )
        selected = candidates.join(cutoffs, on=group_by, how="left")
    else:
        cutoff = candidates.select(cutoff_expr).item()
        cutoffs = pl.DataFrame(
            {
                "tf_binding_cutoff": [float(cutoff)],
                "n_binding_candidates": [candidates.height],
            }
        )
        selected = candidates.with_columns(
            pl.lit(float(cutoff)).alias("tf_binding_cutoff")
        )

    selected_expr = pl.col("tf_binding_score") >= pl.col("tf_binding_cutoff")
    if config.binding_min_score is not None:
        selected_expr &= pl.col("tf_binding_score") >= config.binding_min_score
    tested = _add_binding_edge_columns(
        selected.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("tf_binding_p_value"),
            pl.lit(None, dtype=pl.Float64).alias("tf_binding_fdr"),
            pl.lit(None, dtype=pl.UInt64).alias("tf_binding_control_count"),
            selected_expr.alias("tf_binding_selected"),
        )
    )
    selected = tested.filter(pl.col("tf_binding_selected"))

    if group_by:
        selected_counts = selected.group_by(group_by).agg(
            pl.len().alias("n_binding_selected")
        )
        cutoffs = cutoffs.join(selected_counts, on=group_by, how="left")
    else:
        cutoffs = cutoffs.with_columns(
            pl.lit(selected.height).alias("n_binding_selected")
        )
    cutoffs = cutoffs.with_columns(
        pl.col("n_binding_selected").fill_null(0),
        pl.lit(config.binding_top_fraction).alias("requested_top_fraction"),
        (
            pl.col("n_binding_selected").fill_null(0) / pl.col("n_binding_candidates")
        ).alias("observed_selected_fraction"),
    )
    return selected, cutoffs, tested


def _add_bh_fdr(
    frame: pl.DataFrame,
    group_by: list[str],
) -> pl.DataFrame:
    sort_columns = [*group_by, "tf_binding_p_value", "_candidate_order"]
    ranked = frame.sort(sort_columns)
    if group_by:
        rank = pl.int_range(1, pl.len() + 1).over(group_by)
        n_tests = pl.len().over(group_by)
        adjusted = pl.col("_bh_raw").cum_min(reverse=True).over(group_by)
    else:
        rank = pl.int_range(1, pl.len() + 1)
        n_tests = pl.len()
        adjusted = pl.col("_bh_raw").cum_min(reverse=True)
    return (
        ranked.with_columns(
            rank.cast(pl.UInt64).alias("_bh_rank"),
            n_tests.cast(pl.UInt64).alias("_bh_n_tests"),
        )
        .with_columns(
            (
                pl.col("tf_binding_p_value")
                * pl.col("_bh_n_tests")
                / pl.col("_bh_rank")
            ).alias("_bh_raw")
        )
        .with_columns(adjusted.clip(upper_bound=1.0).alias("tf_binding_fdr"))
        .sort("_candidate_order")
        .drop("_bh_rank", "_bh_n_tests", "_bh_raw")
    )


def _filter_binding_closed_control(
    candidates: pl.DataFrame,
    controls: pl.DataFrame,
    config: NetworkBuildConfig,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    null_groups = list(config.binding_null_group_by)
    fdr_groups = list(config.binding_fdr_group_by)
    needed_groups = set(null_groups) | set(fdr_groups)
    missing_candidates = needed_groups - set(candidates.columns)
    missing_controls = set(null_groups) - set(controls.columns)
    if missing_candidates:
        raise ValueError(
            "binding candidates are missing configured statistical groups: "
            f"{sorted(missing_candidates)}"
        )
    if missing_controls:
        raise ValueError(
            "closed controls are missing configured null groups: "
            f"{sorted(missing_controls)}"
        )

    required = [
        "tf",
        "enhancer_chrom",
        "enhancer_start",
        "enhancer_end",
        *[column for column in null_groups if column != "tf"],
    ]
    controls = (
        controls.filter(
            pl.all_horizontal([pl.col(column).is_not_null() for column in required])
            & pl.col("tf_binding_score").is_not_null()
            & pl.col("tf_binding_score").is_finite()
        )
        .sort("tf_binding_score", descending=True)
        .unique(
            subset=_binding_key_columns(controls),
            keep="first",
            maintain_order=True,
        )
    )
    if controls.is_empty():
        raise ValueError("closed TF-binding control table has no valid rows")

    overlap_keys = list(
        dict.fromkeys(
            [
                *null_groups,
                "enhancer_chrom",
                "enhancer_start",
                "enhancer_end",
            ]
        )
    )
    overlap = candidates.select(overlap_keys).join(
        controls.select(overlap_keys).unique(),
        on=overlap_keys,
        how="semi",
    )
    if not overlap.is_empty():
        raise ValueError(
            "TF-binding candidates and closed controls overlap for "
            f"{overlap.height} grouped peak rows"
        )

    control_stats = controls.group_by(null_groups).agg(
        pl.len().cast(pl.UInt64).alias("n_binding_controls"),
        pl.col("tf_binding_score").min().alias("min_control_score"),
        pl.col("tf_binding_score").max().alias("max_control_score"),
    )
    candidate_groups = candidates.select(null_groups).unique()
    insufficient = candidate_groups.join(
        control_stats, on=null_groups, how="left"
    ).filter(
        pl.col("n_binding_controls").is_null()
        | (pl.col("n_binding_controls") < config.binding_min_control_count)
    )
    if not insufficient.is_empty():
        preview = (
            insufficient.select(*null_groups, "n_binding_controls").head(10).to_dicts()
        )
        raise ValueError(
            "closed-control groups are missing or smaller than "
            f"binding_min_control_count={config.binding_min_control_count}; "
            f"first groups: {preview}"
        )

    control_survival = (
        controls.group_by([*null_groups, "tf_binding_score"])
        .agg(pl.len().cast(pl.UInt64).alias("_n_control_at_score"))
        .sort([*null_groups, "tf_binding_score"])
        .with_columns(
            pl.col("_n_control_at_score")
            .cum_sum(reverse=True)
            .over(null_groups)
            .alias("_n_control_ge")
        )
        .rename({"tf_binding_score": "_control_score"})
        .select(*null_groups, "_control_score", "_n_control_ge")
    )
    tested = (
        candidates.with_row_index("_candidate_order")
        .join(
            control_stats.select(*null_groups, "n_binding_controls"),
            on=null_groups,
            how="left",
        )
        .sort([*null_groups, "tf_binding_score"])
        .join_asof(
            control_survival,
            left_on="tf_binding_score",
            right_on="_control_score",
            by=null_groups,
            strategy="forward",
            check_sortedness=False,
        )
        .with_columns(
            (
                (pl.col("_n_control_ge").fill_null(0).cast(pl.Float64) + 1.0)
                / (pl.col("n_binding_controls").cast(pl.Float64) + 1.0)
            ).alias("tf_binding_p_value")
        )
    )
    tested = _add_bh_fdr(tested, fdr_groups)
    selected_expr = pl.col("tf_binding_fdr") <= config.binding_fdr_threshold
    if config.binding_min_score is not None:
        selected_expr &= pl.col("tf_binding_score") >= config.binding_min_score
    cutoff_expr = (
        pl.lit(config.binding_min_score, dtype=pl.Float64)
        if config.binding_min_score is not None
        else pl.lit(None, dtype=pl.Float64)
    )
    tested = _add_binding_edge_columns(
        tested.with_columns(
            pl.col("n_binding_controls").alias("tf_binding_control_count"),
            cutoff_expr.alias("tf_binding_cutoff"),
            selected_expr.alias("tf_binding_selected"),
        ).drop("_candidate_order", "_control_score", "_n_control_ge")
    )
    selected = tested.filter(pl.col("tf_binding_selected"))

    test_summary = tested.group_by(null_groups).agg(
        pl.len().cast(pl.UInt64).alias("n_binding_candidates"),
        pl.col("tf_binding_selected").sum().cast(pl.UInt64).alias("n_binding_selected"),
        pl.col("tf_binding_p_value").min().alias("min_empirical_p_value"),
        pl.col("tf_binding_fdr").min().alias("min_bh_fdr"),
    )
    summary = (
        control_stats.join(test_summary, on=null_groups, how="inner")
        .with_columns(
            (1.0 / (pl.col("n_binding_controls") + 1)).alias(
                "minimum_attainable_p_value"
            ),
            pl.lit(config.binding_fdr_threshold).alias("requested_fdr"),
            (pl.col("n_binding_selected") / pl.col("n_binding_candidates")).alias(
                "observed_selected_fraction"
            ),
        )
        .sort(null_groups)
    )
    return selected, summary, tested


def _restrict_and_filter_binding(
    binding: pl.DataFrame,
    enhancer_gene_edges: pl.DataFrame,
    config: NetworkBuildConfig,
    binding_control: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    candidates = _prepare_binding_candidates(binding, enhancer_gene_edges)
    if config.binding_filter_method == "top_fraction":
        if binding_control is not None:
            raise ValueError(
                "closed controls were supplied but binding_filter_method is "
                "'top_fraction'"
            )
        return _filter_binding_top_fraction(candidates, config)
    if binding_control is None:
        raise ValueError(
            "closed_control_fdr requires closed TF-binding controls or an "
            "is_open column in the TF-binding input"
        )
    return _filter_binding_closed_control(candidates, binding_control, config)


def _build_triplets(
    tf_enhancer_edges: pl.DataFrame,
    enhancer_gene_edges: pl.DataFrame,
) -> pl.DataFrame:
    join_columns = ["enhancer_chrom", "enhancer_start", "enhancer_end"]
    if (
        "cell_type" in tf_enhancer_edges.columns
        and "cell_type" in enhancer_gene_edges.columns
    ):
        join_columns.insert(0, "cell_type")

    binding_columns = [
        *join_columns,
        "enhancer_id",
        "tf",
        "tf_id",
        "tf_binding_score",
        "tf_binding_cutoff",
        "tf_binding_p_value",
        "tf_binding_fdr",
        "tf_binding_control_count",
    ]
    if "cell_type" in tf_enhancer_edges.columns and "cell_type" not in binding_columns:
        binding_columns.insert(0, "cell_type")
    gene_columns = [
        *join_columns,
        "target_gene",
        "target_gene_name",
        "target_gene_id",
        "enhancer_gene_score",
    ]
    if "cell_type" in enhancer_gene_edges.columns and "cell_type" not in gene_columns:
        gene_columns.insert(0, "cell_type")

    return (
        tf_enhancer_edges.select(binding_columns)
        .join(
            enhancer_gene_edges.select(gene_columns),
            on=join_columns,
            how="inner",
        )
        .with_columns(pl.lit("tf_enhancer_target_gene").alias("triplet_type"))
        .sort(
            [
                column
                for column in ("cell_type", "tf", "target_gene", "enhancer_id")
                if column in tf_enhancer_edges.columns
                or column in enhancer_gene_edges.columns
                or column in {"tf", "target_gene", "enhancer_id"}
            ]
        )
    )


def _build_nodes(
    tf_enhancer_edges: pl.DataFrame,
    enhancer_gene_edges: pl.DataFrame,
) -> pl.DataFrame:
    tfs = tf_enhancer_edges.select(
        pl.col("tf_id").alias("node_id"),
        pl.lit("tf").alias("node_type"),
        pl.col("tf").alias("name"),
        pl.lit(None, dtype=pl.String).alias("chrom"),
        pl.lit(None, dtype=pl.Int64).alias("start"),
        pl.lit(None, dtype=pl.Int64).alias("end"),
    ).unique()
    enhancers = enhancer_gene_edges.select(
        pl.col("enhancer_id").alias("node_id"),
        pl.lit("enhancer").alias("node_type"),
        pl.col("enhancer_id").alias("name"),
        pl.col("enhancer_chrom").alias("chrom"),
        pl.col("enhancer_start").alias("start"),
        pl.col("enhancer_end").alias("end"),
    ).unique()
    genes = enhancer_gene_edges.select(
        pl.col("target_gene_id").alias("node_id"),
        pl.lit("gene").alias("node_type"),
        pl.col("target_gene_name").alias("name"),
        pl.lit(None, dtype=pl.String).alias("chrom"),
        pl.lit(None, dtype=pl.Int64).alias("start"),
        pl.lit(None, dtype=pl.Int64).alias("end"),
    ).unique()
    return pl.concat([tfs, enhancers, genes], how="vertical").sort(
        ["node_type", "node_id"]
    )


def _build_unified_edges(
    tf_enhancer_edges: pl.DataFrame,
    enhancer_gene_edges: pl.DataFrame,
    config: NetworkBuildConfig,
) -> pl.DataFrame:
    def cell_type_expr(frame: pl.DataFrame) -> pl.Expr:
        if "cell_type" in frame.columns:
            return pl.col("cell_type")
        return pl.lit(None, dtype=pl.String).alias("cell_type")

    binding = tf_enhancer_edges.select(
        "source",
        "target",
        "edge_type",
        cell_type_expr(tf_enhancer_edges),
        pl.col("tf_binding_score").alias("score"),
        pl.col("tf_binding_cutoff").alias("cutoff"),
        pl.col("tf_binding_p_value").alias("p_value"),
        pl.col("tf_binding_fdr").alias("fdr"),
        pl.col("tf_binding_control_count").alias("control_count"),
        "enhancer_id",
        pl.col("tf"),
        pl.lit(None, dtype=pl.String).alias("target_gene"),
    )
    enhancer_gene = enhancer_gene_edges.select(
        "source",
        "target",
        "edge_type",
        cell_type_expr(enhancer_gene_edges),
        pl.col("enhancer_gene_score").alias("score"),
        pl.lit(config.enhancer_gene_cutoff).alias("cutoff"),
        pl.lit(None, dtype=pl.Float64).alias("p_value"),
        pl.lit(None, dtype=pl.Float64).alias("fdr"),
        pl.lit(None, dtype=pl.UInt64).alias("control_count"),
        "enhancer_id",
        pl.lit(None, dtype=pl.String).alias("tf"),
        "target_gene",
    )
    return pl.concat([binding, enhancer_gene], how="vertical").sort(
        ["edge_type", "source", "target"]
    )


def build_grn(
    enhancer_gene: TableLike,
    tf_binding: TableLike,
    *,
    tf_binding_control: TableLike | None = None,
    config: NetworkBuildConfig | None = None,
    gene_activity: TableLike | None = None,
    pagerank_config: Any | None = None,
) -> NetworkBuildResult:
    """Build filtered TF-enhancer and enhancer-target-gene network tables.

    Parameters
    ----------
    enhancer_gene
        DataFrame or parquet/TSV/CSV path containing enhancer-target-gene
        scores. Common column aliases such as ``gene``/``gene_id``,
        ``enh_chrom``/``enhancer_chrom`` and ``score``/``gi_score`` are
        recognized automatically.
    tf_binding
        DataFrame, parquet dataset directory, or table path containing TF,
        enhancer coordinates, and a binding score such as ``max_binding``.
        For ``closed_control_fdr``, this input must contain open candidate rows;
        alternatively, provide both open and closed rows plus an ``is_open``
        column and omit ``tf_binding_control``.
    tf_binding_control
        Optional table of closed-peak TF-binding scores. It must use the same
        score, TF, cell-type, and coordinate columns as ``tf_binding``. Closed
        controls are used only by ``closed_control_fdr``.
    config
        Filtering and column mapping. Defaults to an enhancer-gene score cutoff
        of 1.0 followed by a global top-10% TF-binding filter.

    Returns
    -------
    NetworkBuildResult
        Canonical nodes, unified edges, the two typed edge tables, joined
        TF-enhancer-gene triplets, binding cutoffs, and provenance metadata.
    """
    config = config or NetworkBuildConfig()
    enhancer_gene_input = _read_table(enhancer_gene)
    tf_binding_input = _read_table(tf_binding)
    tf_binding_control_input = (
        _read_table(tf_binding_control) if tf_binding_control is not None else None
    )

    enhancer_gene_canonical = _canonicalize_enhancer_gene(enhancer_gene_input, config)
    binding_canonical = _canonicalize_binding(tf_binding_input, config)
    control_canonical = (
        _canonicalize_binding(
            tf_binding_control_input,
            config,
            include_open=False,
        )
        if tf_binding_control_input is not None
        else None
    )
    if config.binding_filter_method == "closed_control_fdr":
        if control_canonical is None:
            if "is_open" not in binding_canonical.columns:
                raise ValueError(
                    "closed_control_fdr requires tf_binding_control or an "
                    "open-status column such as 'is_open'"
                )
            control_canonical = binding_canonical.filter(~pl.col("is_open")).drop(
                "is_open"
            )
            binding_canonical = binding_canonical.filter(pl.col("is_open")).drop(
                "is_open"
            )
        elif "is_open" in binding_canonical.columns:
            binding_canonical = binding_canonical.filter(pl.col("is_open")).drop(
                "is_open"
            )
    elif config.binding_open_column is not None:
        binding_canonical = binding_canonical.filter(pl.col("is_open")).drop("is_open")
    enhancer_gene_edges = _filter_enhancer_gene(enhancer_gene_canonical, config)
    if enhancer_gene_edges.is_empty():
        raise ValueError("no enhancer-gene edges pass the configured cutoff")

    tf_enhancer_edges, binding_cutoffs, tf_binding_tests = _restrict_and_filter_binding(
        binding_canonical,
        enhancer_gene_edges,
        config,
        binding_control=control_canonical,
    )
    triplets = _build_triplets(tf_enhancer_edges, enhancer_gene_edges)
    nodes = _build_nodes(tf_enhancer_edges, enhancer_gene_edges)
    edges = _build_unified_edges(tf_enhancer_edges, enhancer_gene_edges, config)

    if config.binding_filter_method == "closed_control_fdr":
        binding_filter_step = (
            "closed-peak empirical upper-tail p value and Benjamini-Hochberg FDR"
        )
        binding_statistics = {
            "null": "TF-binding scores on user-supplied closed peaks",
            "interpretation": (
                "enrichment over closed chromatin; not a ChIP-calibrated "
                "probability of TF occupancy"
            ),
            "input_requirement": (
                "open candidates and closed controls must be complete before "
                "Top-K, quantile, or binding-score prefiltering"
            ),
            "empirical_p_value": "(1 + number of control scores >= observed) / (1 + number of controls)",
            "null_groups": list(config.binding_null_group_by),
            "multiple_testing": "Benjamini-Hochberg",
            "fdr_families": list(config.binding_fdr_group_by),
            "fdr_threshold": config.binding_fdr_threshold,
        }
    else:
        binding_filter_step = "TF-binding top-score quantile on surviving enhancers"
        binding_statistics = {
            "quantile": 1.0 - config.binding_top_fraction,
            "tie_rule": "all scores greater than or equal to the cutoff are retained",
        }

    pagerank_result = None
    if gene_activity is not None:
        from .pagerank import run_pagerank

        pagerank_result = run_pagerank(
            triplets,
            gene_activity,
            config=pagerank_config,
        )

    metadata = {
        "definition": "TF -> enhancer -> target gene",
        "analysis_included": pagerank_result is not None,
        "filter_order": [
            "enhancer-target-gene score cutoff",
            binding_filter_step,
        ],
        "config": asdict(config),
        "binding_statistics": binding_statistics,
        "counts": {
            "enhancer_gene_input": enhancer_gene_input.height,
            "enhancer_gene_selected": enhancer_gene_edges.height,
            "tf_binding_input": tf_binding_input.height,
            "tf_binding_control_input": (
                tf_binding_control_input.height
                if tf_binding_control_input is not None
                else (control_canonical.height if control_canonical is not None else 0)
            ),
            "tf_binding_tested": tf_binding_tests.height,
            "tf_enhancer_selected": tf_enhancer_edges.height,
            "triplets": triplets.height,
            "nodes": nodes.height,
            "edges": edges.height,
        },
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    if pagerank_result is not None:
        metadata["pagerank"] = pagerank_result.metadata
        metadata["counts"].update({
            "pagerank_tf_gene_edges": pagerank_result.edges.height,
            "pagerank_nodes": pagerank_result.nodes.height,
        })
    return NetworkBuildResult(
        nodes=nodes,
        edges=edges,
        enhancer_gene_edges=enhancer_gene_edges,
        tf_enhancer_edges=tf_enhancer_edges,
        tf_binding_tests=tf_binding_tests,
        triplets=triplets,
        binding_cutoffs=binding_cutoffs,
        metadata=metadata,
        pagerank=pagerank_result,
    )


def write_grn(
    result: NetworkBuildResult,
    out_dir: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write a :class:`NetworkBuildResult` as Parquet tables plus metadata."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"refusing to overwrite non-empty directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "nodes.parquet": result.nodes,
        "edges.parquet": result.edges,
        "enhancer_gene_edges.parquet": result.enhancer_gene_edges,
        "tf_enhancer_edges.parquet": result.tf_enhancer_edges,
        "tf_binding_tests.parquet": result.tf_binding_tests,
        "tf_enhancer_gene_triplets.parquet": result.triplets,
        "tf_binding_cutoffs.parquet": result.binding_cutoffs,
    }
    for name, table in tables.items():
        table.write_parquet(out_dir / name, compression="zstd", statistics=True)
    if result.pagerank is not None:
        from .pagerank import write_pagerank

        write_pagerank(result.pagerank, out_dir / "pagerank", overwrite=True)
    (out_dir / "metadata.json").write_text(json.dumps(result.metadata, indent=2) + "\n")
    return out_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enhancer-gene", type=Path, required=True)
    parser.add_argument("--tf-binding", type=Path, required=True)
    parser.add_argument(
        "--tf-binding-control",
        type=Path,
        help="closed-peak TF-binding table used as the empirical null",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--enhancer-gene-cutoff", type=float, default=1.0)
    parser.add_argument("--enhancer-gene-absolute", action="store_true")
    parser.add_argument("--binding-top-fraction", type=float, default=0.10)
    parser.add_argument(
        "--binding-filter-method",
        choices=("top_fraction", "closed_control_fdr"),
        help=(
            "binding filter; defaults to closed_control_fdr when "
            "--tf-binding-control is supplied, otherwise top_fraction"
        ),
    )
    parser.add_argument("--binding-fdr-threshold", type=float, default=0.05)
    parser.add_argument("--binding-min-score", type=float)
    parser.add_argument("--binding-min-control-count", type=int, default=100)
    parser.add_argument(
        "--binding-group-by",
        nargs="*",
        default=(),
        choices=("cell_type", "tf"),
        help="optional cutoff groups; omit for a global top-10%% cutoff",
    )
    parser.add_argument(
        "--binding-null-group-by",
        nargs="*",
        default=("cell_type", "tf"),
        choices=("cell_type", "tf"),
        help="groups defining separate closed-control null distributions",
    )
    parser.add_argument(
        "--binding-fdr-group-by",
        nargs="*",
        default=("cell_type",),
        choices=("cell_type", "tf"),
        help="groups defining separate BH multiple-testing families",
    )
    parser.add_argument("--enhancer-gene-score-column")
    parser.add_argument("--binding-score-column")
    parser.add_argument(
        "--binding-open-column",
        help=(
            "optional Boolean column used to split one TF-binding table into "
            "open candidates and closed controls"
        ),
    )
    parser.add_argument("--enhancer-gene-gene-column")
    parser.add_argument(
        "--gene-activity",
        type=Path,
        help="optional cell-type gene activity table; when supplied, run PageRank",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    binding_filter_method = args.binding_filter_method or (
        "closed_control_fdr" if args.tf_binding_control is not None else "top_fraction"
    )
    config = NetworkBuildConfig(
        enhancer_gene_cutoff=args.enhancer_gene_cutoff,
        enhancer_gene_use_absolute_score=args.enhancer_gene_absolute,
        binding_top_fraction=args.binding_top_fraction,
        binding_group_by=tuple(args.binding_group_by),
        binding_filter_method=binding_filter_method,
        binding_fdr_threshold=args.binding_fdr_threshold,
        binding_null_group_by=tuple(args.binding_null_group_by),
        binding_fdr_group_by=tuple(args.binding_fdr_group_by),
        binding_min_control_count=args.binding_min_control_count,
        binding_min_score=args.binding_min_score,
        enhancer_gene_score_column=args.enhancer_gene_score_column,
        enhancer_gene_gene_column=args.enhancer_gene_gene_column,
        binding_score_column=args.binding_score_column,
        binding_open_column=args.binding_open_column,
    )
    result = build_grn(
        args.enhancer_gene,
        args.tf_binding,
        tf_binding_control=args.tf_binding_control,
        config=config,
        gene_activity=args.gene_activity,
    )
    write_grn(result, args.out_dir, overwrite=args.overwrite)
    print(json.dumps(result.metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
