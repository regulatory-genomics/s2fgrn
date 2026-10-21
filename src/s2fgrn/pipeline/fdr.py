"""Empirical low-open enhancer--gene FDR filtering."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import polars as pl


def bh_adjust(p_values):
    values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranked = values[order]
    adjusted = np.minimum.accumulate(
        (ranked * len(ranked) / np.arange(1, len(ranked) + 1))[::-1]
    )[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.clip(adjusted, 0.0, 1.0)
    return result


def empirical_p_values(null_scores, observed_scores):
    null_sorted = np.sort(np.asarray(null_scores, dtype=np.float64))
    observed = np.asarray(observed_scores, dtype=np.float64)
    n_ge = null_sorted.size - np.searchsorted(null_sorted, observed, side="left")
    return (1.0 + n_ge) / (1.0 + null_sorted.size)


def interval_means(intervals: pl.DataFrame, bigwig: str | Path):
    """Return mean BigWig signal for peak_chrom/start/end rows."""
    import pyBigWig
    required = {"peak_chrom", "peak_start", "peak_end"}
    missing = required - set(intervals.columns)
    if missing:
        raise ValueError(f"missing interval columns: {sorted(missing)}")
    bw = pyBigWig.open(str(bigwig))
    try:
        values = []
        for row in intervals.iter_rows(named=True):
            x = np.asarray(bw.values(str(row["peak_chrom"]), int(row["peak_start"]),
                                     int(row["peak_end"]), numpy=True), dtype=float)
            values.append(float(np.nanmean(x)) if x.size else 0.0)
        return np.asarray(values, dtype=float)
    finally:
        bw.close()


def filter_empirical_fdr(pairs, open_regions, bigwig, *, null_pairs_target=100_000,
                         fdr_cutoff=0.05):
    """Filter one cell type using the low-open empirical null.

    Returns ``(tested_pairs, significant_pairs, metadata)``.  ``pairs`` must
    contain gene_id, peak_index, peak_chrom, peak_start, peak_end and score.
    """
    coords = ["peak_chrom", "peak_start", "peak_end"]
    open_coords = open_regions.select(coords).unique()
    candidate = pairs.join(open_coords, on=coords, how="inner")
    closed = pairs.join(open_coords, on=coords, how="anti").group_by(coords).agg(
        pl.len().alias("pair_count")
    )
    if closed.is_empty():
        raise ValueError("no closed peaks available for empirical null")
    closed = closed.with_columns(pl.Series("mean_bigwig_signal", interval_means(closed, bigwig)))
    closed = closed.sort(["mean_bigwig_signal", *coords])
    cumulative = closed["pair_count"].cum_sum().to_numpy()
    n_peaks = int(np.searchsorted(cumulative, null_pairs_target, side="left") + 1)
    null_peaks = closed.head(n_peaks)
    null_rows = pairs.join(null_peaks.select(coords), on=coords, how="inner")
    observed = candidate["score"].to_numpy().astype(float)
    finite = np.isfinite(observed)
    candidate = candidate.filter(pl.Series(finite))
    observed, null = observed[finite], null_rows["score"].to_numpy().astype(float)
    null = null[np.isfinite(null)]
    p_values = empirical_p_values(null, observed)
    q_values = bh_adjust(p_values)
    tested = candidate.with_columns(
        pl.Series("empirical_p_value_low_open", p_values),
        pl.Series("q_low_open", q_values),
        pl.Series("pass_fdr_low_open", q_values <= fdr_cutoff),
    )
    metadata = {"null_peaks": int(null_peaks.height), "null_pairs": int(null_rows.height),
                "tested_pairs": int(tested.height),
                "significant_pairs": int((q_values <= fdr_cutoff).sum()),
                "q_cutoff": float(fdr_cutoff)}
    return tested, tested.filter(pl.col("pass_fdr_low_open")), metadata
