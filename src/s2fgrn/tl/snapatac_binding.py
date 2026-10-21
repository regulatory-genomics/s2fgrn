"""SnapATAC2 PWM motif scanning for TF -> enhancer edges.

This module keeps SnapATAC2 as an optional runtime dependency.  Importing
``s2fgrn`` does not require SnapATAC2; the dependency is loaded only when
``predict_tf_binding`` is called.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import polars as pl


PEAK_COLUMNS = [
    "peak_index", "peak_chrom", "peak_start", "peak_end", "peak_center",
    "region_start", "region_end", "region",
]


def prepare_midpoint_regions(
    peaks: pl.DataFrame | str | Path,
    *,
    region_length: int = 150,
    fasta: str | Path | None = None,
) -> pl.DataFrame:
    """Create exact midpoint-centered regions from a peak table.

    Required columns are ``peak_index``, ``peak_chrom``, ``peak_start`` and
    ``peak_end``.  A ``cell_type`` column is preserved when present.
    """
    if region_length < 2 or region_length % 2:
        raise ValueError("region_length must be a positive even integer")
    if isinstance(peaks, pl.DataFrame):
        frame = peaks.clone()
    else:
        path = Path(peaks)
        frame = pl.read_parquet(path) if path.suffix == ".parquet" else pl.read_csv(path, separator="\t")
    required = {"peak_index", "peak_chrom", "peak_start", "peak_end"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"peak table is missing columns: {missing}")
    keys = ["peak_index"] + (["cell_type"] if "cell_type" in frame.columns else [])
    if frame.select(pl.struct(keys).n_unique()).item() != frame.height:
        raise ValueError(f"peaks are not unique by {keys}")
    half = region_length // 2
    result = (
        frame.with_columns(((pl.col("peak_start") + pl.col("peak_end")) // 2).alias("peak_center"))
        .with_columns((pl.col("peak_center") - half).alias("region_start"))
        .with_columns((pl.col("region_start") + region_length).alias("region_end"))
        .with_columns(
            pl.concat_str([
                pl.col("peak_chrom"), pl.lit(":"), pl.col("region_start"),
                pl.lit("-"), pl.col("region_end"),
            ]).alias("region")
        )
    )
    if result["region"].n_unique() != result.height:
        raise ValueError("centered region strings are not unique")
    if fasta is not None:
        # Read the standard FASTA index directly; this keeps pysam optional.
        fai = Path(f"{fasta}.fai")
        if not fai.is_file():
            raise FileNotFoundError(f"FASTA index not found: {fai}")
        lengths = {}
        for line in fai.read_text(encoding="utf-8").splitlines():
            fields = line.split("\t")
            if len(fields) >= 2:
                lengths[fields[0]] = int(fields[1])
        invalid = result.filter(
            (pl.col("region_start") < 0)
            | (pl.col("region_end") > pl.col("peak_chrom").replace_strict(lengths, return_dtype=pl.Int64))
        )
        if not invalid.is_empty():
            raise ValueError(f"{invalid.height} regions exceed FASTA bounds")
    return result


def predict_tf_binding(
    foreground: pl.DataFrame | str | Path,
    *,
    genome_fasta: str | Path,
    motifs: Any | None = None,
    pvalue: float = 1e-5,
    region_length: int = 150,
    cell_type: str | None = None,
    out_dir: str | Path | None = None,
    overwrite: bool = False,
) -> pl.DataFrame:
    """Predict binary PWM motif hits and return TF -> enhancer edges.

    ``foreground`` may be a Parquet/TSV table or a Polars DataFrame.  It may
    already contain midpoint region columns; otherwise they are generated.
    The output has one row per unique ``tf, peak_index`` hit and records the
    motif ID/name, coordinates, threshold, database and prediction API.
    """
    if not 0 < pvalue < 1:
        raise ValueError("pvalue must be between 0 and 1")
    regions = prepare_midpoint_regions(foreground, region_length=region_length, fasta=genome_fasta)
    if cell_type is not None and "cell_type" in regions.columns:
        regions = regions.filter(pl.col("cell_type") == cell_type)
    if regions.is_empty():
        raise ValueError("foreground has no regions after cell_type filtering")
    try:
        import rustworkx as rx
        import snapatac2 as snap
        from snapatac2.tools import NodeData
    except ImportError as exc:
        raise ImportError(
            "SnapATAC2 PWM prediction requires snapatac2 and rustworkx; "
            "install them in the SnapATAC2 environment"
        ) from exc
    if motifs is None:
        motifs = snap.datasets.cis_bp(unique=True)
    motif_rows = []
    for motif in motifs:
        tf = (motif.id if motif.name is None else motif.name).upper()
        motif_rows.append({"motif_id": motif.id, "motif_name": motif.name, "tf": tf})
    motif_table = pl.DataFrame(motif_rows)
    if motif_table.is_empty() or motif_table["tf"].n_unique() != motif_table.height:
        raise ValueError("motif database contains duplicate or no TF labels")
    lookup = {row["tf"]: (row["motif_id"], row["motif_name"]) for row in motif_rows}

    network = rx.PyDiGraph()
    region_row: dict[int, int] = {}
    for i, region in enumerate(regions["region"]):
        region_row[network.add_node(NodeData(region, "region"))] = i
    snap.tl.add_tf_binding(network, motifs=motifs, genome_fasta=genome_fasta, pvalue=pvalue)

    rows: list[dict[str, Any]] = []
    for motif_node in network.node_indices():
        node = network[motif_node]
        if node.type != "motif":
            continue
        if node.id not in lookup:
            raise ValueError(f"SnapATAC2 returned motif {node.id!r} absent from motif lookup")
        motif_id, motif_name = lookup[node.id]
        for region_node in network.successor_indices(motif_node):
            peak = regions.row(region_row[region_node], named=True)
            row = {
                "tf": node.id,
                "motif_id": motif_id,
                "motif_name": motif_name,
                "peak_index": peak["peak_index"],
                "peak_chrom": peak["peak_chrom"],
                "peak_start": peak["peak_start"],
                "peak_end": peak["peak_end"],
                "region": peak["region"],
                "motif_pvalue_threshold": pvalue,
                "motif_database": "CIS-BP unique",
                "prediction_api": "snap.tl.add_tf_binding",
            }
            if "cell_type" in peak:
                row["cell_type"] = peak["cell_type"]
            rows.append(row)
    output = pl.DataFrame(rows) if rows else pl.DataFrame({"tf": pl.Series([], dtype=pl.String)})
    if rows:
        output = output.unique([c for c in ("cell_type", "tf", "motif_id", "peak_index") if c in output.columns]).sort(
            [c for c in ("cell_type", "peak_index", "tf", "motif_id") if c in output.columns]
        )
    if out_dir is not None:
        out = Path(out_dir)
        if out.exists() and any(out.iterdir()) and not overwrite:
            raise FileExistsError(f"output directory is non-empty: {out}")
        if out.exists() and overwrite:
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        output.write_parquet(out / "tf_enhancer_bindings.parquet", compression="zstd", statistics=True)
        output.write_csv(out / "tf_enhancer_bindings.tsv", separator="\t")
        (out / "metadata.json").write_text(json.dumps({
            "prediction_api": "snap.tl.add_tf_binding",
            "motif_database": "CIS-BP unique",
            "motif_pvalue_threshold": pvalue,
            "region_definition": f"peak midpoint +/- {region_length // 2} bp",
            "foreground_regions": regions.height,
            "tf_enhancer_edges": output.height,
            "cell_type": cell_type,
        }, indent=2) + "\n")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foreground", type=Path, required=True)
    parser.add_argument("--genome-fasta", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cell-type")
    parser.add_argument("--pvalue", type=float, default=1e-5)
    parser.add_argument("--region-length", type=int, default=150)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    result = predict_tf_binding(
        args.foreground,
        genome_fasta=args.genome_fasta,
        cell_type=args.cell_type,
        pvalue=args.pvalue,
        region_length=args.region_length,
        out_dir=args.out_dir,
        overwrite=args.overwrite,
    )
    print(f"wrote {result.height:,} TF-enhancer motif edges to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
