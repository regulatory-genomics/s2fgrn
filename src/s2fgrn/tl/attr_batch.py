"""Batch attribution: loop over a gene list and call run_model per TSS.

Resumable: skips any gene whose ``{out_dir}/{gene_id}.pt`` bundle already exists.

Supports TSS-based or feature-based (e.g. exon) attribution masking.
"""
from pathlib import Path
from typing import Any

import polars as pl
from tqdm import tqdm

from s2fgrn.attr.gradxinput import run_model
from s2fgrn.data.genome import Genome


def run(
    *,
    genes_tsv: Path | str,
    genome: Genome,
    model,
    device: str,
    out_dir: Path | str,
    seq_len: int,
    center_bin: int,
    promoter_half_bins: int,
    tracks: Any,
    attr_feature: str | list[str] = 'TSS',
    gtf_features: pl.DataFrame | None = None,
    resolution: int = 128,
) -> list[Path]:
    """Compute and save a per-gene attribution bundle for each row in ``genes_tsv``.

    ``genes_tsv`` columns (header row required): ``gene_id``, ``chrom``, ``tss``.

    Parameters
    ----------
    attr_feature : 'TSS' (default) | 'exon' | 'CDS' | list[str]
        Which feature(s) to attribute against. Non-TSS values require
        ``gtf_features``.
    gtf_features : polars.DataFrame, optional
        Columns: 'gene_symbol', 'feature', 'chrom', 'chrom_start', 'chrom_end'.
        Required when attr_feature != 'TSS'.
    resolution : int, default 128
        Output bin resolution in bp.

    Returns the list of bundle paths (one per gene).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if attr_feature != 'TSS' and gtf_features is None:
        raise ValueError("gtf_features must be provided when attr_feature != 'TSS'")

    genes = pl.read_csv(genes_tsv, separator='\t')
    bundle_paths: list[Path] = []

    for row in tqdm(genes.iter_rows(named=True), total=genes.height, desc='attr'):
        gene_id, chrom, tss = row['gene_id'], row['chrom'], int(row['tss'])
        bundle = out_dir / f'{gene_id}.pt'
        if bundle.exists():
            bundle_paths.append(bundle)
            continue

        run_model(
            genome, model, device, chrom, tss,
            seq_len=seq_len,
            center_bin=center_bin,
            promoter_half_bins=promoter_half_bins,
            tracks=tracks,
            gene_name=gene_id,
            save_dir=out_dir,
            attr_feature=attr_feature,
            gtf_features=gtf_features,
            resolution=resolution,
        )
        bundle_paths.append(bundle)

    return bundle_paths


def load_exon_features_from_gtf(
    gtf_path: Path | str,
    *,
    feature: str | list[str] = 'exon',
) -> pl.DataFrame:
    """Load exon (or other feature) records from a GENCODE GTF.

    Returns a DataFrame with columns:
        gene_symbol, feature, chrom, chrom_start, chrom_end, strand

    Parameters
    ----------
    gtf_path : Path | str
        Path to GTF (gz-compressed accepted).
    feature : str | list[str], default 'exon'
        GTF feature type(s) to keep (column 3). Common: 'exon', 'CDS',
        'transcript', 'five_prime_utr', 'three_prime_utr'. Use 'transcript'
        (with the strand column) to locate transcript end sites for TES scoring.
    """
    import gzip

    if isinstance(feature, str):
        keep_features = {feature}
    else:
        keep_features = set(feature)

    rows = []
    opener = gzip.open if str(gtf_path).endswith('.gz') else open
    with opener(gtf_path, 'rt') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 9:
                continue
            feat = parts[2]
            if feat not in keep_features:
                continue
            chrom = parts[0]
            if not chrom.startswith('chr'):
                chrom = 'chr' + chrom
            chrom_start = int(parts[3]) - 1   # GTF is 1-based; convert to 0-based half-open
            chrom_end = int(parts[4])
            strand = parts[6]
            attrs = parts[8]
            gene_name = None
            for attr in attrs.split(';'):
                attr = attr.strip()
                if attr.startswith('gene_name'):
                    gene_name = attr.split('"')[1]
                    break
            if gene_name is None:
                continue
            rows.append({
                'gene_symbol': gene_name,
                'feature': feat,
                'chrom': chrom,
                'chrom_start': chrom_start,
                'chrom_end': chrom_end,
                'strand': strand,
            })

    return pl.DataFrame(rows)
