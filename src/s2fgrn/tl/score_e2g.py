"""Score (gene, enhancer) candidate pairs using each gene's attribution bundle."""
from pathlib import Path

import polars as pl
import torch

from s2fgrn.attr.gradxinput import enhancer_score


def run(
    *,
    bundles_dir: Path | str,
    e2g_tsv: Path | str,
    seq_len: int,
    out_tsv: Path | str,
) -> Path:
    """For each (gene_id, enhancer) candidate, sum |attr| over the enhancer span.

    ``e2g_tsv`` columns: ``gene_id``, ``enh_chrom``, ``enh_start``, ``enh_end``.
    Bundles are expected at ``{bundles_dir}/{gene_id}.pt`` (matching ``attr_batch``).

    Writes ``out_tsv`` with the input columns plus ``score`` (float; NaN for
    enhancers fully outside the input window).
    """
    bundles_dir = Path(bundles_dir)
    out_tsv = Path(out_tsv)

    e2g = pl.read_csv(e2g_tsv, separator='\t')

    bundle_cache: dict[str, dict] = {}
    scores: list[float] = []

    for row in e2g.iter_rows(named=True):
        gene_id = row['gene_id']
        if gene_id not in bundle_cache:
            bundle_cache[gene_id] = torch.load(
                bundles_dir / f'{gene_id}.pt', weights_only=False,
            )
        bundle = bundle_cache[gene_id]
        scores.append(enhancer_score(
            bundle['attr'],
            bundle['win_start'],
            int(row['enh_start']),
            int(row['enh_end']),
            seq_len=seq_len,
        ))

    out = e2g.with_columns(pl.Series('score', scores))
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(out_tsv, separator='\t')
    return out_tsv
