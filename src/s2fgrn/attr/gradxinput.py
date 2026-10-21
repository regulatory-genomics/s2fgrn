"""Grad-x-input attribution with optional exon-based mask.

Reference: regbench EnhancerBenchmarker (DECODE project) - supports attribution
on TSS, exon, or other GTF features by building a mask over output bins
covering those features.

Usage:
    # Default (TSS-only, backward-compatible):
    run_model(genome, model, device, chrom, tss, ...)

    # With exon attribution:
    run_model(genome, model, device, chrom, tss, ...,
              attr_feature='exon', gtf_features=exon_df)
"""
import math
from pathlib import Path

import numpy as np
import polars as pl
import torch


def _get_output_bin_range(
    input_length: int,
    attr_length: int,
    resolution: int,
    loc: int,
    start: int,
    output_bin_len: int,
) -> tuple[int, int]:
    """Map a genomic location to output bin range, given input window offset.

    Mirrors regbench.tasks.base.get_output_bin_range: handles the asymmetric
    output window (cropped from input on both sides) by computing the
    `removed` offset.
    """
    bins_span = attr_length // resolution
    removed = (input_length - output_bin_len * resolution) // 2
    center_bin = (loc - start - removed) / resolution
    start_bin = math.floor(center_bin - bins_span / 2)
    end_bin = start_bin + bins_span
    start_bin = max(0, min(start_bin, output_bin_len))
    end_bin = max(0, min(end_bin, output_bin_len))
    return start_bin, end_bin


def _build_attribution_mask(
    output_shape: tuple[int, int],
    *,
    attr_feature: str | list[str],
    chrom: str,
    tss: int,
    win_start: int,
    win_end: int,
    seq_len: int,
    resolution: int,
    output_bin_len: int,
    promoter_half_bins: int,
    tracks,
    gene_name: str | None,
    gtf_features: pl.DataFrame | None,
) -> np.ndarray:
    """Build a (output_bin_len, n_tracks) mask over which positions to backprop.

    - 'TSS' (or list containing 'TSS' only): mask the promoter window
      [center - phb, center + phb) on the length axis.
    - Other features (e.g. 'exon', 'CDS'): mask each feature span (per row in
      gtf_features) covering that gene; falls back to TSS window if no
      features found.
    """
    n_bins, n_tracks = output_shape
    mask = np.zeros((n_bins, n_tracks), dtype=np.float32)

    # normalize attr_feature
    if isinstance(attr_feature, str):
        is_tss_only = (attr_feature == 'TSS')
        feat_filter = [attr_feature] if attr_feature != 'TSS' else None
    else:
        feat_filter = [f for f in attr_feature if f != 'TSS']
        is_tss_only = (len(feat_filter) == 0)

    # default: TSS-centered promoter window
    def _add_tss_mask():
        center_bin = n_bins // 2
        p_lo = max(0, center_bin - promoter_half_bins)
        p_hi = min(n_bins, center_bin + promoter_half_bins)
        if isinstance(tracks, (list, tuple)):
            for t in tracks:
                mask[p_lo:p_hi, t] = 1.0
        elif isinstance(tracks, slice):
            mask[p_lo:p_hi, tracks] = 1.0
        elif isinstance(tracks, int):
            mask[p_lo:p_hi, tracks] = 1.0
        else:
            mask[p_lo:p_hi, :] = 1.0

    if is_tss_only:
        _add_tss_mask()
        return mask

    # feature-based masking (e.g. exon)
    if gtf_features is None or gene_name is None:
        _add_tss_mask()
        return mask

    feat_df = gtf_features.filter(
        (pl.col('gene_symbol') == gene_name)
        & (pl.col('feature').is_in(feat_filter))
        & (pl.col('chrom') == chrom)
    )

    if feat_df.is_empty():
        # no exons annotated -> fall back to TSS window
        _add_tss_mask()
        return mask

    # add a mask span per feature
    added_any = False
    for row in feat_df.iter_rows(named=True):
        f_start = int(row['chrom_start'])
        f_end = int(row['chrom_end'])

        # skip features fully outside input window
        if f_end <= win_start or f_start >= win_end:
            continue

        f_center = (f_start + f_end) // 2
        f_attr_len = math.ceil((f_end - f_start) / resolution) * resolution
        if f_attr_len < resolution:
            f_attr_len = resolution

        s_bin, e_bin = _get_output_bin_range(
            seq_len, f_attr_len, resolution,
            f_center, win_start, n_bins,
        )
        if s_bin >= e_bin:
            continue

        if isinstance(tracks, (list, tuple)):
            for t in tracks:
                mask[s_bin:e_bin, t] = 1.0
        elif isinstance(tracks, slice):
            mask[s_bin:e_bin, tracks] = 1.0
        elif isinstance(tracks, int):
            mask[s_bin:e_bin, tracks] = 1.0
        else:
            mask[s_bin:e_bin, :] = 1.0
        added_any = True

    if not added_any:
        _add_tss_mask()

    return mask


def run_model(genome: 'Genome', model, device: str,
              chrom: str, tss: int,
              *,
              seq_len: int,
              center_bin: int,
              promoter_half_bins: int,
              tracks,
              gene_name: str | None = None,
              save_dir: 'str | Path | None' = None,
              attr_feature: str | list[str] = 'TSS',
              gtf_features: pl.DataFrame | None = None,
              resolution: int = 128) -> torch.Tensor:
    """
    Run model forward+backward for a gene TSS.

    Returns L2-normalised grad*input tensor of shape (1, 4, seq_len) on CPU.

    The model is expected to return a ``(B, L, C)`` tensor (length axis at
    ``dim=1``, channel/track axis at ``dim=2``).

    Parameters
    ----------
    seq_len : int
        Total input window length in bp; the fetched window is
        ``[tss - seq_len // 2, tss + seq_len // 2)``.
    center_bin : int
        Center bin index along the length axis (``dim=1``) of ``model(x)``,
        i.e. the bin that the TSS maps to.
    promoter_half_bins : int
        Half-width of the TSS promoter window in bins. Used for ``attr_feature='TSS'``
        and as a fallback when feature-based attribution finds no features.
    tracks : slice | list[int] | int
        Indices selecting entries on the channel/track axis (``dim=2``) of
        ``model(x)``.
    gene_name : str, optional
        Gene identifier. Stored in the saved bundle and used as the output
        filename stem when ``save_dir`` is provided. Falls back to
        ``f"{chrom}_{tss}"`` when not given.
    save_dir : Path | str, optional
        Directory to write a per-gene bundle ``{save_dir}/{stem}.pt``.
    attr_feature : str | list[str], default 'TSS'
        What to attribute against. 'TSS' uses the promoter window. Other
        values (e.g. 'exon', 'CDS', or a list like ['exon', 'CDS']) build a
        mask spanning all matching features for this gene from ``gtf_features``.
    gtf_features : polars.DataFrame, optional
        DataFrame with columns 'gene_symbol', 'feature', 'chrom', 'chrom_start',
        'chrom_end'. Required when ``attr_feature != 'TSS'``.
    resolution : int, default 128
        Output resolution (bp per bin) for mapping features -> output bins.
    """
    if attr_feature != 'TSS' and gtf_features is None:
        raise ValueError("gtf_features must be provided when attr_feature != 'TSS'")

    half = seq_len // 2
    win_start = tss - half
    win_end = tss + half

    seq_str = genome.fetch(chrom, win_start, win_end, one_hot=False)
    from s2fgrn.data.utils import one_hot_encode_dna
    seq_np = one_hot_encode_dna(seq_str)
    x = torch.from_numpy(seq_np).unsqueeze(0).float().permute(0, 2, 1).to(device)
    x.requires_grad_(True)

    with torch.autocast(device, dtype=torch.bfloat16, enabled=(device == 'cuda')):
        output = model(x)
        # output shape: (B, n_bins, n_tracks)
        n_bins = output.shape[1]
        n_tracks = output.shape[2]

        if attr_feature == 'TSS':
            # backward-compatible TSS-only path
            p_lo = center_bin - promoter_half_bins
            p_hi = center_bin + promoter_half_bins
            output[:, p_lo:p_hi, tracks].sum().backward()
        else:
            # build mask covering selected features (e.g. exon)
            mask_np = _build_attribution_mask(
                (n_bins, n_tracks),
                attr_feature=attr_feature,
                chrom=chrom,
                tss=tss,
                win_start=win_start,
                win_end=win_end,
                seq_len=seq_len,
                resolution=resolution,
                output_bin_len=n_bins,
                promoter_half_bins=promoter_half_bins,
                tracks=tracks,
                gene_name=gene_name,
                gtf_features=gtf_features,
            )
            mask_t = torch.from_numpy(mask_np).to(output.device).to(output.dtype)
            (output[0] * mask_t).sum().backward()

    grad = x.grad.cpu()
    gi = grad * x.detach().cpu()
    l2 = torch.linalg.norm(gi)
    if l2 > 0:
        gi = gi / l2
        grad = grad / l2

    del x, output
    torch.cuda.empty_cache()

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        stem = gene_name if gene_name is not None else f"{chrom}_{tss}"
        out_path = save_dir / f"{stem}.pt"
        torch.save({
            'attr': gi,
            'grad': grad,
            'sequence': seq_str,
            'gene_name': gene_name,
            'chrom': chrom,
            'tss': tss,
            'win_start': win_start,
            'win_end': win_end,
            'attr_feature': attr_feature,
        }, out_path)

    return gi   # (1, 4, seq_len)


def enhancer_score(gi: torch.Tensor, win_start: int,
                   enh_start: int, enh_end: int,
                   *, seq_len: int) -> float:
    """
    Sum |grad*input| over the input positions corresponding to
    ``[enh_start, enh_end)``. Clipped to the full ``seq_len`` bp input window.
    Returns ``nan`` if the region falls entirely outside the input window.
    """
    inp_lo = max(enh_start - win_start, 0)
    inp_hi = min(enh_end - win_start, seq_len)

    if inp_lo >= inp_hi:
        return float('nan')

    return float(gi[0, :, inp_lo:inp_hi].abs().sum().item())
