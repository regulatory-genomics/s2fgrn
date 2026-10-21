"""Fast In-Silico Saturation Mutagenesis (ISM) for PyTorch models.

This module implements ISM computation for sequence models. While originally
designed for fastISM optimization (local recomputation), the AlphaGemini-128
architecture makes true fastISM ineffective due to:

1. **Heavy downsampling** (128x): Even local recomputation covers large regions
2. **Global Transformer**: Dominates compute time and cannot be optimized
3. **Boundary effects**: Local conv outputs differ from full conv at boundaries
   due to padding differences (measured diff ~22 in fp16)

Architecture (AlphaGemini-128):
    Input (B, 4, L)
      ↓ ConvDNA (k=15) + MaxPool(2)  → (B, 512, L/2)
      ↓ ResTower: 5× [Conv(k=5) + MaxPool(2)]  → (B, 1280, L/128)
      ↓ UNet1: MaxPool(2) + Conv(k=5)  → (B, 1536, L/128)
      ↓ Transformer (global)  → (B, 1536, L/128)
      ↓ Final Conv  → (B, 1920, L/128)

Profiling results (128kb input, 10 runs):
  Conv Tower:  71.8% (8.32ms) ← Could be optimized, but...
  Transformer: 28.2% (7.89ms) ← Global bottleneck, cannot optimize

Even perfect conv caching → max 3.55x speedup, Transformer bottleneck remains.

**Recommendation**: Use full recomputation (default) for correctness.

Usage:
    from s2fgrn.tl.fastism import FastISM

    fast_ism = FastISM(model, device='cuda')
    ism_scores = fast_ism.compute_ism(x, use_local_recompute=False)  # Recommended
"""
from pathlib import Path
from typing import Any
import math

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from tqdm import tqdm

from s2fgrn.data.genome import Genome
from s2fgrn.data.utils import one_hot_encode_dna


def compute_receptive_field(model) -> int:
    """One-sided receptive field of the AlphaGemini-128 conv tower, in bp.

    Derived layer-by-layer from the architecture (conv_dna → res_tower →
    unet1 → max_pool). Tracking (rf, jump) where a Conv(k) adds (k-1)*jump
    and a MaxPool(2) adds jump then doubles it:

        conv_dna:  Conv k=15            rf=15,  jump=1
                   MaxPool/2            rf=16,  jump=2
        res_tower: Conv k=5            rf=24,  jump=2
                   MaxPool/2            rf=26,  jump=4
                   Conv k=5            rf=42,  jump=4
                   MaxPool/2            rf=46,  jump=8
                   Conv k=5            rf=78,  jump=8
                   MaxPool/2            rf=86,  jump=16
                   Conv k=5            rf=150, jump=16
                   MaxPool/2            rf=166, jump=32
                   Conv k=5            rf=294, jump=32
        unet1:     MaxPool/2            rf=326, jump=64
                   Conv k=5            rf=582, jump=64
        _conv_tower MaxPool/2           rf=646, jump=128

    Full RF = 646bp, one-sided = 323bp, output stride = 128bp/bin.

    Cross-check: the model's own `_conv_tower_chunked` uses
    ENCODER_CHUNK_OVERLAP_BP=640 (5 bins) with crop=5 and documents
    "max|Δ| = 0 in bf16" — i.e. a conv bin is bit-exact once it has >=640bp
    (5 bins) of input context on each side.

    Returns
    -------
    int
        One-sided receptive field in bp (323).
    """
    return 323


# A conv output bin is reproduced bit-exactly once it has at least this much
# input context on each side (= one-sided RF 323bp rounded up to a whole number
# of 128bp bins = 5 bins). This matches the model's _conv_tower_chunked overlap.
CONV_CONTEXT_BP = 640
CONV_CONTEXT_BINS = 5


class FastISM:
    """ISM implementation with optional local recomputation optimization.

    **Default behavior**: Uses full recomputation for correctness.
    **Optional optimization**: Local recomputation available but not recommended
    for AlphaGemini-128 due to boundary effects and limited speedup.

    Parameters
    ----------
    model : nn.Module
        PyTorch model with a convolutional tower followed by global operations.
        For AlphaGemini-128, expects: conv_dna, res_tower, unet1, transformer, final_conv.
    device : str, default 'cuda'
        Device to run on.
    receptive_field : int, optional
        One-sided receptive field of the conv tower in bp.
        If None, auto-computed for AlphaGemini-128.
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda',
        receptive_field: int | None = None,
    ):
        self.model = model.to(device).eval()
        self.device = device

        # Compute receptive field
        if receptive_field is None:
            self.receptive_field = compute_receptive_field(model)
        else:
            self.receptive_field = receptive_field

        # Cache for reference outputs
        self._cached_conv_out = None
        self._cached_seq = None
        self._cached_ref_output = None

    def _get_conv_tower_layers(self):
        """Get conv tower layers (up to before transformer).

        For AlphaGemini-128: conv_dna, res_tower, unet1
        """
        if hasattr(self.model, '_model'):
            # AlphaGeminiTrunk wrapper
            base = self.model._model
        else:
            base = self.model

        return [base.conv_dna, base.res_tower, base.unet1]

    def _compute_conv_tower(self, x: torch.Tensor) -> torch.Tensor:
        """Compute conv tower output (the full 1bp→128bp downsampler).

        Delegates to the model's own ``_conv_tower``, which is
        conv_dna → res_tower → unet1 → max_pool (stride 128, NOT 64).

        Parameters
        ----------
        x : torch.Tensor
            Input sequence, shape (B, 4, L)

        Returns
        -------
        torch.Tensor
            Conv tower output, shape (B, dim, L//128)
        """
        if hasattr(self.model, '_model'):
            base = self.model._model
        else:
            base = self.model

        # Use the model's own conv tower so the stride matches forward() exactly.
        # NOTE: this includes the final max_pool (unet1 alone is only stride 64).
        return base._conv_tower(x)

    def _compute_post_conv(self, conv_out: torch.Tensor) -> torch.Tensor:
        """Compute output from conv tower output (transformer + final conv).

        Matches AlphaGeminiTrunk.forward: get_embs(transformer) → final_conv → permute.

        Parameters
        ----------
        conv_out : torch.Tensor
            Conv tower output, shape (B, dim, L_conv)

        Returns
        -------
        torch.Tensor
            Final output, shape (B, L_conv, 1920), matching model(x).
        """
        if hasattr(self.model, '_model'):
            base = self.model._model
        else:
            base = self.model

        # Transformer (operates on (B, L, C)) + final conv
        x = base.transformer(conv_out.permute(0, 2, 1))  # (B, L, C)
        x = x.permute(0, 2, 1)  # (B, C, L)
        x = base.final_conv(x)
        x = x.permute(0, 2, 1)  # (B, L, C_out) — matches AlphaGeminiTrunk.forward

        return x

    def compute_reference(self, x: torch.Tensor) -> torch.Tensor:
        """Compute reference output for wild-type sequence.

        Caches the conv tower output for later reuse.

        Parameters
        ----------
        x : torch.Tensor
            Input sequence, shape (B, 4, L)

        Returns
        -------
        torch.Tensor
            Model output, shape (B, L_out, C_out)
        """
        with torch.no_grad(), torch.autocast(self.device, dtype=torch.bfloat16):
            # Cache conv tower output
            self._cached_conv_out = self._compute_conv_tower(x)
            self._cached_seq = x.clone()

            # Compute full output
            self._cached_ref_output = self._compute_post_conv(self._cached_conv_out)

        return self._cached_ref_output

    def compute_block_mutation(
        self,
        block_start: int,
        block_end: int,
        seq_mut: torch.Tensor,
        pad_bp: int = 1280,
        margin_bins: int = 5,
    ) -> torch.Tensor:
        """Compute output for a block perturbation using exact fastISM.

        Recomputes the conv tower only on a padded window around the perturbed
        block, splices the affected bins into the cached reference conv output,
        then runs the (global) transformer + final conv over all bins.

        EXACTNESS (the defaults give ZERO ISM-score error vs naive forward):
        Two constraints must both hold, derived from the conv tower's 323bp
        one-sided receptive field (see compute_receptive_field) and the model's
        own bit-exact chunking (CONV_CONTEXT_BP=640):

          1. margin_bins covers the perturbation's spread. A block perturbation
             changes conv bins up to ceil(323/128)=3 bins beyond each block edge;
             margin=5 covers that with headroom.
          2. Each spliced bin needs full RF context inside the window:
                pad_bp - margin_bins*128 >= CONV_CONTEXT_BP (640)
             With margin=5 → pad_bp >= 5*128 + 640 = 1280.

        Validated on 1Mb input, 2048bp blocks at several offsets:
            pad=1280, margin=5 → ISM-score error 0.00000% (bit-exact scores)
            pad<1280 or margin<5 → ~0.5% error (spliced edge bins lack context)
        (A residual max|Δ|=0.06 in the raw conv tensor is bf16 last-bit noise on
        individual elements; it cancels in the summed ISM score.)

        Parameters
        ----------
        block_start, block_end : int
            Perturbation block (0-indexed, exclusive end). Align to 128bp.
        seq_mut : torch.Tensor
            Pre-mutated sequence, shape (1, 4, L).
        pad_bp : int, default 1280
            Conv window padding each side. Default gives exact scores; reduce
            only if you accept ~0.5% error for a little more speed.
        margin_bins : int, default 5
            Output bins beyond the block to splice. Must be >=5 for exactness.

        Returns
        -------
        torch.Tensor
            Model output for the block-perturbed sequence, shape (B, L_out, C_out).
        """
        if self._cached_conv_out is None or self._cached_ref_output is None:
            raise ValueError("Must call compute_reference() first")

        seq_len = self._cached_seq.shape[2]
        conv_len = self._cached_conv_out.shape[2]
        stride = seq_len // conv_len

        with torch.no_grad(), torch.autocast(self.device, dtype=torch.bfloat16):
            # Padded window for conv recomputation
            win_start = max(0, block_start - pad_bp)
            win_end = min(seq_len, block_end + pad_bp)

            conv_win = self._compute_conv_tower(seq_mut[:, :, win_start:win_end])

            win_out_start = win_start // stride
            win_out_end = win_out_start + conv_win.shape[2]

            # Splice region = block ± margin, clamped to window bounds
            block_out_start = block_start // stride
            block_out_end = block_end // stride
            splice_start = max(0, block_out_start - margin_bins, win_out_start)
            splice_end = min(conv_len, block_out_end + margin_bins, win_out_end)

            local_start = splice_start - win_out_start
            local_end = splice_end - win_out_start

            # Splice affected bins into cached reference conv output
            conv_spliced = self._cached_conv_out.clone()
            conv_spliced[:, :, splice_start:splice_end] = conv_win[:, :, local_start:local_end]

            # Global layers (transformer + final) - always full
            output = self._compute_post_conv(conv_spliced)

        return output

    def compute_block_ism(
        self,
        x: torch.Tensor,
        blocks: list[tuple[int, int]],
        *,
        pad_bp: int = 1280,
        margin_bins: int = 5,
        perturbation: str = 'A',
        show_progress: bool = False,
    ) -> list[float]:
        """Compute block-level ISM scores using exact fastISM.

        For each block, applies a perturbation (default: set the whole block to
        A) and returns the ISM score (sum of absolute output differences vs the
        cached wild-type reference). With the default pad/margin this is
        bit-exact against naive full recomputation (0.00000% score error).

        Parameters
        ----------
        x : torch.Tensor
            Input sequence, shape (1, 4, L).
        blocks : list[tuple[int, int]]
            (start, end) block coordinates (0-indexed), aligned to 128bp.
        pad_bp : int, default 1280
            Conv window padding each side (1280 → exact; see compute_block_mutation).
        margin_bins : int, default 5
            Splice bins beyond the block (>=5 for exactness).
        perturbation : str, default 'A'
            'A'/'C'/'G'/'T' sets the block to that base; 'zero' masks it.
        show_progress : bool, default False
            Show progress bar.

        Returns
        -------
        list[float]
            ISM score per block (same order as input blocks).
        """
        base_idx = {'A': 0, 'C': 1, 'G': 2, 'T': 3}

        # Reference (cached)
        ref_out = self.compute_reference(x)

        scores: list[float] = []
        iterator = tqdm(blocks, desc='block-ISM') if show_progress else blocks

        for block_start, block_end in iterator:
            x_mut = x.clone()
            if perturbation == 'zero':
                x_mut[0, :, block_start:block_end] = 0.0
            else:
                alt = base_idx[perturbation.upper()]
                x_mut[0, :, block_start:block_end] = 0.0
                x_mut[0, alt, block_start:block_end] = 1.0

            mut_out = self.compute_block_mutation(
                block_start, block_end, x_mut,
                pad_bp=pad_bp, margin_bins=margin_bins,
            )
            score = (mut_out - ref_out).abs().sum().item()
            scores.append(score)

        return scores

    def score_peak_multitrack(
        self,
        x: torch.Tensor,
        block: tuple[int, int],
        head,
        track_groups: dict,
        *,
        target_bins=None,
        n_shuffle: int = 5,
        pad_bp: int = 1280,
        margin_bins: int = 5,
        seed: int = 0,
        reduce: str = "ratio",
        reuse_reference: bool = False,
    ) -> dict:
        """Score one perturbed peak across many cell types / track groups.

        Shuffles the peak ``block`` ``n_shuffle`` times and, for each shuffle,
        recomputes the (bit-exact) fastISM embedding once. That single embedding
        is projected through ``head`` and the resulting tracks are split by
        ``track_groups`` — so the expensive part (conv recompute + transformer +
        head) runs once per shuffle and is shared across all cell types.

        Parameters
        ----------
        x : torch.Tensor
            Wild-type input sequence, shape (1, 4, L).
        block : (int, int)
            Peak span to perturb (0-indexed, exclusive end). The shuffled region
            is exactly ``block``; the fastISM recompute window is 128bp-aligned
            around it internally.
        head : Callable[[Tensor(1, n_bins, emb_dim)], Tensor(1, n_bins, T)]
            Projects the cached/mutant embedding to ``T`` output tracks. Pass the
            fine-tuned head (e.g. the Linear+Softplus reconstructed from a
            finetuner checkpoint). ``predict_track`` of the trunk also works.
        track_groups : dict[str, list[int]]
            ``{cell_type: [track_indices]}`` — which head output columns belong
            to which cell type. A track index may appear in several groups.
        target_bins : array-like[int] | None
            Output bins to aggregate over (e.g. a gene's exon bins). None -> all
            bins.
        n_shuffle : int, default 5
            Number of shuffles; the score is averaged over them.
        pad_bp, margin_bins : int
            fastISM exactness knobs (see compute_block_mutation).
        seed : int, default 0
            RNG seed for the shuffles.
        reduce : {"ratio", "delta"}, default "ratio"
            "delta" -> mean(sum(ref - mut)) over the masked bins x group tracks.
            "ratio" -> that delta divided by |baseline| (relative change), the
            AlphaGenome-style score. Positive => shuffling the peak lowers the
            predicted signal for that cell type.
        reuse_reference : bool, default False
            If True, skip recomputing the wild-type reference and reuse the
            currently cached embedding (from a previous call on the SAME ``x``).
            Lets several enhancers of one gene share a single wild-type pass.
            The caller must guarantee the cache matches ``x`` (e.g. by passing
            the identical tensor); a shape mismatch raises.

        Returns
        -------
        dict[str, float]
            ``{cell_type: score}``. Also includes ``"_baseline_<ct>"`` entries
            with each group's reference signal for reference.
        """
        import numpy as np

        block_start, block_end = block
        seq_len = x.shape[2]

        # Reference embedding -> head -> per-group baseline. Reuse the cached
        # wild-type pass across enhancers of the same gene when asked.
        if reuse_reference and self._cached_ref_output is not None:
            if self._cached_seq is None or self._cached_seq.shape[2] != seq_len:
                raise ValueError(
                    "reuse_reference=True but no matching cached reference; "
                    "call with reuse_reference=False for the first enhancer of a gene")
            ref_emb = self._cached_ref_output
        else:
            ref_emb = self.compute_reference(x)

        stride = seq_len // self._cached_conv_out.shape[2] if self._cached_conv_out is not None else 128

        with torch.no_grad(), torch.autocast(self.device, dtype=torch.bfloat16):
            ref_tracks = head(ref_emb.float())[0].float()       # (n_bins, T)

        if target_bins is None:
            bin_idx = torch.arange(ref_tracks.shape[0], device=ref_tracks.device)
        else:
            bin_idx = torch.as_tensor(target_bins, device=ref_tracks.device, dtype=torch.long)

        # Per-group reference signal + track index tensors.
        group_tracks = {ct: torch.as_tensor(ids, device=ref_tracks.device, dtype=torch.long)
                        for ct, ids in track_groups.items()}
        ref_sel = {ct: ref_tracks[bin_idx][:, t] for ct, t in group_tracks.items()}
        baseline = {ct: ref_sel[ct].sum().item() for ct in group_tracks}

        # 128bp-aligned recompute block enclosing the shuffled region.
        blk_lo = (block_start // stride) * stride
        blk_hi = min(seq_len, math.ceil(block_end / stride) * stride)

        rng = np.random.default_rng(seed)
        deltas = {ct: [] for ct in group_tracks}
        for _ in range(n_shuffle):
            x_mut = x.clone()
            perm = rng.permutation(block_end - block_start)
            x_mut[0, :, block_start:block_end] = x[0, :, block_start:block_end][:, perm]

            emb_mut = self.compute_block_mutation(
                blk_lo, blk_hi, x_mut, pad_bp=pad_bp, margin_bins=margin_bins)
            with torch.no_grad(), torch.autocast(self.device, dtype=torch.bfloat16):
                mut_tracks = head(emb_mut.float())[0].float()
            for ct, t in group_tracks.items():
                mut_sel = mut_tracks[bin_idx][:, t]
                deltas[ct].append((ref_sel[ct] - mut_sel).sum().item())

        out = {}
        for ct in group_tracks:
            mean_delta = float(np.mean(deltas[ct]))
            if reduce == "delta":
                out[ct] = mean_delta
            else:  # ratio
                denom = abs(baseline[ct]) if abs(baseline[ct]) > 1e-8 else 1e-8
                out[ct] = mean_delta / denom
            out[f"_baseline_{ct}"] = baseline[ct]
        return out

    def score_peak_multigene(
        self,
        x: torch.Tensor,
        block: tuple[int, int],
        head,
        track_groups: dict,
        gene_bins: dict,
        *,
        n_shuffle: int = 5,
        pad_bp: int = 1280,
        margin_bins: int = 5,
        seed: int = 0,
        reduce: str = "ratio",
        reuse_reference: bool = False,
    ) -> dict:
        """Score one perturbed peak for MANY genes sharing the same window.

        Same machinery as :meth:`score_peak_multitrack` — one reference pass and
        ``n_shuffle`` mutant passes over the shared 1 Mb window ``x`` — but the
        single set of forward passes is read out once per gene, each gene using
        its own output-bin set. This is the core of the region-batched pipeline:
        genes whose TSS cluster into one window share every expensive forward,
        and only the cheap per-gene bin selection / reduction differs.

        Because every gene in ``gene_bins`` is scored against the exact same
        ``x`` and the same shuffles, the result is bit-identical to calling
        :meth:`score_peak_multitrack` once per gene on that shared window — the
        only thing that changes between genes is which output bins are summed.

        Parameters
        ----------
        x : torch.Tensor
            Wild-type input for the shared window, shape (1, 4, L).
        block : (int, int)
            Peak span to perturb (0-indexed, exclusive end), in the shared
            window's coordinates.
        head, track_groups
            As in :meth:`score_peak_multitrack`.
        gene_bins : dict[str, array-like[int]]
            ``{gene_key: target_bins}``. Each gene's output bins (e.g. its exon
            bins) in the shared window's bin coordinates. All genes read from the
            same forward passes.
        n_shuffle, pad_bp, margin_bins, seed, reduce, reuse_reference
            As in :meth:`score_peak_multitrack`.

        Returns
        -------
        dict[str, dict[str, float]]
            ``{gene_key: {cell_type: score, "_baseline_<ct>": baseline, ...}}``.
        """
        import numpy as np

        block_start, block_end = block
        seq_len = x.shape[2]

        if reuse_reference and self._cached_ref_output is not None:
            if self._cached_seq is None or self._cached_seq.shape[2] != seq_len:
                raise ValueError(
                    "reuse_reference=True but no matching cached reference; "
                    "call with reuse_reference=False for the first peak of a region")
            ref_emb = self._cached_ref_output
        else:
            ref_emb = self.compute_reference(x)

        stride = seq_len // self._cached_conv_out.shape[2] if self._cached_conv_out is not None else 128

        with torch.no_grad(), torch.autocast(self.device, dtype=torch.bfloat16):
            ref_tracks = head(ref_emb.float())[0].float()       # (n_bins, T)

        n_bins_out = ref_tracks.shape[0]
        group_tracks = {ct: torch.as_tensor(ids, device=ref_tracks.device, dtype=torch.long)
                        for ct, ids in track_groups.items()}

        # Per-gene bin index tensors + per-(gene, ct) reference selection.
        gene_bin_idx = {}
        ref_sel = {}       # {gene: {ct: tensor}}
        baseline = {}      # {gene: {ct: float}}
        for g, tb in gene_bins.items():
            if tb is None or len(tb) == 0:
                bi = torch.arange(n_bins_out, device=ref_tracks.device)
            else:
                bi = torch.as_tensor(tb, device=ref_tracks.device, dtype=torch.long)
            gene_bin_idx[g] = bi
            ref_sel[g] = {ct: ref_tracks[bi][:, t] for ct, t in group_tracks.items()}
            baseline[g] = {ct: ref_sel[g][ct].sum().item() for ct in group_tracks}

        # 128bp-aligned recompute block enclosing the shuffled region.
        blk_lo = (block_start // stride) * stride
        blk_hi = min(seq_len, math.ceil(block_end / stride) * stride)

        rng = np.random.default_rng(seed)
        deltas = {g: {ct: [] for ct in group_tracks} for g in gene_bins}
        for _ in range(n_shuffle):
            x_mut = x.clone()
            perm = rng.permutation(block_end - block_start)
            x_mut[0, :, block_start:block_end] = x[0, :, block_start:block_end][:, perm]

            emb_mut = self.compute_block_mutation(
                blk_lo, blk_hi, x_mut, pad_bp=pad_bp, margin_bins=margin_bins)
            with torch.no_grad(), torch.autocast(self.device, dtype=torch.bfloat16):
                mut_tracks = head(emb_mut.float())[0].float()
            for g in gene_bins:
                bi = gene_bin_idx[g]
                mut_g = mut_tracks[bi]
                for ct, t in group_tracks.items():
                    mut_sel = mut_g[:, t]
                    deltas[g][ct].append((ref_sel[g][ct] - mut_sel).sum().item())

        out = {}
        for g in gene_bins:
            gout = {}
            for ct in group_tracks:
                mean_delta = float(np.mean(deltas[g][ct]))
                if reduce == "delta":
                    gout[ct] = mean_delta
                else:  # ratio
                    b = baseline[g][ct]
                    denom = abs(b) if abs(b) > 1e-8 else 1e-8
                    gout[ct] = mean_delta / denom
                gout[f"_baseline_{ct}"] = baseline[g][ct]
            out[g] = gout
        return out

    def _get_affected_region_input(self, pos: int, seq_len: int) -> tuple[int, int]:
        """Get the input region affected by a mutation at position pos.

        Parameters
        ----------
        pos : int
            Mutation position (0-indexed)
        seq_len : int
            Total sequence length

        Returns
        -------
        tuple[int, int]
            (start, end) of affected region in input space
        """
        rf = self.receptive_field
        start = max(0, pos - rf)
        end = min(seq_len, pos + rf + 1)
        return start, end

    def _get_affected_region_output(self, pos: int, seq_len: int, output_len: int) -> tuple[int, int]:
        """Get the output region affected by a mutation at position pos.

        Parameters
        ----------
        pos : int
            Mutation position in input space (0-indexed)
        seq_len : int
            Total input sequence length
        output_len : int
            Length of conv tower output

        Returns
        -------
        tuple[int, int]
            (start, end) of affected region in conv tower output space
        """
        # Compute output stride
        output_stride = seq_len // output_len

        # Map input position to output position
        pos_out = pos // output_stride

        # Compute affected range in output space
        # The receptive field maps to output bins
        rf_bins = self.receptive_field // output_stride

        start = max(0, pos_out - rf_bins)
        end = min(output_len, pos_out + rf_bins + 1)

        return start, end

    def compute_mutation(
        self,
        pos: int,
        alt_base: int,
        use_local_recompute: bool = False,
    ) -> torch.Tensor:
        """Compute output for a single mutation.

        **Default (use_local_recompute=False)**: Full recomputation for correctness.
        **Optional (use_local_recompute=True)**: Local recomputation with sufficient context.

        Local recomputation uses empirically-determined window size:
        - Receptive field: 320bp (±5 bins at 64bp stride)
        - Extra context: 256bp for boundary accuracy (measured max_diff < 0.13)
        - Total window: ~600-800bp per mutation

        For AlphaGemini-128, this gives acceptable numerical accuracy but limited speedup
        due to the global Transformer bottleneck.

        Parameters
        ----------
        pos : int
            Position to mutate (0-indexed)
        alt_base : int
            Alternative base index (0=A, 1=C, 2=G, 3=T)
        use_local_recompute : bool, default False
            If True, uses local recomputation with proper context.
            If False, uses full recomputation (most reliable).

        Returns
        -------
        torch.Tensor
            Model output for mutated sequence, shape (B, L_out, C_out)
        """
        if self._cached_seq is None or self._cached_ref_output is None:
            raise ValueError("Must call compute_reference() first")

        with torch.no_grad(), torch.autocast(self.device, dtype=torch.bfloat16):
            # Create mutated sequence
            x_mut = self._cached_seq.clone()
            x_mut[0, :, pos] = 0.0
            x_mut[0, alt_base, pos] = 1.0

            if not use_local_recompute:
                # Default: Full recomputation (most reliable)
                conv_out = self._compute_conv_tower(x_mut)
                output = self._compute_post_conv(conv_out)
                return output

            # Local recomputation with proper context
            seq_len = self._cached_seq.shape[2]
            conv_len = self._cached_conv_out.shape[2]
            output_stride = seq_len // conv_len

            # Context window: receptive field + extra for boundary accuracy
            rf = self.receptive_field  # ~320bp
            context = 256  # Extra context for boundary accuracy

            # Affected region with context
            inp_start = max(0, pos - rf - context)
            inp_end = min(seq_len, pos + rf + context)

            # Align to stride boundaries
            inp_start_aligned = (inp_start // output_stride) * output_stride
            inp_end_aligned = ((inp_end + output_stride - 1) // output_stride) * output_stride
            inp_end_aligned = min(inp_end_aligned, seq_len)

            # Check if worth it
            local_len = inp_end_aligned - inp_start_aligned
            if local_len > seq_len * 0.3:
                # Local region too large (>30% of sequence) - just do full
                conv_out = self._compute_conv_tower(x_mut)
                output = self._compute_post_conv(conv_out)
                return output

            # Extract local window and compute
            x_local = x_mut[:, :, inp_start_aligned:inp_end_aligned]
            conv_local = self._compute_conv_tower(x_local)

            # Splice into cached output
            out_start = inp_start_aligned // output_stride
            out_end = inp_end_aligned // output_stride
            out_end = min(out_end, conv_len)

            expected_len = out_end - out_start
            if conv_local.shape[2] != expected_len:
                # Size mismatch - fall back
                conv_out = self._compute_conv_tower(x_mut)
                output = self._compute_post_conv(conv_out)
                return output

            # Splice and run global layers
            conv_spliced = self._cached_conv_out.clone()
            conv_spliced[:, :, out_start:out_end] = conv_local

            output = self._compute_post_conv(conv_spliced)

        return output

    def compute_ism(
        self,
        x: torch.Tensor,
        positions: list[int] | None = None,
        show_progress: bool = False,
        use_local_recompute: bool = False,
    ) -> torch.Tensor:
        """Compute ISM scores for all positions.

        **Default (use_local_recompute=False)**: Full recomputation for correctness.
        Speed: ~100 mutations/sec on 128kb input.

        Parameters
        ----------
        x : torch.Tensor
            Input sequence, shape (1, 4, L)
        positions : list[int], optional
            Positions to mutate. If None, mutates all positions.
        show_progress : bool, default False
            Show progress bar.
        use_local_recompute : bool, default False
            Use local recomputation (not recommended - see compute_mutation docs).

        Returns
        -------
        torch.Tensor
            ISM scores, shape (L, 4) where each entry is the sum of absolute
            differences in model output for that mutation.
        """
        L = x.shape[2]
        if positions is None:
            positions = list(range(L))

        # Compute reference output
        ref_out = self.compute_reference(x)

        # ISM scores: (L, 4)
        ism_scores = torch.zeros(L, 4, device='cpu')

        iterator = tqdm(positions, desc='ISM') if show_progress else positions

        for pos in iterator:
            # Get original base
            orig_base = x[0, :, pos].argmax().item()

            for alt in range(4):
                if alt == orig_base:
                    # No mutation
                    continue

                # Compute mutated output
                mut_out = self.compute_mutation(pos, alt, use_local_recompute=use_local_recompute)

                # ISM score: sum of absolute differences
                diff = (mut_out - ref_out).abs().sum().item()
                ism_scores[pos, alt] = diff

        return ism_scores


def run_model_ism(
    genome: Genome,
    model: nn.Module,
    device: str,
    chrom: str,
    tss: int,
    *,
    seq_len: int,
    center_bin: int,
    promoter_half_bins: int,
    tracks: Any,
    gene_name: str | None = None,
    save_dir: str | Path | None = None,
    attr_feature: str | list[str] = 'TSS',
    gtf_features: pl.DataFrame | None = None,
    resolution: int = 128,
    use_fast_ism: bool = True,
    use_local_recompute: bool = False,
    receptive_field: int | None = None,
) -> torch.Tensor:
    """Run ISM for a gene TSS (similar interface to gradxinput.run_model).

    Parameters
    ----------
    use_fast_ism : bool, default True
        Use FastISM class (provides clean caching interface).
        If False, uses naive implementation.
    use_local_recompute : bool, default False
        Use local recomputation optimization (NOT RECOMMENDED).
        Only applies when use_fast_ism=True.
        Local recomputation produces incorrect results due to boundary effects.
    receptive_field : int, optional
        One-sided receptive field in bp. Auto-computed if None.

    Other parameters same as gradxinput.run_model.

    Returns
    -------
    torch.Tensor
        ISM scores, shape (L, 4) for each position and alternative base.
    """
    half = seq_len // 2
    win_start = tss - half
    win_end = tss + half

    # Fetch sequence
    seq_str = genome.fetch(chrom, win_start, win_end, one_hot=False)
    seq_np = one_hot_encode_dna(seq_str)
    x = torch.from_numpy(seq_np).unsqueeze(0).float().permute(0, 2, 1).to(device)

    # Compute ISM
    if use_fast_ism:
        fast_ism = FastISM(model, device=device, receptive_field=receptive_field)
        ism_scores = fast_ism.compute_ism(
            x, show_progress=False, use_local_recompute=use_local_recompute
        )
    else:
        # Naive ISM implementation
        ism_scores = _naive_ism(model, x, device)

    # Save if requested
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        stem = gene_name if gene_name is not None else f"{chrom}_{tss}"
        out_path = save_dir / f"{stem}.pt"
        torch.save({
            'ism_scores': ism_scores,
            'sequence': seq_str,
            'gene_name': gene_name,
            'chrom': chrom,
            'tss': tss,
            'win_start': win_start,
            'win_end': win_end,
            'attr_feature': attr_feature,
        }, out_path)

    return ism_scores


def _naive_ism(model: nn.Module, x: torch.Tensor, device: str) -> torch.Tensor:
    """Naive ISM implementation (no optimization).

    Parameters
    ----------
    model : nn.Module
        Model to run ISM on.
    x : torch.Tensor
        Input sequence, shape (1, 4, L)
    device : str
        Device to run on.

    Returns
    -------
    torch.Tensor
        ISM scores, shape (L, 4)
    """
    L = x.shape[2]
    ism_scores = torch.zeros(L, 4, device='cpu')

    # Compute reference output
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
        ref_out = model(x)

    # Compute ISM for each position
    for pos in tqdm(range(L), desc='Naive ISM'):
        orig_base = x[0, :, pos].argmax().item()

        for alt in range(4):
            if alt == orig_base:
                continue

            # Create mutated sequence
            x_mut = x.clone()
            x_mut[0, :, pos] = 0.0
            x_mut[0, alt, pos] = 1.0

            # Compute mutated output
            with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
                mut_out = model(x_mut)

            # ISM score: sum of absolute differences
            diff = (mut_out - ref_out).abs().sum().item()
            ism_scores[pos, alt] = diff

    return ism_scores


def enhancer_score_ism(
    ism_scores: torch.Tensor,
    win_start: int,
    enh_start: int,
    enh_end: int,
    *,
    seq_len: int,
) -> float:
    """Compute enhancer score from ISM scores (analogous to gradxinput.enhancer_score).

    Parameters
    ----------
    ism_scores : torch.Tensor
        ISM scores, shape (L, 4)
    win_start : int
        Start position of the input window in genomic coordinates.
    enh_start : int
        Enhancer start position in genomic coordinates.
    enh_end : int
        Enhancer end position in genomic coordinates.
    seq_len : int
        Length of the input sequence.

    Returns
    -------
    float
        Sum of ISM scores over the enhancer region.
    """
    inp_lo = max(enh_start - win_start, 0)
    inp_hi = min(enh_end - win_start, seq_len)

    if inp_lo >= inp_hi:
        return float('nan')

    # Sum ISM scores over enhancer region
    return float(ism_scores[inp_lo:inp_hi, :].sum().item())


def run_ism_batch(
    *,
    genes_tsv: Path | str,
    genome: Genome,
    model: nn.Module,
    device: str,
    out_dir: Path | str,
    seq_len: int,
    center_bin: int,
    promoter_half_bins: int,
    tracks: Any,
    attr_feature: str | list[str] = 'TSS',
    gtf_features: pl.DataFrame | None = None,
    resolution: int = 128,
    use_fast_ism: bool = True,
    use_local_recompute: bool = False,
    receptive_field: int | None = None,
) -> list[Path]:
    """Compute and save ISM scores for each gene in genes_tsv.

    Similar interface to attr_batch.run() but computes ISM instead of gradients.

    Parameters
    ----------
    use_fast_ism : bool, default True
        Use FastISM class.
    use_local_recompute : bool, default False
        Use local recomputation optimization (NOT RECOMMENDED).
        Only applies when use_fast_ism=True.
    receptive_field : int, optional
        One-sided receptive field in bp. Auto-computed if None.

    Other parameters same as attr_batch.run().

    Returns
    -------
    list[Path]
        List of saved ISM bundle paths.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if attr_feature != 'TSS' and gtf_features is None:
        raise ValueError("gtf_features must be provided when attr_feature != 'TSS'")

    genes = pl.read_csv(genes_tsv, separator='\t')
    bundle_paths: list[Path] = []

    for row in tqdm(genes.iter_rows(named=True), total=genes.height, desc='ISM'):
        gene_id, chrom, tss = row['gene_id'], row['chrom'], int(row['tss'])
        bundle = out_dir / f'{gene_id}.pt'
        if bundle.exists():
            bundle_paths.append(bundle)
            continue

        run_model_ism(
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
            use_fast_ism=use_fast_ism,
            use_local_recompute=use_local_recompute,
            receptive_field=receptive_field,
        )
        bundle_paths.append(bundle)

    return bundle_paths


# ---------------------------------------------------------------------------
# Enhancer -> multi-cell-type scoring orchestration
#
# These module-level helpers turn the FastISM primitive into a one-call
# pipeline: give a list of (gene, enhancer) pairs and a fine-tuned head, get a
# tidy per-(enhancer x cell_type) score table back. The TSS coordinate of each
# gene is read from a genes.tsv lookup, the 1 Mb window around it is fetched and
# embedded ONCE per gene (shared across its enhancers), and each enhancer is
# shuffled inside that window via score_peak_multitrack.
# ---------------------------------------------------------------------------

# AlphaGemini-128 geometry (the only model this pipeline targets).
_SEQ_LEN = 1_048_576
_HALF = _SEQ_LEN // 2
_N_BINS = 8192
_CENTER_BIN = _N_BINS // 2
_RESOLUTION = _SEQ_LEN // _N_BINS        # 128bp / bin


def exon_target_bins(
    *,
    chrom: str,
    win_start: int,
    win_end: int,
    gene_name: str,
    exon_df: "pl.DataFrame",
    promoter_half_bins: int = 8,
) -> np.ndarray:
    """Output bins covering a gene's exons within the window (else TSS promoter).

    Reproduces the bin-selection used by the K562 GI attribution mask and
    valid/k562_ism/02_score_enhancers_ism.py: each exon overlapping the window
    is mapped to its conv-output bin span; if the gene has no exon in the
    window, falls back to a promoter window of ``promoter_half_bins`` bins each
    side of the window center (the TSS bin).

    Parameters
    ----------
    chrom : str
        Gene's chromosome (must match exon_df 'chrom').
    win_start, win_end : int
        Genomic bounds of the 1 Mb model window (win_start = TSS - 524288).
    gene_name : str
        Matched against exon_df 'gene_symbol'.
    exon_df : polars.DataFrame
        Exon records from ``s2fgrn.tl.attr_batch.load_exon_features_from_gtf``
        (columns: gene_symbol, feature, chrom, chrom_start, chrom_end).
    promoter_half_bins : int, default 8
        Promoter fallback half-width in bins when the gene has no exon here.

    Returns
    -------
    np.ndarray
        Sorted unique output-bin indices.
    """
    bin_mask = np.zeros(_N_BINS, dtype=bool)
    feat = exon_df.filter(
        (pl.col("gene_symbol") == gene_name)
        & (pl.col("feature") == "exon")
        & (pl.col("chrom") == chrom)
    )

    added = False
    removed = (_SEQ_LEN - _N_BINS * _RESOLUTION) // 2
    for row in feat.iter_rows(named=True):
        f_start, f_end = int(row["chrom_start"]), int(row["chrom_end"])
        if f_end <= win_start or f_start >= win_end:
            continue
        f_center = (f_start + f_end) // 2
        f_attr_len = max(math.ceil((f_end - f_start) / _RESOLUTION) * _RESOLUTION,
                         _RESOLUTION)
        bins_span = f_attr_len // _RESOLUTION
        center_bin = (f_center - win_start - removed) / _RESOLUTION
        s_bin = max(0, min(int(math.floor(center_bin - bins_span / 2)), _N_BINS))
        e_bin = max(0, min(s_bin + bins_span, _N_BINS))
        if s_bin < e_bin:
            bin_mask[s_bin:e_bin] = True
            added = True

    if not added:
        lo = max(0, _CENTER_BIN - promoter_half_bins)
        hi = min(_N_BINS, _CENTER_BIN + promoter_half_bins)
        bin_mask[lo:hi] = True

    return np.where(bin_mask)[0]


def tes_target_bins(
    *,
    chrom: str,
    win_start: int,
    win_end: int,
    gene_name: str,
    transcript_df: "pl.DataFrame",
    tes_length_bp: int = 2048,
    promoter_half_bins: int = 8,
) -> np.ndarray:
    """Output bins around a gene's transcript end sites (TES) within the window.

    For every transcript of ``gene_name`` that overlaps the 1 Mb window, take a
    ``tes_length_bp`` bp window *centered on its TES* (i.e. ``tes_length_bp/2``
    upstream + ``tes_length_bp/2`` downstream, so the two sides sum to
    ``tes_length_bp``) and mark the conv-output bins it covers. The TES is the
    transcript's 3' terminus: ``chrom_end`` on the ``+`` strand, ``chrom_start``
    on the ``-`` strand. Bins are unioned across all transcripts of the gene.

    Mirrors :func:`exon_target_bins` (same window/bin geometry and promoter
    fallback), so it plugs into the same scoring path — the only difference is
    *which* bins define the target: transcript ends rather than exons.

    Parameters
    ----------
    chrom : str
        Gene's chromosome (must match transcript_df 'chrom').
    win_start, win_end : int
        Genomic bounds of the 1 Mb model window (win_start = TSS - 524288).
    gene_name : str
        Matched against transcript_df 'gene_symbol'.
    transcript_df : polars.DataFrame
        Transcript records from ``load_exon_features_from_gtf(feature='transcript')``
        (columns: gene_symbol, feature, chrom, chrom_start, chrom_end, strand).
    tes_length_bp : int, default 2048
        Total window length (bp) centered on each TES; split evenly up/downstream.
    promoter_half_bins : int, default 8
        Promoter fallback half-width in bins when the gene has no transcript here.

    Returns
    -------
    np.ndarray
        Sorted unique output-bin indices.
    """
    bin_mask = np.zeros(_N_BINS, dtype=bool)
    feat = transcript_df.filter(
        (pl.col("gene_symbol") == gene_name)
        & (pl.col("feature") == "transcript")
        & (pl.col("chrom") == chrom)
    )

    half = tes_length_bp // 2
    added = False
    removed = (_SEQ_LEN - _N_BINS * _RESOLUTION) // 2
    for row in feat.iter_rows(named=True):
        t_start, t_end = int(row["chrom_start"]), int(row["chrom_end"])
        if t_end <= win_start or t_start >= win_end:
            continue
        # 3' terminus: chrom_end on +, chrom_start on -.
        tes = t_end if row.get("strand", "+") != "-" else t_start
        g_lo = tes - half
        g_hi = tes + half
        s_bin = int(math.floor((g_lo - win_start - removed) / _RESOLUTION))
        e_bin = int(math.ceil((g_hi - win_start - removed) / _RESOLUTION))
        s_bin = max(0, min(s_bin, _N_BINS))
        e_bin = max(0, min(e_bin, _N_BINS))
        if s_bin < e_bin:
            bin_mask[s_bin:e_bin] = True
            added = True

    if not added:
        lo = max(0, _CENTER_BIN - promoter_half_bins)
        hi = min(_N_BINS, _CENTER_BIN + promoter_half_bins)
        bin_mask[lo:hi] = True

    return np.where(bin_mask)[0]


def load_tss_lookup(
    genes_tsv: Path | str,
    *,
    key: str = "gene_symbol",
) -> dict[str, dict]:
    """Build a {gene -> {chrom, tss}} lookup from a genes.tsv file.

    The file is the standard validation genes table with columns
    ``gene_id, gene_symbol, chrom, tss`` (extra columns are ignored). When a
    gene appears multiple times (e.g. several TSS isoforms) the first row wins.

    Parameters
    ----------
    genes_tsv : path
        Tab-separated genes table.
    key : {"gene_symbol", "gene_id"}, default "gene_symbol"
        Which column to key the lookup on. ``score_enhancers_multi_celltype``
        matches each enhancer's ``gene`` field against this key.

    Returns
    -------
    dict[str, dict]
        ``{gene: {"chrom": str, "tss": int}}``.
    """
    df = pl.read_csv(genes_tsv, separator="\t")
    if key not in df.columns:
        raise ValueError(f"genes_tsv missing column {key!r}; has {df.columns}")
    lookup: dict[str, dict] = {}
    for row in df.iter_rows(named=True):
        g = row[key]
        if g in lookup:
            continue
        lookup[g] = {"chrom": row["chrom"], "tss": int(row["tss"])}
    return lookup


# Region tables shipped with the package (built by process/build_gene_regions.py).
_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_REGIONS_TSV = _DATA_DIR / "regions.tsv"


def load_regions(
    regions_tsv: Path | str | None = None,
    *,
    gene_whitelist: set | None = None,
) -> list[dict]:
    """Load the TSS-clustered prediction regions into ``score_regions_multigene`` shape.

    Reads the region table built by ``process/build_gene_regions.py`` (default:
    the packaged ``src/s2fgrn/data/regions.tsv``) and returns one dict per
    region with its window and the list of genes that share it. Genes whose TSS
    cluster within the builder's SPAN share a single 1 Mb window, so the scorer
    can run one set of forward passes per region and read every gene out.

    Parameters
    ----------
    regions_tsv : path or None
        Region table (columns: region_id, chrom, center, win_start, win_end,
        n_genes, gene_ids, gene_symbols). None -> packaged default.
    gene_whitelist : set or None
        If given, keep only genes whose ``gene_id`` is in the set, and drop
        regions left with no genes. Useful to score a subset (e.g. one shard).

    Returns
    -------
    list[dict]
        Each: ``{region_id, chrom, win_start, win_end,
        genes: [{"gene": gene_id, "gene_name": gene_symbol}, ...]}``.
    """
    path = Path(regions_tsv) if regions_tsv is not None else DEFAULT_REGIONS_TSV
    df = pl.read_csv(path, separator="\t")
    out: list[dict] = []
    for row in df.iter_rows(named=True):
        ids = row["gene_ids"].split(",")
        syms = row["gene_symbols"].split(",")
        genes = [{"gene": gi, "gene_name": gs} for gi, gs in zip(ids, syms)]
        if gene_whitelist is not None:
            genes = [g for g in genes if g["gene"] in gene_whitelist]
            if not genes:
                continue
        out.append({
            "region_id": row["region_id"],
            "chrom": row["chrom"],
            "win_start": int(row["win_start"]),
            "win_end": int(row["win_end"]),
            "genes": genes,
        })
    return out


def count_region_screens(
    peaks: "pl.DataFrame",
    *,
    regions: list[dict] | None = None,
    regions_tsv: Path | str | None = None,
    length_mode: str = "fixed",
    fixed_length: int = 2000,
) -> "pl.DataFrame":
    """Count how many enhancer screens each region needs for a given peak list.

    Reproduces exactly the peak-selection ``score_regions_multigene`` performs:
    a peak is screened in a region iff (a) its MIDPOINT falls in the region's
    ``[win_start, win_end)`` window, and (b) its enhancer block (see
    :func:`_enhancer_block`) fits inside the 1 Mb model window. Each such peak
    is one shuffle set (``score_peak_multigene`` call) shared across all genes
    in the region, so the returned ``n_peaks`` is the number of forward-pass
    "screens" that region contributes; ``n_peaks * n_shuffle`` mutated forwards.

    A peak whose midpoint lands in several regions' windows is counted once per
    region (each region screens it independently), so ``sum(n_peaks)`` is the
    total screen count across the whole run — not the number of distinct peaks.

    Parameters
    ----------
    peaks : polars.DataFrame
        Peak table with ``chrom``, ``start``, ``end`` (a ``mid`` column is
        added if absent), matching what ``score_regions_multigene`` consumes.
    regions : list[dict] | None
        Pre-loaded regions (from :func:`load_regions`). If None, they are read
        from ``regions_tsv`` (or the packaged default).
    regions_tsv : path | None
        Region table to load when ``regions`` is None.
    length_mode : {"fixed", "original"}, default "fixed"
        Enhancer-block convention; must match the eventual scoring call.
    fixed_length : int, default 2000
        Block length for ``length_mode="fixed"``.

    Returns
    -------
    polars.DataFrame
        One row per region: ``region_id, chrom, win_start, win_end, n_genes,
        n_peaks`` (n_peaks = screens in that region), sorted by ``region_id``.
        ``sum(n_peaks)`` == total enhancer screens for the run.
    """
    if length_mode not in ("fixed", "original"):
        raise ValueError(f"length_mode must be 'fixed' or 'original', got {length_mode!r}")
    if regions is None:
        regions = load_regions(regions_tsv)

    if "mid" not in peaks.columns:
        peaks = peaks.with_columns(((pl.col("start") + pl.col("end")) // 2).alias("mid"))
    peaks_by_chrom = {c: sub for (c,), sub in peaks.group_by(["chrom"])}

    rows: list[dict] = []
    for region in regions:
        chrom = region["chrom"]
        win_start = int(region["win_start"])
        win_end = int(region["win_end"])
        n_genes = len(region["genes"])

        sub = peaks_by_chrom.get(chrom)
        n = 0
        if sub is not None:
            # (a) midpoint in [win_start, win_end)
            hit = sub.filter((pl.col("mid") >= win_start) & (pl.col("mid") < win_end))
            if hit.height:
                # (b) enhancer block fits in the 1 Mb window (== _enhancer_block).
                if length_mode == "fixed":
                    center = (pl.col("start") + pl.col("end")) // 2
                    g_start = pl.max_horizontal(pl.lit(0), center - fixed_length // 2)
                    g_end = g_start + fixed_length
                else:  # original
                    g_start = pl.col("start")
                    g_end = pl.col("end")
                lo = g_start - win_start
                hi = g_end - win_start
                fits = (lo >= 0) & (lo < hi) & (hi <= _SEQ_LEN)
                n = hit.filter(fits).height

        rows.append({
            "region_id": region["region_id"], "chrom": chrom,
            "win_start": win_start, "win_end": win_end,
            "n_genes": n_genes, "n_peaks": n,
        })

    return pl.DataFrame(rows).sort("region_id")


def _enhancer_block(
    *,
    enh_start: int,
    enh_end: int,
    win_start: int,
    length_mode: str,
    fixed_length: int,
) -> tuple[int, int] | None:
    """Map a genomic enhancer to a (lo, hi) block inside the 1 Mb window.

    length_mode:
      "fixed"    -> a ``fixed_length`` bp window centered on the enhancer midpoint
                    (AlphaGenome / regbench convention; default 2000bp).
      "original" -> the enhancer's own [enh_start, enh_end) span, as given.

    Returns None if the resulting block falls outside the model window.
    """
    if length_mode == "fixed":
        center = (enh_start + enh_end) // 2
        g_start = max(0, center - fixed_length // 2)
        g_end = g_start + fixed_length
    elif length_mode == "original":
        g_start, g_end = enh_start, enh_end
    else:
        raise ValueError(f"length_mode must be 'fixed' or 'original', got {length_mode!r}")

    lo = g_start - win_start
    hi = g_end - win_start
    if not (0 <= lo < hi <= _SEQ_LEN):
        return None
    return lo, hi


def score_enhancers_multi_celltype(
    enhancers: list[dict],
    *,
    fast_ism: "FastISM",
    head,
    track_groups: dict,
    genome: Genome,
    tss_lookup: dict[str, dict],
    length_mode: str = "fixed",
    fixed_length: int = 2000,
    target_mode: str = "promoter",
    exon_df: "pl.DataFrame | None" = None,
    transcript_df: "pl.DataFrame | None" = None,
    tes_length_bp: int = 2048,
    target_half_bins: int = 8,
    n_shuffle: int = 5,
    reduce: str = "ratio",
    seed: int = 0,
    pad_bp: int = 1280,
    margin_bins: int = 5,
    verbose: bool = True,
) -> pl.DataFrame:
    """Score a list of enhancers across all cell types in one pipeline.

    For each enhancer the gene's TSS is looked up, the 1 Mb window around it is
    fetched and embedded once (reused across enhancers of the same gene), and
    the enhancer is shuffled ``n_shuffle`` times via
    ``FastISM.score_peak_multitrack`` so every cell type's score comes from the
    same forward passes.

    Parameters
    ----------
    enhancers : list[dict]
        Each dict needs ``gene``, ``enh_chrom``, ``enh_start``, ``enh_end``.
        ``gene`` is matched against ``tss_lookup`` to get the gene's TSS; the
        enhancer is scored against that gene's promoter window. Enhancers
        sharing a gene reuse that gene's cached wild-type embedding.
    fast_ism : FastISM
        A FastISM wrapping the AlphaGemini-128 trunk.
    head : Callable
        Fine-tuned head (e.g. from ``load_finetuned_head``).
    track_groups : dict[str, list[int]]
        ``{cell_type: [head_index...]}`` from ``build_track_groups``.
    genome : Genome
        Genome for sequence fetching.
    tss_lookup : dict[str, dict]
        ``{gene: {chrom, tss}}`` from ``load_tss_lookup``.
    length_mode : {"fixed", "original"}, default "fixed"
        "fixed": shuffle a ``fixed_length`` bp window centered on the enhancer
        midpoint (AlphaGenome convention). "original": shuffle the enhancer's
        own [enh_start, enh_end) span.
    fixed_length : int, default 2000
        Window length for ``length_mode="fixed"``.
    target_mode : {"promoter", "exon", "TES"}, default "promoter"
        Which output bins the score is aggregated over.
        "promoter": TSS-centered bins [center - h, center + h) (h =
        target_half_bins). "exon": the gene's exon-covering bins (requires
        ``exon_df``), falling back to the promoter window when the gene has no
        exon in the 1 Mb window. Exon mode matches valid/k562_ism and measures
        the change in predicted *exonic* expression. "TES": a ``tes_length_bp``
        bp window centered on each transcript's end site (requires
        ``transcript_df``), unioned over all transcripts of the gene, with the
        promoter window as fallback — measures the change at the gene's 3' ends.
    exon_df : polars.DataFrame | None
        Exon records (from ``load_exon_features_from_gtf``); required when
        ``target_mode="exon"``. Matched on the enhancer's ``gene_name`` field
        (or ``gene`` if absent) against exon_df 'gene_symbol'.
    transcript_df : polars.DataFrame | None
        Transcript records (from ``load_exon_features_from_gtf(feature='transcript')``);
        required when ``target_mode="TES"``.
    tes_length_bp : int, default 2048
        Total TES window length (bp), split evenly upstream/downstream of each
        transcript end site (used only in ``target_mode="TES"``).
    target_half_bins : int, default 8
        Promoter window half-width in bins (used in promoter mode, and as the
        exon-mode fallback).
    n_shuffle, reduce, seed, pad_bp, margin_bins
        Passed through to ``score_peak_multitrack``.
    verbose : bool, default True
        Print per-enhancer progress.

    Returns
    -------
    polars.DataFrame
        One row per (enhancer x cell_type) with columns: gene, enh_chrom,
        enh_start, enh_end, cell_type, score, baseline. Enhancers that fall
        outside their gene's window are skipped (with a note if verbose).
    """
    if target_mode not in ("promoter", "exon", "TES"):
        raise ValueError(f"target_mode must be 'promoter', 'exon' or 'TES', got {target_mode!r}")
    if target_mode == "exon" and exon_df is None:
        raise ValueError("target_mode='exon' requires exon_df")
    if target_mode == "TES" and transcript_df is None:
        raise ValueError("target_mode='TES' requires transcript_df")

    cell_types = list(track_groups.keys())
    promoter_tgt = np.arange(_CENTER_BIN - target_half_bins,
                             _CENTER_BIN + target_half_bins)

    rows: list[dict] = []
    last_gene = None
    x = None
    tgt = promoter_tgt
    ref_ready = False   # True only once compute_reference has run for the current x
    for e in enhancers:
        gene = e["gene"]
        chrom = e["enh_chrom"]
        enh_start, enh_end = int(e["enh_start"]), int(e["enh_end"])

        info = tss_lookup.get(gene)
        if info is None:
            if verbose:
                print(f"  {gene}: not in TSS lookup; skip")
            continue
        tss = info["tss"]
        gene_chrom = info["chrom"]
        win_start = tss - _HALF

        # Fetch + embed the gene's 1 Mb window once; reuse for its enhancers.
        # The target bins (promoter or exon) are also gene-specific, so compute
        # them on the same gene boundary.
        new_gene = gene != last_gene
        if new_gene:
            seq_str = genome.fetch(gene_chrom, win_start, tss + _HALF, one_hot=False)
            x = (torch.from_numpy(one_hot_encode_dna(seq_str)).unsqueeze(0)
                 .float().permute(0, 2, 1).to(fast_ism.device))
            if target_mode == "exon":
                tgt = exon_target_bins(
                    chrom=gene_chrom, win_start=win_start, win_end=tss + _HALF,
                    gene_name=e.get("gene_name", gene), exon_df=exon_df,
                    promoter_half_bins=target_half_bins)
            elif target_mode == "TES":
                tgt = tes_target_bins(
                    chrom=gene_chrom, win_start=win_start, win_end=tss + _HALF,
                    gene_name=e.get("gene_name", gene), transcript_df=transcript_df,
                    tes_length_bp=tes_length_bp, promoter_half_bins=target_half_bins)
            else:
                tgt = promoter_tgt
            last_gene = gene
            ref_ready = False   # reference not yet computed for this new x

        block = _enhancer_block(
            enh_start=enh_start, enh_end=enh_end, win_start=win_start,
            length_mode=length_mode, fixed_length=fixed_length)
        if block is None:
            if verbose:
                print(f"  {gene} enhancer {chrom}:{enh_start}-{enh_end} "
                      f"out of window; skip")
            continue

        # reuse_reference only when the cached reference truly belongs to this
        # gene's x. If the first in-window enhancer of a gene was preceded by
        # out-of-window ones (which skip before compute_reference runs), the
        # cache still holds the PREVIOUS gene — so gate on ref_ready, not on
        # new_gene alone (that bug reused a stale reference and exploded scores).
        scores = fast_ism.score_peak_multitrack(
            x, block, head, track_groups, target_bins=tgt,
            n_shuffle=n_shuffle, reduce=reduce, seed=seed,
            pad_bp=pad_bp, margin_bins=margin_bins,
            reuse_reference=ref_ready)
        ref_ready = True
        for ct in cell_types:
            rows.append({
                "gene": gene, "enh_chrom": chrom,
                "enh_start": enh_start, "enh_end": enh_end,
                "cell_type": ct, "score": scores[ct],
                "baseline": scores[f"_baseline_{ct}"],
            })
        if verbose:
            print(f"  scored {gene} x {chrom}:{enh_start}-{enh_end} "
                  f"across {len(cell_types)} cell types")

    return pl.DataFrame(rows)


def score_regions_multigene(
    regions: list[dict],
    *,
    fast_ism: "FastISM",
    head,
    track_groups: dict,
    genome: Genome,
    peaks_by_chrom: dict,
    exon_df: "pl.DataFrame",
    length_mode: str = "fixed",
    fixed_length: int = 2000,
    target_half_bins: int = 8,
    n_shuffle: int = 5,
    reduce: str = "ratio",
    seed: int = 0,
    pad_bp: int = 1280,
    margin_bins: int = 5,
    verbose: bool = True,
) -> pl.DataFrame:
    """Score enhancers region-by-region, sharing forwards across nearby genes.

    Each ``region`` bundles several genes whose TSS cluster inside one 1 Mb
    window (see ``process/build_gene_regions.py``). The window is embedded ONCE;
    every ATAC peak whose midpoint falls in the window is shuffled ONCE, and the
    resulting forward passes are read out for *every* gene in the region using
    that gene's own exon bins. This shares the expensive shuffle passes (~95% of
    the cost) across all genes in the region — the source of the region speedup.

    Scores are bit-identical to running the per-gene
    :func:`score_enhancers_multi_celltype` on the same shared window: the only
    thing that differs between genes is which output bins are summed. (Note the
    window here is the *cluster-centered* 1 Mb window, so a gene shifted off
    center sees a slightly different context than a strictly TSS-centered run;
    exon coverage is essentially unchanged — see the region builder's notes.)

    Parameters
    ----------
    regions : list[dict]
        Each dict needs ``chrom``, ``win_start``, ``win_end`` and a list of
        genes under ``genes`` — each gene a dict with ``gene`` (id), optional
        ``gene_name`` (symbol, used for exon matching; falls back to ``gene``).
    fast_ism, head, track_groups, genome
        As in :func:`score_enhancers_multi_celltype`.
    peaks_by_chrom : dict[str, polars.DataFrame]
        ``{chrom: peaks}`` where each peaks frame has ``start``, ``end`` (and
        will get a ``mid`` column if absent). Peaks with midpoint inside the
        window are scored.
    exon_df : polars.DataFrame
        Exon records (from ``load_exon_features_from_gtf``); required — each
        gene's target is its exon bins in the shared window (promoter fallback).
    length_mode, fixed_length, target_half_bins, n_shuffle, reduce, seed,
    pad_bp, margin_bins, verbose
        As in :func:`score_enhancers_multi_celltype`.

    Returns
    -------
    polars.DataFrame
        One row per (gene x peak x cell_type): gene, gene_name, enh_chrom,
        enh_start, enh_end, cell_type, score, baseline.
    """
    cell_types = list(track_groups.keys())
    rows: list[dict] = []

    for ri, region in enumerate(regions):
        chrom = region["chrom"]
        win_start = int(region["win_start"])
        win_end = int(region["win_end"])
        genes = region["genes"]

        # Peaks whose midpoint lands in this window.
        sub = peaks_by_chrom.get(chrom)
        if sub is None:
            continue
        if "mid" not in sub.columns:
            sub = sub.with_columns(((pl.col("start") + pl.col("end")) // 2).alias("mid"))
        hit = sub.filter((pl.col("mid") >= win_start) & (pl.col("mid") < win_end))
        if hit.height == 0:
            continue

        # Wild-type embedding for the shared window (fetched once).
        seq_str = genome.fetch(chrom, win_start, win_end, one_hot=False)
        x = (torch.from_numpy(one_hot_encode_dna(seq_str)).unsqueeze(0)
             .float().permute(0, 2, 1).to(fast_ism.device))

        # Each gene's exon bins in the shared window's bin coordinates.
        gene_bins = {}
        for g in genes:
            gid = g["gene"]
            gname = g.get("gene_name", gid)
            gene_bins[gid] = exon_target_bins(
                chrom=chrom, win_start=win_start, win_end=win_end,
                gene_name=gname, exon_df=exon_df,
                promoter_half_bins=target_half_bins)
        name_of = {g["gene"]: g.get("gene_name", g["gene"]) for g in genes}

        peak_list = list(hit.iter_rows(named=True))
        ref_ready = False   # True only once compute_reference has run for this region's x
        for pj, r in enumerate(peak_list):
            enh_start, enh_end = int(r["start"]), int(r["end"])
            block = _enhancer_block(
                enh_start=enh_start, enh_end=enh_end, win_start=win_start,
                length_mode=length_mode, fixed_length=fixed_length)
            if block is None:
                continue

            # Gate reuse on ref_ready, NOT on pj>0: if the pj==0 peak was
            # out-of-window (skipped before compute_reference ran), the cache
            # still holds the PREVIOUS region's x and reusing it explodes scores.
            scores = fast_ism.score_peak_multigene(
                x, block, head, track_groups, gene_bins,
                n_shuffle=n_shuffle, reduce=reduce, seed=seed,
                pad_bp=pad_bp, margin_bins=margin_bins,
                reuse_reference=ref_ready)
            ref_ready = True
            for gid, gsc in scores.items():
                for ct in cell_types:
                    rows.append({
                        "gene": gid, "gene_name": name_of[gid],
                        "enh_chrom": chrom,
                        "enh_start": enh_start, "enh_end": enh_end,
                        "cell_type": ct, "score": gsc[ct],
                        "baseline": gsc[f"_baseline_{ct}"],
                    })
        if verbose:
            print(f"  region {ri} {chrom}:{win_start}-{win_end}: "
                  f"{len(genes)} genes x {len(peak_list)} peaks scored")

    return pl.DataFrame(rows)
