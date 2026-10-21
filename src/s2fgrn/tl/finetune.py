#!/usr/bin/env python3
"""AlphaGemini-128 fine-tuning wrapper for regbench.

This module provides a thin adapter that wraps s2fgrn's AlphaGemini-128 model for
use with regbench's FineTuner framework. The wrapper handles:
  - Loading AlphaGemini-128 pretrained weights
  - Extracting embeddings (1920-dim per 128bp bin)
  - Optional chunked inference for long sequences
  - Integration with regbench's training pipeline

Usage
-----
    from s2fgrn.tl.finetune import create_alphagemini_finetuner
    from regbench.tasks.enhancer import EnhancerBenchmarker, EnhancerBenchmarkerConfig

    # Create fine-tuner
    finetuner = create_alphagemini_finetuner(
        out_dim=1,              # number of output tracks
        finetune_method=None,   # None | "all" | "lora"
        num_chunks=None,        # optional chunking for memory efficiency
    )

    # Use with regbench benchmarker
    config = EnhancerBenchmarkerConfig(
        model_input_length=524288,
        model_output_length=4096,
        model_output_resolution=128,
    )
    benchmarker = EnhancerBenchmarker(work_dir, assembly, train_targets, config)
    results = benchmarker.bench(finetuner, bench_data)
"""
import json
import logging
import sys
import torch
import torch.nn as nn
from pathlib import Path
from typing import Literal, TYPE_CHECKING
from regbench.finetune import FineTuner
from s2fgrn.model.alphagemini_128 import AlphaGemini, AlphaGeminiTrunk


class AlphaGeminiBackbone(nn.Module):
    """Wrapper around AlphaGemini-128 for regbench compatibility.

    This module adapts s2fgrn's AlphaGemini model to regbench's expected interface:
      - forward(x) where x is one-hot encoded DNA (B, 4, L)
      - returns embeddings (B, L//128, 1920) in regbench format

    Parameters
    ----------
    model_path : str | Path
        Path to AlphaGemini-128 pretrained weights (.pt file).
    num_chunks : int, optional
        Number of chunks for memory-efficient inference. If None, processes
        the full sequence in one pass.
    device : str, default "cuda"
        Device to load the model on.
    """

    def __init__(
        self,
        model_path: str | Path = None,
        num_chunks: int | None = None,
        device: str = "cuda",
    ):
        super().__init__()

        # Load AlphaGemini-128 pretrained model
        if model_path is None:
            # Default path relative to package
            import pooch
            model_path = Path(pooch.retrieve("https://modelscope.cn/models/BochengLi/regbench-data/resolve/master/borzoi_128.pt"))

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"AlphaGemini weights not found at {model_path}. "
                f"Please provide a valid path or place weights at the default location."
            )

        # Initialize model with default config
        from s2fgrn.model.alphagemini_128 import AlphaGeminiConfig
        config = AlphaGeminiConfig()
        model = AlphaGemini(config)

        # Wrap with trunk and load weights
        self.trunk = AlphaGeminiTrunk(model, num_chunks=num_chunks)
        state_dict = torch.load(model_path, map_location=device)
        self.trunk.load_state_dict(state_dict)
        self.trunk.to(device)
        self.trunk.eval()

        self.num_chunks = num_chunks
        self.device = device

        # Expose the attributes regbench's FineTuner reads off the backbone:
        #   - _output_resolution: used every batch to rescale targets
        #     (sum / sum_sqrt) in FineTuner._train_epoch.
        #   - _output_dim / _output_length / _input_length: informational.
        self._output_resolution = self.trunk._output_resolution
        self._output_dim = self.trunk._output_dim
        self._output_length = self.trunk._output_length
        self._input_length = self.trunk._input_length

    def predict_track(self, x: torch.Tensor) -> torch.Tensor:
        """Original AlphaGemini track head (only used by the distillation path)."""
        return self.trunk.predict_track(x)

    def forward(self, x: torch.Tensor, num_chunks: int | None = None) -> torch.Tensor:
        """Extract AlphaGemini embeddings from one-hot encoded DNA.

        Parameters
        ----------
        x : torch.Tensor
            One-hot encoded DNA sequences, shape (B, 4, L) where L is sequence
            length. Expected to be float32/float16/bfloat16.
        num_chunks : int, optional
            Override the default num_chunks for this forward pass.

        Returns
        -------
        torch.Tensor
            Embeddings of shape (B, L//128, 1920) for regbench compatibility.
        """
        # AlphaGeminiTrunk.forward() already returns (B, L//128, 1920) via permute
        chunks = num_chunks if num_chunks is not None else self.num_chunks
        return self.trunk(x, num_chunks=chunks)


def create_alphagemini_finetuner(
    out_dim: int,
    model_path: str | Path | None = None,
    num_chunks: int | None = None,
    finetune_method: Literal["all", "lora"] | None = None,
    n_layers: int = 1,
    sum_stat: Literal["sum", "sum_sqrt", "mean"] = "sum",
    lr: float = 1e-4,
    lora_target_modules: list[str] | None = None,
    warmup_steps: int = 2000,
    mix_precision: bool = True,
    device: str = "cuda",
    **kwargs,
) -> "FineTuner":
    """Create a FineTuner instance wrapping AlphaGemini-128.

    Parameters
    ----------
    out_dim : int
        Number of output tracks (e.g., 1 for binary classification, N for
        multi-track prediction).
    model_path : str | Path, optional
        Path to AlphaGemini-128 pretrained weights. If None, uses default path
        at s2fgrn/data/borzoi_128.pt.
    num_chunks : int, optional
        Number of chunks for memory-efficient inference. Recommended values:
          - None: full sequence (requires ~5GB VRAM for 524k input)
          - 4-8: moderate memory reduction
          - 16+: aggressive chunking for very long sequences
    finetune_method : {"all", "lora", None}, default None
        Fine-tuning strategy:
          - None: freeze backbone, train only the head
          - "all": train all parameters (backbone + head)
          - "lora": use LoRA adapters on specified modules
    n_layers : int, default 1
        Number of layers in the fine-tuning head.
    sum_stat : {"sum", "sum_sqrt", "mean"}, default "sum"
        Pooling strategy for regbench tasks.
    lr : float, default 1e-4
        Learning rate.
    lora_target_modules : list[str], optional
        Target module names for LoRA. Required when finetune_method="lora".
        Example: ["_trunk.0.conv", "_trunk.2.conv", ...] for AlphaGemini conv layers.
    warmup_steps : int, default 2000
        Number of warmup steps for learning rate scheduler.
    mix_precision : bool, default True
        Use mixed precision (bf16) during training.
    device : str, default "cuda"
        Device to run on.
    **kwargs
        Additional arguments passed to FineTuner.

    Returns
    -------
    FineTuner
        Configured fine-tuner ready for use with regbench benchmarkers.

    Examples
    --------
    Freeze backbone, train only head:
    >>> finetuner = create_alphagemini_finetuner(out_dim=1, finetune_method=None)

    Fine-tune all parameters:
    >>> finetuner = create_alphagemini_finetuner(out_dim=1, finetune_method="all", lr=1e-5)

    Use LoRA for efficient fine-tuning:
    >>> finetuner = create_alphagemini_finetuner(
    ...     out_dim=1,
    ...     finetune_method="lora",
    ...     lora_target_modules=["_trunk.0.conv", "_trunk.2.conv"],
    ... )

    Memory-efficient inference with chunking:
    >>> finetuner = create_alphagemini_finetuner(out_dim=1, num_chunks=8)
    """
    # Create AlphaGemini backbone
    backbone = AlphaGeminiBackbone(
        model_path=model_path,
        num_chunks=num_chunks,
        device=device,
    )

    # AlphaGemini-128 trunk outputs 1920-dim embeddings per 128bp bin
    backbone_dim = 1920

    # Validate LoRA parameters
    if finetune_method == "lora" and lora_target_modules is None:
        raise ValueError(
            "lora_target_modules must be specified when finetune_method='lora'. "
            "Hint: use model.named_modules() to find conv/linear layer names."
        )

    # Create FineTuner
    finetuner = FineTuner(
        backbone=backbone,
        backbone_dim=backbone_dim,
        out_dim=out_dim,
        n_layers=n_layers,
        finetune_method=finetune_method,
        sum_stat=sum_stat,
        lr=lr,
        lora_paras_name=lora_target_modules,
        warmup_steps=warmup_steps,
        mix_precision=mix_precision,
        **kwargs,
    )

    # Move to device
    finetuner.to(device)

    return finetuner


# Recognized metadata fields for a track, in the order kept in head metadata.
_TRACK_META_FIELDS = ("cell_type", "assay", "strand")


def _normalize_tracks(tracks: dict) -> tuple[dict[str, str], list[dict]]:
    """Split a ``tracks`` mapping into (paths, ordered metadata).

    Accepts two shapes, preserving insertion order (== head output order):

      - ``{name: path}``                              (legacy, no metadata)
      - ``{name: {"path": ..., "cell_type": ...,      (rich)
                  "assay": ..., "strand": ...}}``

    Both may be mixed in the same dict. Returns ``(paths, meta)`` where
    ``paths`` is ``{name: path_str}`` for the builder and ``meta`` is a list
    aligned to track order, each entry ``{"name", "cell_type", "assay",
    "strand"}`` (missing fields -> None). ``assay`` is the track / assay type
    (e.g. "RNA", "ATAC"); ``strand`` is "+"/"-"/None.
    """
    paths: dict[str, str] = {}
    meta: list[dict] = []
    for name, spec in tracks.items():
        entry = {"name": name, "cell_type": None, "assay": None, "strand": None}
        if isinstance(spec, dict):
            if "path" not in spec:
                raise ValueError(f"track '{name}': dict spec must contain a 'path' key.")
            paths[name] = str(spec["path"])
            for f in _TRACK_META_FIELDS:
                if spec.get(f) is not None:
                    entry[f] = spec[f]
        else:
            paths[name] = str(spec)
        meta.append(entry)
    return paths, meta


def _parse_segment(seg: str) -> tuple[str, int, int]:
    """'chrom:start-end' -> (chrom, start, end)."""
    chrom, span = seg.split(":")
    start, end = span.split("-")
    return chrom, int(start), int(end)


def deleak_segments(
    train_segments: list[str],
    val_segments: list[str],
    *,
    target_length: int = 524_288 * 2,
    chrom_sizes: dict[str, int] | None = None,
    as_center: bool = True,
) -> tuple[list[str], list[str]]:
    """Expand segments to ``target_length`` windows and drop val↔train leakage.

    Thin wrapper over regbench's ``regbench.tasks.fold.process_folds``: each
    input segment is re-centered on its midpoint and expanded to a
    ``target_length`` window (clamped to chromosome bounds); then any validation
    window that overlaps ANY training window is removed, so the two sets share
    no base after expansion. Train windows are left intact.

    Use this when your raw train/val segment lists were built independently
    (e.g. tiled or from separate bed files) and might overlap once expanded to
    the model's 1 Mb input — overlap would leak training signal into validation.

    Parameters
    ----------
    train_segments, val_segments : list[str]
        ``"chrom:start-end"`` lists. Any interval works; only the midpoint is
        used for re-centering.
    target_length : int, default 1 Mb
        Window size the segments are expanded to (match the model input).
    chrom_sizes : dict[str, int] | None
        Chromosome lengths for boundary clamping. None -> regbench's hg38 table.
    as_center : bool, default True
        If True, return single-point ``"chrom:mid-mid+1"`` segments (the
        ``build_gdata`` builder re-expands these to ``target_length``, matching
        how regbench's ``prepare_finetune_dataset_region`` feeds the builder).
        If False, return the full expanded ``"chrom:start-end"`` windows.

    Returns
    -------
    (train_segments, val_segments) : tuple[list[str], list[str]]
        Filtered, leakage-free segment lists.
    """
    import polars as pl
    from regbench.tasks.fold import process_folds, HG38_CHROMOSOME_LENGTHS

    if chrom_sizes is None:
        chrom_sizes = HG38_CHROMOSOME_LENGTHS

    def _to_df(segs):
        rows = [_parse_segment(s) for s in segs]
        return pl.DataFrame(
            {"chrom": [r[0] for r in rows],
             "start": [r[1] for r in rows],
             "end": [r[2] for r in rows],
             "fold": ["na"] * len(rows)})

    tr_df, va_df = process_folds(
        _to_df(train_segments), _to_df(val_segments),
        chrom_sizes=chrom_sizes, target_length=target_length)

    def _emit(df):
        out = []
        for chrom, start, end, _fold in df.iter_rows():
            if as_center:
                mid = (start + end) // 2
                out.append(f"{chrom}:{mid}-{mid + 1}")
            else:
                out.append(f"{chrom}:{start}-{end}")
        return out

    return _emit(tr_df), _emit(va_df)


def build_gdata(
    out_path: str | Path,
    *,
    fasta: str | Path,
    tracks: dict[str, str | Path | dict],
    segments: list[str],
    window_size: int = 524_288 * 2,
    resolution: int = 128,
    padding: int = 0,
    w5z_dir: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Build a ``.gdata`` dataset from bigwig or w5z signal tracks.

    This reproduces what regbench's ``prepare_finetune_dataset`` /
    ``prepare_finetune_dataset_region`` do internally, but as a standalone
    function so a AlphaGemini-128 fine-tune can be driven without going through
    ``EnhancerBenchmarker``.

    Parameters
    ----------
    out_path
        Destination ``.gdata`` directory.
    fasta
        Genome FASTA (``.fa`` / ``.fa.gz``).
    tracks
        Mapping of track name to signal. Each value is either a path
        (``.bw`` / ``.bigwig`` / ``.w5z``) or a dict
        ``{"path": ..., "cell_type": ..., "assay": ..., "strand": ...}``
        carrying head metadata (only ``path`` is required; build_gdata ignores
        the rest). bigwigs are converted to w5z on the fly via
        ``gdata.utils.bw_to_w5z``. The track names become the dataset's track
        keys; ``FineTuner`` matches its per-experiment settings
        (scale / sum_stat / clip) by substring against
        these names, so keep them informative (e.g. ``"RNA_plus"``).
    segments
        Genomic windows to include, each ``"chrom:start-end"``. The caller is
        responsible for the train/val split (pass disjoint segment lists to
        two ``build_gdata`` calls).
    window_size
        Model input window in bp (default 1 Mb, AlphaGemini-128's input length).
    resolution
        Output bin size in bp (default 128).
    padding
        Extra bp padded around each segment, allowing random shifts during
        loading (data augmentation). Default 0.
    w5z_dir
        Directory to write converted w5z files into. Defaults to
        ``<out_path>.w5z/``. Converted files are reused if already present.
    overwrite
        If False (default) and ``out_path`` already exists, skip building and
        return the existing path.

    Returns
    -------
    Path
        The ``out_path`` of the finished dataset.
    """
    import gdata

    out_path = Path(out_path)
    if out_path.exists() and not overwrite:
        logging.info(f"gdata already exists at {out_path}; skip building.")
        return out_path

    if w5z_dir is None:
        w5z_dir = out_path.parent / (out_path.name + ".w5z")
    w5z_dir = Path(w5z_dir)

    # Resolve each track to a w5z path (converting bigwigs as needed). The
    # conversion directory is created lazily, only if a bigwig actually needs
    # converting, so all-w5z inputs don't leave an empty folder behind.
    track_paths, _ = _normalize_tracks(tracks)
    w5z_tracks: dict[str, str] = {}
    for name, path in track_paths.items():
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix in (".bw", ".bigwig"):
            w5z_dir.mkdir(parents=True, exist_ok=True)
            w5z_path = w5z_dir / f"{name}.w5z"
            if w5z_path.exists() and not overwrite:
                logging.info(f"reusing converted w5z for {name}: {w5z_path}")
            else:
                logging.info(f"converting bigwig -> w5z for {name}: {path}")
                gdata.utils.bw_to_w5z(str(path), str(w5z_path))
            w5z_tracks[name] = str(w5z_path)
        elif suffix == ".w5z":
            w5z_tracks[name] = str(path)
        else:
            raise ValueError(
                f"track '{name}': unsupported signal format '{suffix}'. "
                f"Expected .bw / .bigwig / .w5z."
            )

    logging.info(f"building gdata at {out_path} "
                 f"({len(segments)} segments, {len(w5z_tracks)} tracks) ...")
    builder = gdata.GenomeDataBuilder(
        str(out_path),
        str(fasta),
        segments=segments,
        window_size=window_size,
        resolution=resolution,
        padding=padding,
    )
    builder.add_files(w5z_tracks)
    builder.finish()
    logging.info(f"finished gdata at {out_path}")
    return out_path


def run_finetune(
    *,
    fasta: str | Path,
    tracks: dict[str, str | Path | dict],
    train_segments: list[str],
    val_segments: list[str],
    work_dir: str | Path,
    out_dim: int | None = None,
    model_path: str | Path | None = None,
    window_size: int = 524_288 * 2,
    resolution: int = 128,
    num_chunks: int | None = None,
    finetune_method: Literal["all", "lora"] | None = None,
    lora_target_modules: list[str] | None = None,
    n_layers: int = 1,
    lr: float = 1e-4,
    batch_size: int = 1,
    max_epoches: int = 3,
    patience: int = 3,
    warmup_steps: int = 2000,
    global_clipnorm: float | None = 0.15,
    mix_precision: bool = True,
    scale: dict[str, float] | None = None,
    sum_stat: dict[str, str] | None = None,
    clip: dict[str, float] | None = None,
    soft_clip: dict[str, float] | None = None,
    padding: int = 0,
    overwrite_data: bool = False,
    deleak: bool = False,
    device: str = "cuda",
    **finetuner_kwargs,
) -> "FineTuner":
    """End-to-end AlphaGemini-128 fine-tune: build gdata, train, save weights.

    Pipeline:
      1. ``build_gdata`` for the train and val segment lists (bigwig -> w5z ->
         ``train.gdata`` / ``val.gdata`` under ``work_dir``). Reused if present.
      2. ``create_alphagemini_finetuner`` wraps AlphaGemini-128 with a fresh head.
      3. ``FineTuner.finetune`` trains (early stopping on val loss), saving the
         best checkpoint to ``work_dir/finetuner_state_dict.pt``.

    Parameters
    ----------
    fasta
        Genome FASTA.
    tracks
        ``{track_name: bigwig_or_w5z_path}`` — the prediction targets. A value
        may instead be a dict ``{"path", "cell_type", "assay", "strand"}`` to
        attach head metadata, which is saved (aligned to head output order) as
        ``work_dir/head_metadata.json`` and embedded in the checkpoint under
        the ``head_metadata`` key.
    train_segments, val_segments
        Disjoint ``"chrom:start-end"`` lists for the two datasets.
    deleak
        If True, expand both lists to ``window_size`` windows and drop any
        validation window overlapping a training window (via
        ``deleak_segments`` / regbench ``process_folds``) before building the
        datasets. Use when the raw lists may overlap once expanded to 1 Mb.
    work_dir
        Output directory for ``train.gdata``, ``val.gdata`` and the checkpoint.
    out_dim
        Number of output tracks. Defaults to ``len(tracks)``.
    model_path
        AlphaGemini-128 weights. None -> packaged default.
    scale, sum_stat, clip, soft_clip
        Per-experiment target transforms keyed by track-name substring, matched
        the same way ``FineTuner`` matches them. Defaults mirror the RNA setup
        in the regbench AlphaGenome script
        (``scale={'RNA':0.3}``, ``sum_stat={'RNA':'sum_sqrt'}``,
        ``clip={'RNA':786}``, ``soft_clip={'RNA':384}``). Supply your own when
        the track names are not RNA.
    Other parameters mirror ``create_alphagemini_finetuner`` / ``FineTuner.finetune``.

    Returns
    -------
    FineTuner
        The trained fine-tuner (best checkpoint loaded).
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if out_dim is None:
        out_dim = len(tracks)

    # 0. optional de-leak: expand to 1 Mb windows and drop val windows that
    # overlap any train window (regbench process_folds). Guards against train
    # signal leaking into validation once short segments are expanded.
    if deleak:
        n_tr, n_va = len(train_segments), len(val_segments)
        train_segments, val_segments = deleak_segments(
            train_segments, val_segments, target_length=window_size)
        logging.info(f"de-leak: train {n_tr}->{len(train_segments)}, "
                     f"val {n_va}->{len(val_segments)} segments")

    # 1. datasets ---------------------------------------------------------
    train_path = build_gdata(
        work_dir / "train.gdata",
        fasta=fasta, tracks=tracks, segments=train_segments,
        window_size=window_size, resolution=resolution, padding=padding,
        overwrite=overwrite_data,
    )
    val_path = build_gdata(
        work_dir / "val.gdata",
        fasta=fasta, tracks=tracks, segments=val_segments,
        window_size=window_size, resolution=resolution, padding=padding,
        # w5z is whole-genome per-track signal, independent of the segments, so
        # val reuses the w5z train just converted instead of re-converting all
        # tracks a second time.
        w5z_dir=work_dir / "train.gdata.w5z",
        overwrite=overwrite_data,
    )

    import gdata
    # target_length is in BASE PAIRS (gdata divides by the dataset resolution
    # internally), so it equals the model output length in bp, == window_size.
    train_loader = gdata.GenomeDataLoader(str(train_path), target_length=window_size)
    val_loader = gdata.GenomeDataLoader(str(val_path), target_length=window_size)

    # 2. model ------------------------------------------------------------
    # FineTuner matches scale/sum_stat/clip/soft_clip to tracks by substring,
    # so they must be dicts whose keys are substrings of the track names.
    if scale is None:
        scale = {"RNA": 0.3, "ATAC": 1}
    if sum_stat is None:
        sum_stat = {"RNA": "sum_sqrt", "ATAC": "sum"}
    if clip is None:
        clip = {"RNA": 786, "ATAC": 256}
    if soft_clip is None:
        soft_clip = {"RNA": 384, "ATAC": 64}

    finetuner = create_alphagemini_finetuner(
        out_dim=out_dim,
        model_path=model_path,
        num_chunks=num_chunks,
        finetune_method=finetune_method,
        n_layers=n_layers,
        lr=lr,
        lora_target_modules=lora_target_modules,
        warmup_steps=warmup_steps,
        mix_precision=mix_precision,
        device=device,
        scale=scale,
        sum_stat=sum_stat,
        clip=clip,
        soft_clip=soft_clip,
        **finetuner_kwargs,
    )

    # 3. train + save -----------------------------------------------------
    save_path = work_dir / "finetuner_state_dict.pt"
    finetuner.finetune(
        train_loader,
        test_data=val_loader,
        batch_size=batch_size,
        max_epoches=max_epoches,
        patience=patience,
        save_model=save_path,
        global_clipnorm=global_clipnorm,
        mix_precision=mix_precision,
        device=device,
    )
    logging.info(f"fine-tuning done; best checkpoint at {save_path}")

    # 4. head metadata ----------------------------------------------------
    # The model head outputs one value per track, in the dataset's track order
    # (train_loader.tracks). Align the caller-provided metadata to that order so
    # head[i] <-> head_metadata[i], then persist it both as a sidecar JSON and
    # inside the checkpoint.
    _, track_meta = _normalize_tracks(tracks)
    meta_by_name = {m["name"]: m for m in track_meta}
    head_metadata = [
        meta_by_name.get(name, {"name": name, "cell_type": None,
                                "assay": None, "strand": None})
        for name in train_loader.tracks
    ]
    for i, m in enumerate(head_metadata):
        m["head_index"] = i

    meta_path = work_dir / "head_metadata.json"
    with open(meta_path, "w") as fh:
        json.dump(head_metadata, fh, indent=2)
    logging.info(f"saved head metadata for {len(head_metadata)} tracks to {meta_path}")

    # Inject into the checkpoint alongside the weights (survives reload).
    if save_path.exists():
        ckpt = torch.load(save_path, weights_only=False)
        ckpt["head_metadata"] = head_metadata
        torch.save(ckpt, save_path)

    return finetuner


def load_finetuned_head(
    ckpt_path: str | Path,
    *,
    device: str = "cuda",
    metadata_json: str | Path | None = None,
) -> tuple["nn.Module", list[dict]]:
    """Rebuild just the fine-tuned head (Linear+Softplus stack) from a checkpoint.

    The head produced by ``run_finetune`` / ``FineTuner`` is an
    ``nn.Sequential`` of ``(Linear, Softplus)`` pairs mapping the 1920-dim
    AlphaGemini-128 embedding to ``out_dim`` tracks. This reconstructs that module
    (weights loaded, eval mode) without instantiating the full backbone, so it
    can be applied directly to fastISM embeddings, e.g.::

        head, meta = load_finetuned_head("finetuner_state_dict.pt")
        tracks = head(embedding.float())     # (B, n_bins, out_dim)

    Parameters
    ----------
    ckpt_path
        Path to ``finetuner_state_dict.pt`` (saved by ``run_finetune``).
    device
        Device to place the head on.
    metadata_json
        Optional ``head_metadata.json`` to use when the checkpoint itself has no
        embedded ``head_metadata`` (older checkpoints). If None and the
        checkpoint lacks metadata, the returned metadata list is empty.

    Returns
    -------
    (head, head_metadata)
        ``head`` is the reconstructed ``nn.Sequential`` (eval mode). Each
        metadata entry is ``{name, cell_type, assay, strand, head_index}``,
        aligned to the head's output order.
    """
    ckpt = torch.load(ckpt_path, weights_only=False)
    sd = ckpt["model_state_dict"]
    meta = ckpt.get("head_metadata")
    if meta is None and metadata_json is not None and Path(metadata_json).exists():
        meta = json.loads(Path(metadata_json).read_text())
    if meta is None:
        meta = []

    head_sd = {k[len("finetune_layer."):]: v
               for k, v in sd.items() if k.startswith("finetune_layer.")}
    if not head_sd:
        raise RuntimeError(f"no finetune_layer.* params found in {ckpt_path}")

    # Rebuild the same (Linear, Softplus) sequence the FineTuner created.
    linear_idxs = sorted({int(k.split(".")[0]) for k in head_sd})
    layers = []
    for idx in linear_idxs:
        w = head_sd[f"{idx}.weight"]
        lin = nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data.copy_(w)
        lin.bias.data.copy_(head_sd[f"{idx}.bias"])
        layers.append(lin)
        layers.append(nn.Softplus())
    head = nn.Sequential(*layers).to(device).eval()
    return head, meta


def build_track_groups(head_metadata: list[dict], by: str = "cell_type") -> dict[str, list[int]]:
    """Group a head's output track indices by a metadata field.

    Produces the ``track_groups`` map consumed by
    ``FastISM.score_peak_multitrack``: ``{group_key: [head_index, ...]}``.

    Parameters
    ----------
    head_metadata
        The per-track metadata list (from ``load_finetuned_head`` /
        ``head_metadata.json``), each entry having at least ``head_index`` and
        the field named by ``by``.
    by
        Metadata field to group on. ``"cell_type"`` is the common case (one
        group per cell type -> score every cell type in one fastISM pass).
        ``"strand"``/``"assay"`` also work; pass ``"cell_type+strand"`` for a
        composite key.

    Returns
    -------
    dict[str, list[int]]
        Mapping of group key to the head output indices belonging to it,
        preserving first-seen order.
    """
    groups: dict[str, list[int]] = {}
    for m in head_metadata:
        if by == "cell_type+strand":
            key = f'{m.get("cell_type")}/{m.get("strand") or "."}'
        else:
            key = m[by]
        groups.setdefault(key, []).append(m["head_index"])
    return groups
