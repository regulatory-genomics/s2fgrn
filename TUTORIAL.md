# S2FGRN end-to-end tutorial

This tutorial shows how to go from ATAC/RNA tracks and an enhancer list to a
TF--enhancer--gene network, activity-informed PageRank, and an SVG heatmap.
All paths below are examples; replace them with paths in your project.

## 1. Install

The core package contains table-based GRN and PageRank code. Install optional
features according to the workflow:

```bash
cd /storage/zhangkaiLab/libocheng/learn/s2fgrn/s2fgrn
uv sync --extra model --extra snap --extra analysis
# or: pip install -e '.[model,snap,analysis]'
```

The model and SnapATAC2 extras are optional because they are commonly run in
different environments (GPU and SnapATAC2/Rust, respectively).

## 2. Prepare inputs

The workflow uses:

```text
ATAC h5ad files:        sample-level objects with obs['cell_type']
Genome FASTA + .fai:    hg38
Gene annotation:        GTF or SnapATAC2 gene annotation
Candidate peaks:        peak_index, peak_chrom, peak_start, peak_end
Candidate E2G table:    gene_id, gene_name, peak coordinates, score
```

The E2G `score` is the GI/attribution score. Keep all candidate rows until
empirical FDR is applied; do not preselect only the largest scores before
forming the null distribution.

## 3. Export and merge cell-type BigWigs

```python
from s2fgrn.pipeline import export_celltype_bigwigs, merge_celltype_bigwigs

export_celltype_bigwigs(
    "outs/fragh5ad",
    "outs/bw",
    normalization="CPM",
    counting_strategy="fragment",
)
merge_celltype_bigwigs("outs/bw", "outs/merged_bw", aggregation="mean")
```

This produces one merged track per cell type. The merged tracks can be used as
finetuning targets and for ranking closed peaks in the low-open null.

## 4. Fine-tune the sequence model

The package uses the 128-bp AlphaGemini-named interface while loading the
available ModelScope checkpoint `borzoi_128.pt`:

```python
from pathlib import Path
from s2fgrn.tl.finetune import run_finetune

tracks = {
    "Muller_ATAC": {
        "path": "outs/merged_bw/Mueller_cell.bw",
        "cell_type": "Muller_cell", "assay": "ATAC",
    },
    # Add one entry per target track (ATAC and/or RNA).
}

run_finetune(
    fasta="hg38.fa",
    tracks=tracks,
    train_segments=["chr1:1000000-1196608"],
    val_segments=["chr2:1000000-1196608"],
    work_dir="outs/model",
    out_dim=len(tracks),
    window_size=1_048_576,
    resolution=128,
    model_path="borzoi_128.pt",  # or omit to use the ModelScope URL
    finetune_method=None,         # freeze trunk; train prediction head
    device="cuda",
)
```

For production, use non-overlapping train/validation windows and pass the
ATAC/RNA tracks together so one head contains the complete target order. The
checkpoint and head metadata are written to `outs/model`.

## 5. Compute GI attribution and E2G scores

Load the trunk and fine-tuned output head, then run Grad × Input for each gene
(the recommended target is the RNA exon signal):

```python
from s2fgrn.model.alphagemini_128 import AlphaGeminiTrunk
from s2fgrn.tl.finetune import load_finetuned_head
from s2fgrn.tl.attr_batch import run as run_attribution
from s2fgrn.data.genome import Genome

trunk = AlphaGeminiTrunk.from_pretrained("borzoi_128.pt").cuda().eval()
head, metadata = load_finetuned_head("outs/model/finetuner_state_dict.pt")
head = head.cuda().eval()

# `tracks` below selects the RNA output track(s) for the requested cell type.
run_attribution(
    genes_tsv="genes.tsv",
    genome=Genome("hg38.fa"),
    model=lambda x: head(trunk(x)),
    device="cuda",
    out_dir="outs/attribution/Muller_cell",
    seq_len=1_048_576,
    center_bin=4096,
    promoter_half_bins=8,
    tracks=[0],
    attr_feature="exon",
    gtf_features=...,  # load_exon_features_from_gtf(...)
    resolution=128,
)
```

Convert saved attribution bundles to an E2G table with
`s2fgrn.tl.score_e2g.run`:

```python
from s2fgrn.tl.score_e2g import run as score_e2g

score_e2g(
    bundles_dir="outs/attribution/Muller_cell",
    e2g_tsv="candidate_peak_gene.tsv",
    seq_len=1_048_576,
    out_tsv="outs/e2g/Muller_cell.tsv",
)
```

Combine cell types into a Parquet table before the next step. Required columns
are `cell_type`, `gene_id`, `gene_name`, `peak_index`, peak coordinates, and
`score`.

## 6. Apply empirical low-open FDR

```python
import polars as pl
from s2fgrn.pipeline import filter_empirical_fdr

pairs = pl.read_parquet("outs/e2g/Muller_cell.parquet")
open_peaks = pl.read_parquet("outs/open_regions/Muller_cell.parquet")
tested, significant, meta = filter_empirical_fdr(
    pairs,
    open_peaks,
    "outs/merged_bw/Muller_cell.bw",
    null_pairs_target=100_000,
    fdr_cutoff=0.05,
)
tested.write_parquet("outs/e2g_fdr/Muller_cell_all.parquet")
significant.write_parquet("outs/e2g_fdr/Muller_cell_significant.parquet")
print(meta)
```

The output contains `empirical_p_value_low_open`, `q_low_open`, and
`pass_fdr_low_open`. Repeat this independently for every cell type.

## 7. Build gene activity

### From ATAC

```python
from s2fgrn.pipeline import gene_activity_from_atac

gene_activity_from_atac(
    "outs/fragh5ad/sample_01.h5ad",
    gene_annotation="gencode.v41.annotation.gtf.gz",
    upstream=2_000,
    downstream=0,
    output="outs/activity/sample_01.parquet",
)
```

This calls SnapATAC2 `make_gene_matrix` on gene body plus 2-kb upstream and
aggregates the cell-level matrix by `obs['cell_type']`.

### From RNA expression

```python
from s2fgrn.pipeline import gene_activity_from_rna

gene_activity_from_rna(
    "outs/rna/cell_by_gene.h5ad",
    cell_type_column="cell_type",
    output="outs/activity/rna_celltype_activity.parquet",
)
```

The resulting table has `cell_type`, `gene`, `gene_activity`, and `n_cells`.
It can be passed directly to PageRank. For RNA counts, normalize/log-transform
before aggregation if that is the intended activity definition.

## 8. Predict TF--enhancer binding

```python
from s2fgrn.tl import predict_tf_binding

binding = predict_tf_binding(
    "outs/e2g_fdr/Muller_cell_significant.parquet",
    genome_fasta="hg38.fa",
    region_length=150,  # 75 bp upstream + 75 bp downstream of peak midpoint
    pvalue=1e-5,
    out_dir="outs/tf_binding/Muller_cell",
)
```

The default motif collection is unique CIS-BP. The result is a binary motif
hit table with `tf`, `motif_id`, peak coordinates and `tf_binding_score`.

## 9. Build the GRN and run PageRank

```python
import polars as pl
from s2fgrn.grn import (
    NetworkBuildConfig, PageRankConfig, build_grn, write_grn,
)

config = NetworkBuildConfig(
    enhancer_gene_cutoff=0.0,
    binding_filter_method="top_fraction",
    binding_top_fraction=1.0,
)
result = build_grn(
    "outs/e2g_fdr/Muller_cell_significant.parquet",
    "outs/tf_binding/Muller_cell/binding.parquet",
    config=config,
    gene_activity="outs/activity/rna_celltype_activity.parquet",
    pagerank_config=PageRankConfig(projection="max", damping=0.85),
)
write_grn(result, "outs/grn/Muller_cell", overwrite=True)
```

The package constructs the biological graph `TF → peak → gene`, projects it to
`gene → TF` for PageRank, and uses:

```text
TF → gene edge weight = max over peaks(GI score × TF gene activity)
node personalization = log1p(gene activity)
```

For multiple cell types, call `run_pagerank_by_cell_type` or call `build_grn`
once per cell type and write each result under its own directory.

## 10. Post-PageRank filtering and top-5 SVG heatmap

If each cell-type PageRank directory contains `tf_pagerank.tsv`, run:

```python
from s2fgrn.pipeline import postprocess_pagerank

zscore, top = postprocess_pagerank(
    "outs/pagerank_gene_activity",
    "outs/pagerank_gene_activity/plots/complete_post_pagerank/top5_by_celltype",
    top_n=5,
    fdr=0.001,
    fold_threshold=2.0,
    output_prefix="complete_pagerank_top5",
)
```

The SVG is written as:

```text
outs/pagerank_gene_activity/plots/complete_post_pagerank/
└── top5_by_celltype/complete_pagerank_top5_zscore_heatmap.svg
```

The same function also writes raw PageRank and z-score matrices plus the
cell-type-specific top-TF table, so downstream analyses should use the raw
matrix rather than only the top five rows.

## 11. Reproducibility checklist

Record the model checkpoint, genome/annotation versions, peak table, E2G
cutoff, low-open null size, FDR cutoff, motif database and p-value, gene
activity source, PageRank damping/projection, and the exact cell-type labels.
The package writes intermediate Parquet tables so every filtering step can be
audited without rerunning the GPU attribution.
