# s2fgrn

This package contains sequence-to-function utilities and an end-to-end
TF–enhancer–target-gene network workflow. It filters enhancer–gene and TF
binding edges, joins triplets, projects them to TF–gene edges, and can run
activity-informed personalized PageRank.

For a complete runnable walkthrough, see [TUTORIAL.md](TUTORIAL.md).

## License

Original s2fgrn source code and documentation are licensed under the
[MIT License](LICENSE), Copyright (c) 2026 Bocheng Li, except where another
license is identified. Third-party code retains its existing copyright and
license notices. In particular,
[`alphagemini_128.py`](src/s2fgrn/model/alphagemini_128.py) retains its Calico LLC
copyright notice and [Apache License 2.0](licenses/Apache-2.0.txt).

The MIT License does not apply to AlphaGemini's distilled model parameters,
their derivatives, or model outputs; these remain subject to the AlphaGenome
terms described below. See [NOTICE](NOTICE) for model provenance and source-code
license notices.

### AlphaGemini model terms

AlphaGemini was trained by distilling AlphaGenome. Its distilled model parameters
are **Model Parameter Derivatives** under the **AlphaGenome Model Parameters
Terms of Use** and remain subject to those terms, including their restrictions
on commercial use and use on behalf of commercial organizations. Non-commercial
use must also meet the eligibility requirements and all other conditions in the
terms.

The supplied terms (last modified December 10, 2025) are included as
[plain text](LICENSE-AlphaGenome.txt) and as the
[original PDF](licenses/AlphaGenome-Model-Terms-of-Use.pdf). See also the
[required notice and model provenance](NOTICE) and the
[official model terms](https://deepmind.google.com/science/alphagenome/model-terms).

Predictions generated using AlphaGemini and their Output Derivatives are also
subject to the
[AlphaGenome Output Terms of Use](https://deepmind.google.com/science/alphagenome/output-terms).
When distributing model parameters or derivatives, include the applicable terms,
the required notice, and prominent notices of modifications as required by the
terms. Published or distributed outputs must carry the required output-terms
notice and identify modifications.

These model-use terms do not replace existing source-code license notices,
including the Apache License 2.0 notice in
[`alphagemini_128.py`](src/s2fgrn/model/alphagemini_128.py).

## Build a filtered GRN

The recommended closed-control workflow applies filters in this order:

1. keep enhancer–target-gene edges at or above `enhancer_gene_cutoff`;
2. keep TF-binding candidates on open peaks linked to those enhancers;
3. use TF-binding scores on closed peaks as an empirical control distribution;
4. calculate upper-tail p values and Benjamini–Hochberg FDR;
5. retain calls at the requested FDR and join the two edge types into triplets.

The statistical statement is deliberately bounded: these p values test whether
a score is unusually high relative to closed chromatin. They are not
ChIP-calibrated probabilities of TF occupancy.

```python
from s2fgrn.grn import NetworkBuildConfig, build_grn, write_grn

config = NetworkBuildConfig(
    enhancer_gene_cutoff=1.0,
    enhancer_gene_score_column="gi_score",
    binding_score_column="max_binding",
    binding_filter_method="closed_control_fdr",
    binding_fdr_threshold=0.05,
    binding_null_group_by=("cell_type", "tf"),
    binding_fdr_group_by=("cell_type",),
    binding_min_control_count=100,
)

result = build_grn(
    "enhancer_gene.parquet",
    "tf_binding_open/",
    tf_binding_control="tf_binding_closed/",
    config=config,
)
write_grn(result, "grn_output")
```

To run PageRank in the same call, provide a cell-type gene activity table. It
must contain `gene_id` (or `gene`) and `activity` (or `gene_activity`); when
the triplets contain `cell_type`, activity is matched within cell type.

```python
result = build_grn(
    "enhancer_gene.parquet",
    "tf_binding_open/",
    config=config,
    gene_activity="celltype_gene_activity.parquet",
)
write_grn(result, "grn_output")
```

The PageRank graph uses the biological TF → enhancer → gene topology, projects
each TF–gene pair with `max_peak(GI score × TF activity)`, reverses the
projected edge to gene → TF for PageRank, and uses normalized `log1p(activity)`
as personalization. PageRank outputs are written below `grn_output/pagerank/`:
`tf_gene_edges.parquet`, `pagerank_nodes.parquet`, `tf_pagerank.tsv`,
`gene_pagerank.tsv`, and `metadata.json`.

The same workflow is available as a command:

```bash
s2fgrn-build-grn \
  --enhancer-gene enhancer_gene.parquet \
  --tf-binding tf_binding_open/ \
  --tf-binding-control tf_binding_closed/ \
  --binding-filter-method closed_control_fdr \
  --enhancer-gene-cutoff 1.0 \
  --binding-fdr-threshold 0.05 \
  --gene-activity celltype_gene_activity.parquet \
  --out-dir grn_output
```

Instead of separate binding tables, one table can contain a Boolean `is_open`
column. Set `binding_filter_method="closed_control_fdr"`; open rows become
candidates and closed rows become controls. Candidate and control rows must not
overlap within the configured `binding_null_group_by` groups.

Both inputs must be supplied before any Top-K, Top-10%, or binding-score
prefilter. Otherwise the empirical tail probabilities and the BH testing family
are truncated and the reported FDR is not valid for the intended candidate set.

For a candidate score `s`, the empirical upper-tail p value is
`(1 + count(control_score >= s)) / (1 + n_controls)`. The default null is
separate for each `cell_type × TF`; BH correction is applied across all tested
TF–enhancer candidates within each cell type. Change `binding_fdr_group_by` only
when the intended multiple-testing family is different.

The output directory contains:

- `nodes.parquet`: canonical TF, enhancer, and gene nodes;
- `edges.parquet`: unified filtered edges;
- `enhancer_gene_edges.parquet`: filtered enhancer→target-gene edges;
- `tf_enhancer_edges.parquet`: selected TF→enhancer edges with p value and FDR;
- `tf_binding_tests.parquet`: every tested candidate, including rejected edges;
- `tf_enhancer_gene_triplets.parquet`: joined regulatory paths;
- `tf_binding_cutoffs.parquet`: control counts, p-value resolution, and
  selected-fraction audit table;
- `metadata.json`: configuration, filtering order, and row counts.

The previous Top-10% behavior remains available with
`binding_filter_method="top_fraction"`. Its default P90 cutoff is global; set
`binding_group_by=("cell_type",)` or `("cell_type", "tf")` for grouped
quantiles. All values tied at a cutoff are retained.

## SnapATAC2 PWM TF binding

SnapATAC2 motif scanning is available through
`s2fgrn.tl.predict_tf_binding`. It creates peak-midpoint-centered regions,
loads the unique CIS-BP motif set, calls `snap.tl.add_tf_binding`, and returns
one binary TF–enhancer edge per motif hit. SnapATAC2 and rustworkx are optional
runtime dependencies and are loaded only when this function is called.

```python
from s2fgrn.tl import predict_tf_binding

bindings = predict_tf_binding(
    "celltype_peaks.parquet",
    genome_fasta="GRCh38.fa",
    pvalue=1e-5,
    region_length=150,
    out_dir="tf_binding",
)
```

The equivalent command is:

```bash
s2fgrn-predict-tf-binding \
  --foreground celltype_peaks.parquet \
  --genome-fasta GRCh38.fa \
  --pvalue 1e-5 \
  --region-length 150 \
  --out-dir tf_binding
```

## End-to-end preparation helpers

The package also exposes the preparation and post-analysis stages used by the
TFGI workflow through `s2fgrn.pipeline` (and the top-level `s2fgrn` namespace):

```python
from s2fgrn.pipeline import (
    export_celltype_bigwigs, merge_celltype_bigwigs,
    filter_empirical_fdr, gene_activity_from_atac,
    gene_activity_from_rna, postprocess_pagerank,
)
```

`gene_activity_from_atac` calls SnapATAC2 `make_gene_matrix` on gene body plus
the requested upstream interval. `gene_activity_from_rna` accepts a cell-by-
gene AnnData matrix and aggregates its expression by `obs['cell_type']` (or
uses one `all` group when that annotation is absent). The BigWig helpers export
sample/cell-type coverage and merge replicates; `filter_empirical_fdr`
implements the 100k low-open null and BH correction; and
`postprocess_pagerank` applies per-cell-type FDR/fold filtering, computes
cross-cell-type z-scores, and writes the raw/z-score matrices and an SVG
heatmap.
