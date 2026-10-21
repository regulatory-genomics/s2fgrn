"""BigWig preparation used by the end-to-end S2FGRN workflow."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np


def export_celltype_bigwigs(atac_dir, out_dir, *, bin_size=1,
                            normalization="CPM", counting_strategy="fragment"):
    """Export one SnapATAC2 coverage BigWig per sample/cell type."""
    import snapatac2 as snap
    atac_dir, out_dir = Path(atac_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(atac_dir.glob("*.h5ad"))
    if not files:
        raise FileNotFoundError(f"no ATAC h5ad files found in {atac_dir}")
    for path in files:
        adata = snap.read(str(path))
        try:
            if "cell_type" not in adata.obs:
                raise KeyError(f"{path} has no obs['cell_type']")
            snap.ex.export_coverage(
                adata, groupby="cell_type", bin_size=bin_size,
                normalization=normalization, prefix=f"{path.stem}_",
                out_dir=str(out_dir), counting_strategy=counting_strategy,
            )
        finally:
            adata.close()
    return sorted(out_dir.glob("*.bw"))


def _cell_type(filename):
    stem = Path(filename).stem
    if "_" not in stem:
        raise ValueError(f"expected sample_celltype filename, got {filename}")
    return stem.split("_", 1)[1]


def merge_celltype_bigwigs(in_dir, out_dir, *, aggregation="mean"):
    """Average or sum sample-level BigWigs position-wise by cell type."""
    import pyBigWig
    if aggregation not in {"mean", "sum"}:
        raise ValueError("aggregation must be 'mean' or 'sum'")
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    groups = defaultdict(list)
    for path in sorted(in_dir.glob("*.bw")):
        groups[_cell_type(path.name)].append(path)
    if not groups:
        raise FileNotFoundError(f"no .bw files found in {in_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for cell_type, files in groups.items():
        chroms = {}
        for path in files:
            bw = pyBigWig.open(str(path))
            try:
                for chrom, length in bw.chroms().items():
                    chroms[chrom] = max(chroms.get(chrom, 0), length)
            finally:
                bw.close()
        output = out_dir / f"{cell_type.replace(' ', '_')}.bw"
        writer = pyBigWig.open(str(output), "w")
        writer.addHeader(sorted(chroms.items()))
        try:
            for chrom, length in sorted(chroms.items()):
                total = np.zeros(length, dtype=np.float64)
                for path in files:
                    bw = pyBigWig.open(str(path))
                    try:
                        if chrom in bw.chroms():
                            n = bw.chroms()[chrom]
                            total[:n] += np.nan_to_num(bw.values(chrom, 0, n, numpy=True))
                    finally:
                        bw.close()
                if aggregation == "mean":
                    total /= len(files)
                nz = np.flatnonzero(total)
                if nz.size:
                    vals = total[nz]
                    breaks = np.flatnonzero((np.diff(nz) != 1) | (np.diff(vals) != 0)) + 1
                    starts_i = np.insert(breaks, 0, 0)
                    starts, ends = nz[starts_i], np.append(nz[breaks - 1], nz[-1]) + 1
                    writer.addEntries([chrom] * len(starts), starts.astype(int).tolist(),
                                      ends=ends.astype(int).tolist(),
                                      values=vals[starts_i].astype(float).tolist())
        finally:
            writer.close()
        outputs.append(output)
    return outputs
