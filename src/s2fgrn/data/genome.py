import numpy as np
from .utils import one_hot_encode_dna

class Genome:
    """A class representing a genome.

    Attributes
    ----------
    fasta : Path
        The path to the genome FASTA file.
    """

    def __init__(self, fasta, cache_seq: bool = False):
        from pyfaidx import Fasta

        self.fasta = Fasta(fasta)
        self.seqs = {} if cache_seq else None
    
    def fetch(
        self,
        chrom: str,
        start: int,
        end: int,
        one_hot: bool = False,
        padding='N'
    ) -> str | np.ndarray:
        tstart = max(start, 0)
        n = end - start
        if self.seqs is None:
            seq = self.fasta[chrom][tstart:end].seq
        else:
            if chrom not in self.seqs:
                self.seqs[chrom] = self.fasta[chrom][:].seq
            seq = self.seqs[chrom][tstart:end]
        if len(seq) < n:
            if start < 0:
                seq = padding * (n - len(seq)) + seq
            else:
                seq = seq + padding * (n - len(seq))
        if one_hot:
            seq = one_hot_encode_dna(seq)
        return seq
