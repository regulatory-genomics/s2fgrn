import numpy as np

# Lookup table: ASCII -> base index, 255 = invalid
# Mapping: A=0, C=1, G=2, T=3, N=255 (treated as zero vector)
_LUT = np.full(256, 255, dtype=np.uint8)
for upper, code in zip(b"ACGT", [0, 1, 2, 3]):
    _LUT[upper] = code
    _LUT[upper + 32] = code  # lowercase mapping
for upper in b"N":
    _LUT[upper] = 255
    _LUT[upper + 32] = 255

def one_hot_encode_dna(seq) -> np.ndarray:
    """
    One-hot encode DNA sequence: 'A'->[1,0,0,0], ..., 'T'->[0,0,0,1], 'N'->[0,0,0,0].
    Accepts str or bytes, returns shape (len(seq), 4) np.uint8 array.
    Raises ValueError if any character is not A/C/G/T/N.
    """
    if isinstance(seq, str):
        try:
            b = seq.encode("ascii", "strict")
        except UnicodeEncodeError:
            raise ValueError("Sequence must be ASCII DNA letters A/C/G/T/N (case-insensitive).")
    elif isinstance(seq, (bytes, bytearray, memoryview)):
        b = bytes(seq)
    else:
        raise TypeError("seq must be str or bytes-like")

    arr = np.frombuffer(b, dtype=np.uint8)
    codes = _LUT[arr]

    # Check for invalid bases (anything not A/C/G/T/N)
    valid_mask = (codes < 4) | (codes == 255)
    if not np.all(valid_mask):
        bad_idx = np.where(~valid_mask)[0]
        examples = ", ".join(f"{chr(arr[i])}@{i}" for i in bad_idx[:5])
        raise ValueError(f"Invalid DNA base(s): {examples}" + (" ..." if bad_idx.size > 5 else ""))

    # Create one-hot (N stays all zeros)
    one_hot = np.zeros((len(seq), 4), dtype=np.uint8)
    mask = codes < 4
    one_hot[np.arange(len(seq))[mask], codes[mask]] = 1
    return one_hot