"""Helpers shared by the kernel generators."""

import math


def divmagic(d: int, nmax: int) -> tuple[int, int]:
    """(magic, shift) with t // d == mulhi32(t, magic) >> shift for every 0 <= t < nmax (checked exhaustively):
    the scalar unit has no integer divide."""
    import numpy as np

    t = np.arange(nmax, dtype=np.uint64)
    for s in range(32):
        m = math.ceil(2 ** (32 + s) / d)
        if m >= 2 ** 32:
            break
        if np.array_equal((t * np.uint64(m)) >> np.uint64(32 + s), t // np.uint64(d)):
            return m, s
    raise ValueError(f"no magic for d={d}, nmax={nmax}")


def shuffle(a, KS: int = 32):
    """[R, K] bf16 -> tile-major for KS-wide K steps."""
    R, K = a.shape
    H = KS // 32
    return a.view(R // 16, 16, K // KS, H, 4, 8).permute(0, 2, 3, 4, 1, 5).contiguous().view(R, K)
