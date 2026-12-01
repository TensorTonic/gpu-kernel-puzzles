import numpy as np

from checker import Case, Out, randn

TITLE = "Tiled matrix multiplication"
SITE = "https://www.tensortonic.com/problems/triton-matmul"


def cases():
    shapes = (
        (1, 1, 1, "a single element"),
        (5, 7, 3, "smaller than one block"),
        (64, 64, 64, "every size is a multiple of the block"),
        (33, 50, 40, "no size is a multiple of the block"),
        (70, 129, 17, "long K loop with a one element tail"),
    )
    for m, k, n, note in shapes:
        a, b = randn(m, k), randn(k, n)
        expected = a.astype(np.float64) @ b.astype(np.float64)
        yield Case(f"({m} x {k}) @ ({k} x {n}) ({note})", [a, b, Out(m, n)], [expected], atol=1e-3)
