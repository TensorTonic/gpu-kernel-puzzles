import numpy as np

from checker import Case, Out, rand

TITLE = "Tiled matrix multiplication"
SITE = "https://www.tensortonic.com/problems/tiled-matmul"
REQUIRES = [(["__shared__"], "the output is right, but this puzzle asks for __shared__ tiles"), (["__syncthreads"], "the output is right, but shared tiles need __syncthreads between loading and using them")]

SHAPES = (
    (1, 1, 1, "three scalars"),
    (5, 3, 7, "smaller than one tile"),
    (16, 16, 16, "exactly one 16 by 16 tile"),
    (19, 21, 18, "just past one tile in every dimension"),
    (33, 50, 40, "several tiles, none of the sizes a multiple of 16"),
)


def cases():
    for m, k, n, note in SHAPES:
        a, b = rand(m, k, low=0.5, high=2.0), rand(k, n, low=0.5, high=2.0)
        expected = a.astype(np.float64) @ b.astype(np.float64)
        yield Case(f"{m} x {k} times {k} x {n} ({note})", [a, b, Out(m, n), m, k, n], [expected], atol=1e-3, rtol=1e-4)
