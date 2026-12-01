import numpy as np

from checker import Case, Out, rand

TITLE = "Matrix multiplication"
SITE = "https://www.tensortonic.com/problems/matrix-multiplication"

SHAPES = (
    (1, 1, 1, "three scalars"),
    (1, 9, 1, "a row times a column"),
    (2, 3, 4, "smaller than one block"),
    (17, 5, 33, "several blocks with ragged edges"),
    (40, 24, 20, "every dimension different"),
)


def cases():
    for m, k, n, note in SHAPES:
        a, b = rand(m, k), rand(k, n)
        expected = a.astype(np.float64) @ b.astype(np.float64)
        yield Case(f"{m} x {k} times {k} x {n} ({note})", [a, b, Out(m, n), m, k, n], [expected], atol=1e-3, rtol=1e-4)
