import numpy as np

from checker import Case, Out, randn

TITLE = "Fused matmul, bias and ReLU"
SITE = "https://www.tensortonic.com/problems/triton-fused-matmul-bias-relu"


def reference(x, w, bias):
    y = x.astype(np.float64) @ w.astype(np.float64) + bias.astype(np.float64)
    return np.maximum(y, 0.0)


def cases():
    shapes = (
        (1, 1, 1, "a single element"),
        (5, 7, 3, "smaller than one block"),
        (64, 64, 64, "every size is a multiple of the block"),
        (33, 50, 40, "no size is a multiple of the block"),
    )
    for m, k, n, note in shapes:
        x, w, bias = randn(m, k), randn(k, n), randn(n, scale=2.0)
        yield Case(f"({m} x {k}) @ ({k} x {n}) ({note})", [x, w, bias, Out(m, n)], [reference(x, w, bias)], atol=1e-3)
    x, w = randn(20, 24, scale=0.1), randn(24, 37, scale=0.1)
    bias = np.where(np.arange(37) % 2 == 0, 3.0, -3.0).astype(np.float32)
    yield Case("(20 x 24) @ (24 x 37) (the bias decides the sign of every output)", [x, w, bias, Out(20, 37)], [reference(x, w, bias)], atol=1e-3)
