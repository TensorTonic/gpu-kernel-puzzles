import numpy as np

from checker import Case, Out, rand, randn

TITLE = "Row-wise softmax"
SITE = "https://www.tensortonic.com/problems/softmax"


def softmax(x):
    x = x.astype(np.float64)
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def case(name, x):
    rows, cols = x.shape
    return Case(name, [x, Out(rows, cols), rows, cols], [softmax(x)], atol=1e-6, rtol=1e-4)


def cases():
    yield case("1 x 1 (a single logit)", rand(1, 1))
    yield case("3 x 10 (short rows)", randn(3, 10))
    yield case("5 x 300 (rows longer than one block)", randn(5, 300, scale=2.0))
    yield case("2 x 64 (logits near 1000)", (1000.0 + rand(2, 64, low=-3.0, high=3.0)).astype(np.float32))
    x = randn(4, 33, scale=3.0)
    x[0] += 500.0
    x[1] -= 500.0
    x[3] = 2.0
    yield case("4 x 33 (each row on a different scale)", x)
