import numpy as np

from checker import Case, Out, rand, randn

TITLE = "Layer normalization"
SITE = "https://www.tensortonic.com/problems/layer-norm"


def layer_norm(x, gamma, beta, eps):
    x, gamma, beta = (v.astype(np.float64) for v in (x, gamma, beta))
    mean = x.mean(axis=1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=1, keepdims=True)
    return (x - mean) / np.sqrt(var + float(np.float32(eps))) * gamma + beta


def case(name, x, eps=1e-5, atol=1e-4, rtol=1e-4):
    rows, cols = x.shape
    gamma = rand(cols, low=0.5, high=1.5)
    beta = rand(cols, low=-1.0, high=1.0)
    expected = layer_norm(x, gamma, beta, eps)
    return Case(name, [x, gamma, beta, Out(rows, cols), rows, cols, eps], [expected], atol=atol, rtol=rtol)


def cases():
    yield case("1 x 8 (a single short row)", randn(1, 8))
    yield case("3 x 10 (several rows)", randn(3, 10, scale=2.0))
    yield case("5 x 300 (rows longer than one block)", randn(5, 300, scale=3.0))
    x = randn(4, 48, scale=0.1)
    x[2] = 3.0
    yield case("4 x 48 (small variance, one constant row, eps = 0.1)", x, eps=0.1)
    yield case("2 x 200 (values centered on 100)", (100.0 + randn(2, 200)).astype(np.float32), atol=1e-3, rtol=1e-3)
