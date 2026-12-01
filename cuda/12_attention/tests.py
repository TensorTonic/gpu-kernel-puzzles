import numpy as np

from checker import Case, Out, randn

TITLE = "Scaled dot-product attention"
SITE = "https://www.tensortonic.com/problems/scaled-dot-product-attention"


def attention(q, k, v):
    q, k, v = (t.astype(np.float64) for t in (q, k, v))
    scores = q @ k.T / np.sqrt(q.shape[1])
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ v


def case(name, n, d, scale=1.0):
    q, k, v = randn(n, d, scale=scale), randn(n, d, scale=scale), randn(n, d)
    return Case(name, [q, k, v, Out(n, d), n, d], [attention(q, k, v)], atol=1e-3, rtol=1e-3)


def cases():
    yield case("n = 1, d = 1 (one token attends to itself)", 1, 1)
    yield case("n = 4, d = 8 (a tiny sequence)", 4, 8)
    yield case("n = 37, d = 16 (sizes that do not fill the last block)", 37, 16)
    yield case("n = 70, d = 3 (many keys, narrow vectors)", 70, 3)
    yield case("n = 24, d = 16 (scores in the hundreds)", 24, 16, scale=12.0)
