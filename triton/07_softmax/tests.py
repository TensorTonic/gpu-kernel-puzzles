import numpy as np

from checker import Case, Out, rand

TITLE = "Fused row-wise softmax"
SITE = "https://www.tensortonic.com/problems/triton-fused-softmax"


def softmax(x):
    x = x.astype(np.float64)
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def cases():
    x = rand(1, 1)
    yield Case("1 x 1 (a single logit)", [x, Out(1, 1)], [softmax(x)])
    x = rand(4, 5)
    yield Case("4 x 5 (cols is not a power of two)", [x, Out(4, 5)], [softmax(x)])
    x = rand(3, 64, low=-6.0, high=6.0)
    yield Case("3 x 64 (cols is exactly a power of two)", [x, Out(3, 64)], [softmax(x)])
    x = rand(16, 100, low=-6.0, high=6.0)
    yield Case("16 x 100 (many rows, padded lanes in every row)", [x, Out(16, 100)], [softmax(x)])
    x = (1000.0 + rand(5, 37, low=-5.0, high=5.0)).astype(np.float32)
    x[1] = -x[1]
    x[2, :5] = np.array([1000.0, 999.0, 0.0, -1000.0, 998.5], dtype=np.float32)
    yield Case("5 x 37 (logits near 1000 and -1000)", [x, Out(5, 37)], [softmax(x)])
