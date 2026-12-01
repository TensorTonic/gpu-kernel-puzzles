import numpy as np

from checker import Case, Out, rand

TITLE = "Online softmax"
SITE = "https://www.tensortonic.com/problems/triton-online-softmax"


def softmax(x):
    x = x.astype(np.float64)
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def cases():
    x = rand(2, 1)
    yield Case("2 x 1 (a single logit per row)", [x, Out(2, 1)], [softmax(x)])
    x = rand(3, 7)
    yield Case("3 x 7 (shorter than one block)", [x, Out(3, 7)], [softmax(x)])
    x = (np.linspace(-6.0, 6.0, 300, dtype=np.float32)[None, :] + rand(4, 300, low=-0.5, high=0.5)).astype(np.float32)
    yield Case("4 x 300 (the max keeps rising from block to block)", [x, Out(4, 300)], [softmax(x)])
    x = (np.linspace(6.0, -6.0, 300, dtype=np.float32)[None, :] + rand(4, 300, low=-0.5, high=0.5)).astype(np.float32)
    yield Case("4 x 300 (the max is in the first block)", [x, Out(4, 300)], [softmax(x)])
    x = (1000.0 + np.linspace(-40.0, 40.0, 1000, dtype=np.float32)[None, :] + rand(3, 1000, low=-3.0, high=3.0)).astype(np.float32)
    x[1] = x[1, ::-1] - 2000.0
    yield Case("3 x 1000 (logits near 1000 and -1000, many blocks plus a tail)", [x, Out(3, 1000)], [softmax(x)])
