import numpy as np

from checker import Case, Out, rand

TITLE = "ReLU"
SITE = "https://www.tensortonic.com/problems/triton-relu"


def cases():
    one = np.array([-1.5], dtype=np.float32)
    yield Case("n = 1 (a single negative element)", [one, Out(1)], [np.maximum(one, 0)])
    edges = np.array([-2.0, -0.0, 0.0, 1e-6, 3.0, -1e-6, 7.5], dtype=np.float32)
    yield Case("n = 7 (zeros and values next to zero)", [edges, Out(7)], [np.maximum(edges, 0)])
    for n, note in ((1000, "not a multiple of the block size"), (4096, "several full blocks"), (5000, "full blocks plus a tail")):
        x = rand(n)
        yield Case(f"n = {n} ({note})", [x, Out(n)], [np.maximum(x, 0)])
