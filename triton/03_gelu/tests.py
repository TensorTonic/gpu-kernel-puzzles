import math

import numpy as np

from checker import Case, Out, rand

TITLE = "GELU"
SITE = "https://www.tensortonic.com/problems/triton-gelu"


def gelu(x):
    x = x.astype(np.float64)
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def cases():
    one = np.array([-0.75], dtype=np.float32)
    yield Case("n = 1 (a single negative element)", [one, Out(1)], [gelu(one)], atol=1e-5, rtol=1e-5)
    tails = np.array([-8.0, -4.0, -1.0, 0.0, 0.5, 1.0, 4.0, 8.0, -0.25], dtype=np.float32)
    yield Case("n = 9 (zero and both tails)", [tails, Out(9)], [gelu(tails)], atol=1e-5, rtol=1e-5)
    for n, note in ((1000, "not a multiple of the block size"), (5000, "full blocks plus a tail")):
        x = rand(n, low=-4.0, high=4.0)
        yield Case(f"n = {n} ({note})", [x, Out(n)], [gelu(x)], atol=1e-5, rtol=1e-5)
