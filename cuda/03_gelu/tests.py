import math

import numpy as np

from checker import Case, Out, rand

TITLE = "Exact GELU"
SITE = "https://www.tensortonic.com/problems/cuda-gelu"

_erf = np.vectorize(math.erf)


def gelu(x):
    x = x.astype(np.float64)
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def cases():
    x = np.array([1.0], dtype=np.float32)
    yield Case("n = 1 (a single element)", [x, Out(1), 1], [gelu(x)], atol=1e-5, rtol=1e-5)
    x = rand(1000, low=-4.0, high=4.0)
    yield Case("n = 1000 (not a multiple of the block size)", [x, Out(1000), 1000], [gelu(x)], atol=1e-5, rtol=1e-5)
    x = np.linspace(-3.0, 3.0, 4096).astype(np.float32)
    yield Case("n = 4096 (an even sweep from -3 to 3)", [x, Out(4096), 4096], [gelu(x)], atol=1e-5, rtol=1e-5)
    x = rand(5000, low=-30.0, high=30.0)
    yield Case("n = 5000 (large magnitudes, full blocks plus a tail)", [x, Out(5000), 5000], [gelu(x)], atol=1e-5, rtol=1e-5)
