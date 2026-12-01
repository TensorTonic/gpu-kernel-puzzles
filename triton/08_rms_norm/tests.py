import numpy as np

from checker import Case, Out, rand, randn

TITLE = "RMSNorm"
SITE = "https://www.tensortonic.com/problems/triton-rmsnorm"


def rms_norm(x, weight, eps):
    x = x.astype(np.float64)
    rms = np.sqrt((x * x).mean(axis=1, keepdims=True) + eps)
    return x / rms * weight.astype(np.float64)


def cases():
    x, w = rand(3, 1), rand(1, low=0.5, high=1.5)
    yield Case("3 x 1 (one column per row)", [x, w, Out(3, 1), 1e-5], [rms_norm(x, w, 1e-5)])
    x, w = randn(4, 5), rand(5, low=0.5, high=1.5)
    yield Case("4 x 5 (cols is not a power of two)", [x, w, Out(4, 5), 1e-5], [rms_norm(x, w, 1e-5)])
    x, w = randn(8, 64, scale=3.0), rand(64)
    yield Case("8 x 64 (cols is exactly a power of two)", [x, w, Out(8, 64), 1e-5], [rms_norm(x, w, 1e-5)])
    x, w = randn(6, 100, scale=0.2), rand(100)
    yield Case("6 x 100 (small values and eps = 0.1)", [x, w, Out(6, 100), 0.1], [rms_norm(x, w, 0.1)])
    x, w = randn(5, 48), rand(48)
    x[2] = 0.0
    yield Case("5 x 48 (one row is all zeros)", [x, w, Out(5, 48), 1e-5], [rms_norm(x, w, 1e-5)])
