import numpy as np

from checker import Case, Out, rand

TITLE = "Max of an array"
SITE = "https://www.tensortonic.com/problems/max-of-array"
REQUIRES = [(["__syncthreads", "atomic"], "the output is right, but the kernel uses neither __syncthreads nor an atomic, so threads that combine values would race on a real GPU")]


def cases():
    a = np.array([-3.5], dtype=np.float32)
    yield Case("n = 1 (a single negative element)", [a, Out(1), 1], [[-3.5]])
    a = rand(255, low=-9.0, high=-1.0)
    yield Case("n = 255 (every value negative, one short of a block)", [a, Out(1), 255], [[a.max()]])
    a = rand(256, low=-5.0, high=5.0)
    yield Case("n = 256 (exactly one block)", [a, Out(1), 256], [[a.max()]])
    a = rand(1000, low=-900.0, high=-100.0)
    yield Case("n = 1000 (every value negative, several blocks plus a tail)", [a, Out(1), 1000], [[a.max()]])
    a = rand(3000, low=-5.0, high=5.0)
    a[2999] = 7.5
    yield Case("n = 3000 (the max is the very last element)", [a, Out(1), 3000], [[7.5]])
