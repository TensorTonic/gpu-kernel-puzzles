import numpy as np

from checker import Case, Out, rand

TITLE = "Multi-block dot product"
SITE = "https://www.tensortonic.com/problems/cuda-dot-product"
REQUIRES = [(["__syncthreads", "atomic"], "the output is right, but the kernel uses neither __syncthreads nor an atomic, so threads that combine values would race on a real GPU")]

NOTES = {
    1: "a single element",
    255: "one element short of a block",
    257: "one block plus a single element",
    1024: "four full blocks",
    3000: "many blocks plus a tail",
}


def cases():
    for n, note in NOTES.items():
        a, b = rand(n, low=-1.0, high=2.0), rand(n, low=-1.0, high=2.0)
        expected = np.dot(a.astype(np.float64), b.astype(np.float64))
        yield Case(f"n = {n} ({note})", [a, b, Out(1), n], [[expected]], atol=1e-2, rtol=1e-4)
