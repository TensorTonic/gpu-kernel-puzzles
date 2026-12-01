import numpy as np

from checker import Case, Out, rand

TITLE = "Sum reduction"
SITE = "https://www.tensortonic.com/problems/triton-sum"


def cases():
    one = np.array([-2.5], dtype=np.float32)
    yield Case("n = 1 (a single element)", [one, Out(1)], [[-2.5]], atol=1e-2)
    ones = np.ones(777, dtype=np.float32)
    yield Case("n = 777 (all ones, so the answer is the count)", [ones, Out(1)], [[777.0]], atol=1e-2)
    for n, note in ((1000, "not a multiple of the block size"), (4096, "several full blocks"), (5000, "full blocks plus a tail")):
        x = rand(n)
        yield Case(f"n = {n} ({note})", [x, Out(1)], [[x.astype(np.float64).sum()]], atol=1e-2)
