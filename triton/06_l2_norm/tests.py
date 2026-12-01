import numpy as np

from checker import Case, Out, rand

TITLE = "L2 norm"
SITE = "https://www.tensortonic.com/problems/triton-l2-norm"


def norm(x):
    return [np.sqrt((x.astype(np.float64) ** 2).sum())]


def cases():
    one = np.array([-3.0], dtype=np.float32)
    yield Case("n = 1 (a single negative element)", [one, Out(1)], [[3.0]])
    pair = np.array([3.0, -4.0], dtype=np.float32)
    yield Case("n = 2 (3 and -4 give 5)", [pair, Out(1)], [[5.0]])
    for n, note in ((1000, "not a multiple of the block size"), (4096, "several full blocks"), (5000, "full blocks plus a tail")):
        x = rand(n)
        yield Case(f"n = {n} ({note})", [x, Out(1)], [norm(x)], atol=1e-3)
