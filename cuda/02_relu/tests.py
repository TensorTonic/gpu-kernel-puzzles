import numpy as np

from checker import Case, Out, rand

TITLE = "ReLU"
SITE = "https://www.tensortonic.com/problems/relu"


def cases():
    for n, note in ((1, "a single element"), (1000, "not a multiple of the block size"), (4096, "several full blocks"), (5000, "full blocks plus a tail")):
        x = rand(n)
        yield Case(f"n = {n} ({note})", [x, Out(n), n], [np.maximum(x, 0.0)])
    x = rand(300, low=-5.0, high=-0.5)
    yield Case("n = 300 (every value negative)", [x, Out(300), 300], [np.zeros(300, dtype=np.float32)])
