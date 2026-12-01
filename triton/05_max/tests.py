import numpy as np

from checker import Case, Out, rand

TITLE = "Max reduction"
SITE = "https://www.tensortonic.com/problems/triton-max"


def cases():
    one = np.array([-3.5], dtype=np.float32)
    yield Case("n = 1 (a single negative element)", [one, Out(1)], [[-3.5]])
    x = rand(1000, low=-9.0, high=-1.0)
    yield Case("n = 1000 (every value is negative)", [x, Out(1)], [[x.max()]])
    x = rand(4096)
    yield Case("n = 4096 (several full blocks)", [x, Out(1)], [[x.max()]])
    x = rand(5000, low=-9.0, high=-1.0)
    x[-1] = -0.5
    yield Case("n = 5000 (all negative, the max is the last element)", [x, Out(1)], [[-0.5]])
    x = rand(3000)
    x[0] = 6.0
    yield Case("n = 3000 (the max is the first element)", [x, Out(1)], [[6.0]])
