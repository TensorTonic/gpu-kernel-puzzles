from checker import Case, Out, rand

TITLE = "Vector addition"
SITE = "https://www.tensortonic.com/problems/triton-vector-addition"


def cases():
    for n, note in ((1, "a single element"), (1000, "not a multiple of the block size"), (4096, "several full blocks"), (5000, "full blocks plus a tail")):
        a, b = rand(n), rand(n)
        yield Case(f"n = {n} ({note})", [a, b, Out(n)], [a + b])
