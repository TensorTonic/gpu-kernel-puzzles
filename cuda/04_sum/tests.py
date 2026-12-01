from checker import Case, Out, rand

TITLE = "Sum of an array"
SITE = "https://www.tensortonic.com/problems/sum-of-array"
REQUIRES = [(["__syncthreads", "atomic"], "the output is right, but the kernel uses neither __syncthreads nor an atomic, so threads that combine values would race on a real GPU")]

NOTES = {
    1: "a single element",
    255: "one element short of a block",
    256: "exactly one block",
    257: "one block plus a single element",
    3000: "many blocks plus a tail",
}


def cases():
    for n, note in NOTES.items():
        a = rand(n, low=-1.0, high=3.0)
        yield Case(f"n = {n} ({note})", [a, Out(1), n], [[a.astype("float64").sum()]], atol=1e-2, rtol=1e-4)
