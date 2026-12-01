# Contributing

Thank you for helping with GPU Kernel Puzzles. Bug reports, clearer wording, new test cases and new puzzles are all welcome.

## Reporting a problem

Open an issue with the puzzle name, the command you ran, the output, your operating system and your compiler version. If the checker accepted a wrong kernel or rejected a correct one, include the kernel.

## How a puzzle is built

A puzzle is a folder under `cuda/` or `triton/` with three files.

| File | Purpose |
| --- | --- |
| `README.md` | The task, the test cases, the ideas involved and one hint |
| `kernel.cu` or `kernel.py` | The starter. It must compile or import, run, and fail the checker. Each gap is marked with a line that contains `TODO` |
| `tests.py` | `TITLE`, `SITE` and a `cases()` generator that yields `Case` objects |

A test case lists the arguments passed to `solve` in order and the expected value of each output:

```python
from checker import Case, Out, rand

TITLE = "Vector addition"
SITE = "https://www.tensortonic.com/problems/vector-addition"


def cases():
    for n in (1, 1000, 4096):
        a, b = rand(n), rand(n)
        yield Case(f"n = {n}", [a, b, Out(n), n], [a + b])
```

`Out(shape)` marks an output buffer. Arrays become pointers for CUDA and PyTorch tensors for Triton.

## Before you open a pull request

1. Run `python3 check.py` and confirm the starter of your puzzle shows TODO or FAIL without crashing the checker.
2. Check your own solution against the tests, and confirm that a kernel with a typical bug fails at least one case.
3. Keep test sizes small. A CUDA kernel that calls `__syncthreads` uses one real thread per GPU thread.
4. Run `make selftest`.

## Style

Write in plain full sentences. Keep kernels free of comments apart from the `TODO` markers in starters. Links in documentation point to pages in this repository or on tensortonic.com.
