# 03. Exact GELU

The kernel applies the Gaussian error linear unit to every element of an array, using the exact form `0.5 * x * (1 + erf(x / sqrt(2)))`. GELU is the activation inside the feed-forward layers of BERT, GPT and most other transformers.

## Task

```cpp
extern "C" void solve(const float* x, float* out, int n);
```

- `x` is an input array of `n` floats.
- `out` has room for exactly `n` floats and must end up holding the exact GELU of `x[i]` at every index.
- Use one thread per element. The launch in `solve` is already written and uses blocks of 256 threads.
- The result must match the erf form to about five decimal places. The tanh approximation differs from it by up to a few parts in ten thousand, and the checker rejects that.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| n = 1 | One element inside a block of 256 threads. |
| n = 1000, values from -4 to 4 | The size is not a multiple of the block size. |
| n = 4096, an even sweep from -3 to 3 | This range is where the tanh approximation is furthest from the exact curve. |
| n = 5000, values from -30 to 30 | Large inputs must return 0 on the negative side and x on the positive side, with a partly used last block. |

## Ideas you need

- Each thread finds its own global index and stays inside the array, exactly as in the first two puzzles.
- CUDA device code can call the single-precision math functions, and `erff` is the float version of the error function.
- Float literals such as `0.5f` keep the arithmetic in single precision, which matters for speed on a real GPU.

<details><summary>Hint</summary>
Dividing by the square root of two is the same as multiplying by 0.70710678. One line of arithmetic inside the bounds test is all the kernel needs.
</details>

## Check it

`python3 check.py cuda 03`

## Next

The same kernel is timed on real GPUs at [Exact GELU on TensorTonic](https://www.tensortonic.com/problems/cuda-gelu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles). More kernels of this kind are collected in [CUDA practice problems](https://www.tensortonic.com/guides/cuda-practice-problems?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles).
