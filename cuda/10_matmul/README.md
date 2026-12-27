# 10. Matrix multiplication

The kernel multiplies an `m` by `k` matrix with a `k` by `n` matrix and writes the `m` by `n` product. Linear layers, attention scores and convolutions lowered to matrix form all reduce to this operation, which makes it the most important kernel in deep learning.

## Task

```cpp
extern "C" void solve(const float* a, const float* b, float* c, int m, int k, int n);
```

- `a` is row-major with `m` rows and `k` columns.
- `b` is row-major with `k` rows and `n` columns.
- `c` is row-major with `m` rows and `n` columns, and `c[i][j]` must equal the sum over `p` of `a[i][p] * b[p][j]`.
- Use one thread per output element on a 2D grid. Each thread runs the full loop over `k` by itself.
- The three sizes are different in most cases, and the output sides are usually not multiples of the block size.
- You write the grid and the launch yourself.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| 1 x 1 times 1 x 1 | Three scalars. |
| 1 x 9 times 9 x 1 | A row times a column, which is a dot product with a single output. |
| 2 x 3 times 3 x 4 | A product smaller than one block that is easy to verify by hand. |
| 17 x 5 times 5 x 33 | Several blocks with partly used edges, and an inner size much smaller than the outer sizes. |
| 40 x 24 times 24 x 20 | Three different sizes, so a wrong stride in any of the three matrices shows up. |

## Ideas you need

- The 2D grid covers the output matrix, and the inner dimension `k` is a loop inside each thread.
- Three row-major matrices have three different strides, which are `k` for `a` and `n` for both `b` and `c`.
- Each thread keeps its running total in a local variable and writes to global memory once.
- No two threads write the same output element, so the kernel needs no synchronization.

<details><summary>Hint</summary>
Reuse the row and column computation from the transpose puzzle. If only the 1 x 1 case passes, check which size multiplies the row index of `b`.
</details>

## Check it

`python3 check.py cuda 10`

## Next

The same kernel is timed on real GPUs at [Matrix multiplication on TensorTonic](https://www.tensortonic.com/problems/matrix-multiplication?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles). The operation itself is explained in [Matrix multiplication](https://www.tensortonic.com/ml-math/linear-algebra/matrix-multiplication?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles).
