# 08. Layer normalization

The kernel normalizes every row of a matrix to zero mean and unit variance, then applies a learned scale and shift per column. Layer normalization appears before or after every attention and feed-forward block in a transformer.

## Task

```cpp
extern "C" void solve(const float* x, const float* gamma, const float* beta, float* out, int rows, int cols, float eps);
```

- `x` is a row-major matrix with `rows` rows and `cols` columns.
- `gamma` and `beta` each hold `cols` floats and are shared by all rows.
- `out` has the same shape as `x`. For row `r` and column `j` it must hold `(x[r][j] - mean_r) / sqrt(var_r + eps) * gamma[j] + beta[j]`.
- `mean_r` is the mean of row `r`, and `var_r` is the mean of the squared distances from that mean, which divides by `cols` and not by `cols - 1`.
- `eps` is added to the variance inside the square root.
- A row can be longer than one block, and you choose the layout and write the launch. One block per row with shared-memory reductions works well, and one thread per row is also accepted.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| 1 x 8 | A single short row. |
| 3 x 10 | Several rows, each with its own mean and variance. |
| 5 x 300 | Rows longer than one block. |
| 4 x 48, eps = 0.1 | The variance is small and one row is constant, so the place where eps is added changes the answer. |
| 2 x 200, values centered on 100 | The mean is much larger than the spread, which punishes the shortcut of computing the variance as the mean of squares minus the squared mean. |

When a kernel file calls `__syncthreads`, the CPU checker starts one OS thread for every GPU thread. Blocks of 64 to 256 threads keep the check fast.

## Ideas you need

- Each row needs two sum reductions, and the second one depends on the result of the first.
- Every thread in the block needs the mean before it can compute its squared distances, so the reduced value has to be read by all threads after a barrier.
- Subtracting the mean before squaring keeps single-precision arithmetic accurate when the values are far from zero.
- `gamma` and `beta` are indexed by column only, while `x` and `out` are indexed by row and column.

<details><summary>Hint</summary>
Write a small `__device__` helper that reduces one value per thread to a block total and returns it to every thread. Call it once for the sum of the row and once for the sum of squared distances.
</details>

## Check it

`python3 check.py cuda 08`

## Next

The same kernel is timed on real GPUs at [Layer normalization on TensorTonic](https://www.tensortonic.com/problems/layer-norm?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles). The [CUDA basics study plan](https://www.tensortonic.com/study-plans/cuda-basics?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) places it next to the other normalization kernels.
