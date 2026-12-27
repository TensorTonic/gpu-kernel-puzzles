# 07. Row-wise softmax

The kernel turns every row of a matrix of logits into a probability distribution with `exp(x) / sum(exp(x))`. Softmax produces the class probabilities at the end of a classifier and the attention weights inside every transformer layer.

## Task

```cpp
extern "C" void solve(const float* x, float* out, int rows, int cols);
```

- `x` is a row-major matrix with `rows` rows and `cols` columns.
- `out` has the same shape and must hold the softmax of each row, so every row of `out` sums to 1.
- The result must stay finite for logits near 1000 and near -500. Subtract the row max before calling `expf`.
- A row can be longer than one block. The largest case has 300 columns.
- You choose the layout and write the launch. One block per row, with the threads of the block sharing the columns between them and reducing in shared memory, is a good fit. One thread per row that loops over the columns is also accepted.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| 1 x 1 | A single logit, whose softmax is exactly 1. |
| 3 x 10 | Short rows that use only a few threads of a block. |
| 5 x 300 | Rows longer than one block of 64, 128 or 256 threads. |
| 2 x 64, logits near 1000 | A plain `expf(1000)` overflows to infinity and the output becomes NaN. |
| 4 x 33, each row on a different scale | One row is shifted by +500, one by -500 and one is constant, so the max must be taken per row. |

When a kernel file calls `__syncthreads`, the CPU checker starts one OS thread for every GPU thread. Blocks of 64 to 256 threads keep the check fast.

## Ideas you need

- Softmax does not change when the same number is subtracted from every logit in a row, and subtracting the max keeps every exponent at or below zero.
- A row needs two reductions, a max and then a sum, and both follow the tree pattern from the earlier puzzles.
- When a row has more columns than the block has threads, each thread can own several columns by stepping through the row with a stride of `blockDim.x`.
- `blockIdx.x` can select the row while `threadIdx.x` selects the columns.

<details><summary>Hint</summary>
Work in three passes over the row. The first pass finds the max, the second sums `expf(x - max)`, and the third writes each exponential divided by that sum. A barrier is needed between a write to shared memory and a read of it by another thread.
</details>

## Check it

`python3 check.py cuda 07`

## Next

The same kernel is timed on real GPUs at [Row-wise softmax on TensorTonic](https://www.tensortonic.com/problems/softmax?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles). Stable softmax is a frequent topic in [CUDA interview questions](https://www.tensortonic.com/guides/cuda-interview-questions?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles).
