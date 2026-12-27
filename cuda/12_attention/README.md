# 12. Scaled dot-product attention

The kernel computes single-head attention, `softmax(Q K^T / sqrt(d)) V`, for `n` queries and `n` keys of width `d`. This is the core operation of every transformer, and it combines the matrix product, the row-wise softmax and the 2D indexing from the earlier puzzles.

## Task

```cpp
extern "C" void solve(const float* q, const float* k, const float* v, float* out, int n, int d);
```

- `q`, `k` and `v` are row-major matrices with `n` rows and `d` columns.
- `out` has `n` rows and `d` columns.
- The score between query `i` and key `j` is the dot product of row `i` of `q` with row `j` of `k`, divided by `sqrt(d)`.
- Each row of scores goes through a softmax, and row `i` of `out` is the sum of the rows of `v` weighted by row `i` of that softmax.
- The softmax must be stable. One case has scores in the hundreds, where a plain `expf` overflows.
- You may launch several kernels from `solve` and keep intermediate results in a scratch buffer from `cudaMalloc`. There is no mask and there is only one head.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| n = 1, d = 1 | One token attends to itself, so the output equals `v`. |
| n = 4, d = 8 | A tiny sequence that is easy to print and compare by hand. |
| n = 37, d = 16 | Sizes that leave partly used blocks in both the score matrix and the output. |
| n = 70, d = 3 | Many more keys than vector components, which separates the `n` strides from the `d` strides. |
| n = 24, d = 16, large values | Scores reach several hundred, so the softmax needs the row max subtracted. |

The starter splits the work into three kernels. You can keep that plan or replace it with your own, because the checker only looks at `out`. When a kernel file calls `__syncthreads`, the CPU checker starts one OS thread for every GPU thread, and blocks of 64 to 256 threads keep the check fast.

## Ideas you need

- The score matrix is a matrix product in which the second factor is read by rows, so no transposed copy of `k` is needed.
- The `n` by `n` score matrix lives in device memory that `solve` allocates and frees.
- The row-wise softmax can run in place on the score matrix.
- The last step is an ordinary `n` by `n` times `n` by `d` matrix product.
- Kernels launched one after another from `solve` run in order, so each one can read what the previous one wrote.

<details><summary>Hint</summary>
Get the three stages working one at a time. With n = 4 the score matrix has only sixteen entries, so you can print it from `solve` with `printf` after each launch and see which stage goes wrong.
</details>

## Check it

`python3 check.py cuda 12`

## Next

The same kernel is timed on real GPUs at [Scaled dot-product attention on TensorTonic](https://www.tensortonic.com/problems/scaled-dot-product-attention?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles). The math is walked through in [The attention mechanism](https://www.tensortonic.com/llm-internals/attention-mechanism?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles).
