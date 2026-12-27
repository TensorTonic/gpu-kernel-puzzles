# 08. RMSNorm

The kernel applies RMSNorm to every row of a matrix. Each row is divided by its root mean square and then multiplied by a learned weight per column. RMSNorm is the normalization layer in most recent large language models because it does the job of LayerNorm with less arithmetic.

## Task
```python
def solve(x, weight, out, eps)
```

`x` and `out` are contiguous float32 tensors of shape `(rows, cols)`, `weight` is a float32 tensor with `cols` elements, and `eps` is a Python float. For every row,

```
out[r, c] = x[r, c] / sqrt(mean(x[r, :] ** 2) + eps) * weight[c]
```

Launch one program per row, with a block that covers the whole row. The mean divides by `cols`, and `eps` is added inside the square root.

## What the checker runs
| Case | Why it exists |
| --- | --- |
| 3 x 1 | One column per row, so the mean is over a single value. |
| 4 x 5 | `cols` is not a power of two, so the block is larger than the row. |
| 8 x 64 | `cols` is exactly a power of two. |
| 6 x 100 | Small values with `eps = 0.1`, which shows whether `eps` is in the right place. |
| 5 x 48 | One row is all zeros, and its output must be 0 and not NaN. |

## Ideas you need
- One program owns one row and reduces it with `tl.sum`.
- The block size is rounded up to a power of two, while the mean still divides by the real number of columns.
- Padded lanes must load as 0 so that they add nothing to the sum of squares.
- The weight is a second masked load that uses the column offsets without the row offset.
- The reduction and the elementwise rescale fuse into a single kernel that reads the row once.

<details><summary>Hint</summary>

If only the cases where `cols` is not a power of two fail, check what the mean is divided by.

</details>

## Check it
`python3 check.py triton 08`

## Next
The same kernel is on TensorTonic as [RMSNorm Forward in Triton](https://www.tensortonic.com/problems/triton-rmsnorm?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), where it is timed on real GPUs. The other normalization kernels are collected in the [Triton Kernels](https://www.tensortonic.com/study-plans/triton-basics?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) study plan.
