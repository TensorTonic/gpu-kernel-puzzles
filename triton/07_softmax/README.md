# 07. Fused row-wise softmax

The kernel applies softmax to every row of a matrix, so each row becomes a set of positive values that add up to 1. Softmax turns attention scores into attention weights and logits into probabilities, and a fused kernel reads each row once where the usual chain of separate operations reads it several times.

## Task
```python
def solve(x, out)
```

`x` and `out` are contiguous float32 tensors of shape `(rows, cols)`. After `solve` returns, row `r` of `out` must hold the softmax of row `r` of `x`.

Launch one program per row. Each program loads its whole row in a single block, so the block size must be a power of two that is at least `cols`. The result has to stay finite when the logits are close to 1000 or to -1000, where a plain `exp` overflows or underflows.

## What the checker runs
| Case | Why it exists |
| --- | --- |
| 1 x 1 | A single logit, whose softmax is 1. |
| 4 x 5 | `cols` is not a power of two, so every row has padded lanes. |
| 3 x 64 | `cols` is exactly a power of two. |
| 16 x 100 | Many rows, which catches a wrong row stride. |
| 5 x 37 | Logits near 1000 and -1000, which overflow without the max subtraction. |

## Ideas you need
- `triton.next_power_of_2(cols)` gives a legal block size that covers a row.
- The row index comes from `tl.program_id(0)`, and the row starts at `row * cols` in the flat buffer.
- Subtracting the row maximum before `tl.exp` keeps every exponent at or below zero.
- Padded lanes must load a value that affects neither the max nor the sum of exponentials.
- The store is masked so that a padded lane never writes into the next row.

<details><summary>Hint</summary>

Load the padded lanes as negative infinity. Their exponential is then exactly 0, and they can never be the row maximum.

</details>

## Check it
`python3 check.py triton 07`

## Next
The same kernel is on TensorTonic as [Fused Row-Wise Softmax in Triton](https://www.tensortonic.com/problems/triton-fused-softmax?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), where it is timed on real GPUs. [How to Learn Triton](https://www.tensortonic.com/guides/how-to-learn-triton?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) covers the row-per-program pattern.
