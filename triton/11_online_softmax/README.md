# 11. Online softmax

The kernel computes a row-wise softmax for rows that are too long to hold in one block. It scans each row block by block while keeping a running maximum and a running sum of exponentials, and it corrects the sum whenever a later block raises the maximum. This running update is the core trick of FlashAttention, which uses it to avoid storing the full matrix of attention scores.

## Task
```python
def solve(x, out)
```

`x` and `out` are contiguous float32 tensors of shape `(rows, cols)`. After `solve` returns, row `r` of `out` must hold the softmax of row `r` of `x`.

Launch one program per row and use a fixed block size that is smaller than a long row, for example 64. The program makes a first pass over the row in blocks to find the final maximum and the final sum of exponentials, updating both after every block. It then makes a second pass that loads each block again and stores the normalized values. The result has to stay finite for logits near 1000 and -1000.

The checker compares only the output, so it cannot tell whether the row was scanned in blocks. Loading the whole row in one block would pass here, and it would also skip the point of the puzzle.

## What the checker runs
| Case | Why it exists |
| --- | --- |
| 2 x 1 | A single logit per row. |
| 3 x 7 | A row shorter than one block. |
| 4 x 300 | Values that rise along the row, so the maximum changes in every block. |
| 4 x 300 | Values that fall along the row, so the maximum is found in the first block. |
| 3 x 1000 | Logits near 1000 and -1000 over many blocks plus a tail. |

## Ideas you need
- The sum of exponentials is always stored relative to the current maximum.
- When the maximum rises from `m_old` to `m_new`, the old sum is multiplied by `exp(m_old - m_new)` before the new block is added.
- Padded lanes load as negative infinity, so they change neither the maximum nor the sum.
- Running values that change inside a loop must start as tensors, for example `tl.full((1,), -float("inf"), dtype=tl.float32)`.
- The second pass needs only the final maximum and the final sum.

<details><summary>Hint</summary>

With the running maximum starting at negative infinity and the running sum at 0, the first block needs no special case. The correction factor is `exp(-inf)`, which is 0, and 0 times 0 is 0.

</details>

## Check it
`python3 check.py triton 11`

## Next
The same kernel is on TensorTonic as [Online Softmax Kernel in Triton](https://www.tensortonic.com/problems/triton-online-softmax?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), where it is timed on real GPUs. [FlashAttention Explained: Tiling and Memory](https://www.tensortonic.com/llm-internals/flash-attention?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) shows where this update is used.
