# 12. FlashAttention forward

The kernel computes single-head scaled dot-product attention, `softmax(q @ k.T / sqrt(d)) @ v`, without ever holding the full n by n matrix of scores. Each program takes a block of queries, scans the keys and values block by block, and keeps a running maximum, a running sum and a rescaled output accumulator. This is the forward pass of FlashAttention, which is how attention is computed in practice for long sequences.

## Task
```python
def solve(q, k, v, out)
```

`q`, `k`, `v` and `out` are contiguous float32 tensors of shape `(n, d)`. There are `n` queries and `n` keys, with no causal mask. After `solve` returns,

```
out = softmax(q @ k.T / sqrt(d)) @ v
```

with the softmax taken over the keys for each query. You write the kernel, the block sizes, the grid and the launch. A program owns `BLOCK_M` queries. It loops over the keys in steps of `BLOCK_N`, computes one `BLOCK_M` by `BLOCK_N` tile of scores with `tl.dot`, and folds that tile into its running state. Neither `n` nor `d` has to be a power of two, and the scores can be larger than 100.

The checker compares only the output, so it cannot tell whether the scores were computed in tiles. A key block as large as `n` would pass here, and it would also skip the point of the puzzle.

## What the checker runs
| Case | Why it exists |
| --- | --- |
| n = 1, d = 4 | One query and one key, so the output is the single value row. |
| n = 37, d = 5 | Neither size is a power of two, so queries, keys and features all need masks. |
| n = 64, d = 16 | Every size is a multiple of the usual block sizes. |
| n = 130, d = 32 | Many key blocks plus a tail, so the running state is updated several times. |
| n = 100, d = 24 | Scores above 100, where a plain `exp` overflows. |

## Ideas you need
- The running maximum and running sum from online softmax are kept per query, as blocks of length `BLOCK_M`.
- When a query's maximum rises, both its running sum and its row of the output accumulator are multiplied by the same correction factor.
- Key lanes past `n` must get a score of negative infinity so that they receive zero weight.
- `tl.trans` transposes the key block for the score product, and a second `tl.dot` multiplies the weights by the value block.
- The division by the running sum happens once, after the last key block.

<details><summary>Hint</summary>

Round the feature block up with `triton.next_power_of_2(d)` and keep it at 16 or more for `tl.dot`. Use `tl.where` on the score tile to set padded key columns to negative infinity before taking the row maximum.

</details>

## Check it
`python3 check.py triton 12`

## Next
The same kernel is on TensorTonic as [FlashAttention Forward Kernel in Triton](https://www.tensortonic.com/problems/triton-flash-attention-fwd?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), where it is timed on real GPUs. [FlashAttention Explained: Tiling and Memory](https://www.tensortonic.com/llm-internals/flash-attention?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) explains the algorithm and why it saves memory.
