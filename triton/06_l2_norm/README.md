# 06. L2 norm

The kernel computes the L2 norm of a vector, which is the square root of the sum of its squared elements. Norms appear in gradient clipping, weight decay, cosine similarity and every normalization layer.

## Task
```python
def solve(x, out)
```

`x` is a contiguous float32 tensor with `n` elements and `out` is a float32 tensor with one element. After `solve` returns, `out[0]` must hold `sqrt(sum(x[i] * x[i]))`.

You write the kernel, the grid and the launch. The vector can be longer than one block, and the square root is taken once, after the whole sum is known.

## What the checker runs
| Case | Why it exists |
| --- | --- |
| n = 1 | A single negative element, whose norm is its absolute value. |
| n = 2 | The values 3 and -4, whose norm is exactly 5. |
| n = 1000 | Does not divide evenly into blocks. |
| n = 4096 | Several full blocks. |
| n = 5000 | Full blocks followed by a partly used block. |

Real Triton leaves the masked lanes of a load undefined when `other=` is missing, and this checker fills them with NaN, so pass `other=0.0`.

## Ideas you need
- The elementwise square and the reduction fuse into one kernel, so the squares are never written to memory.
- Masked lanes must load as 0 so that they add nothing to the sum.
- A block shaped accumulator that starts from `tl.zeros` can be updated inside a loop over blocks.
- `tl.sqrt` works on a single value as well as on a block.

<details><summary>Hint</summary>

This is the sum puzzle with `x * x` in place of `x` and one `tl.sqrt` before the store.

</details>

## Check it
`python3 check.py triton 06`

## Next
The same kernel is on TensorTonic as [L2 Vector Norm in Triton](https://www.tensortonic.com/problems/triton-l2-norm?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), where it is timed on real GPUs. [Dot Product and Vector Norms: L1, L2 and Cosine](https://www.tensortonic.com/ml-math/linear-algebra/dot-norm?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) explains what the norm measures.
