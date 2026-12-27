# 04. Sum reduction

The kernel adds up every element of a vector and writes a single number. Reductions like this one are the building block for means, norms, losses and the denominators of softmax and normalization layers.

## Task
```python
def solve(x, out)
```

`x` is a contiguous float32 tensor with `n` elements and `out` is a float32 tensor with one element. After `solve` returns, `out[0]` must hold the sum of `x`.

From this puzzle on you also write the grid and the launch. The starter sketches a two step plan. A first kernel runs one program per block and stores that block's sum into a temporary tensor of partial sums, and a second kernel adds the partial sums into `out`. You may use a different plan, such as a single program that loops over the vector block by block, as long as `solve` keeps its signature and all the arithmetic happens inside `@triton.jit` kernels.

Programs run in parallel on a GPU, so two programs must never add into the same memory location.

## What the checker runs
| Case | Why it exists |
| --- | --- |
| n = 1 | A single element, so almost every lane is masked. |
| n = 777 | All ones, so the answer is the element count and a dropped or doubled element shows up directly. |
| n = 1000 | Does not divide evenly into blocks. |
| n = 4096 | Several full blocks. |
| n = 5000 | Full blocks followed by a partly used block. |

Real Triton leaves the masked lanes of a load undefined when `other=` is missing, and this checker fills them with NaN, so always pass `other=` when the masked lanes feed a reduction.

## Ideas you need
- `tl.sum(x, axis=0)` reduces a block to one value inside a program.
- Masked lanes must contribute the identity of the reduction, which is 0 for a sum, so pass `other=0.0` to `tl.load`.
- Programs cannot share a running total, so each one writes its own partial result to its own slot.
- A value that changes inside a loop in a Triton kernel must start as a tensor such as `tl.zeros((BLOCK,), dtype=tl.float32)`. Triton does not accept a plain Python number there.
- `tl.store(ptr, value)` with a scalar value writes a single element.

<details><summary>Hint</summary>

Give the first kernel a grid of `triton.cdiv(n, BLOCK)` programs and allocate the partial sums with `torch.empty` of that length. The second kernel can run as a single program with a loop that adds one block of partial sums at a time into a block shaped accumulator.

</details>

## Check it
`python3 check.py triton 04`

## Next
The same kernel is on TensorTonic as [Vector Sum Reduction in Triton](https://www.tensortonic.com/problems/triton-sum?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), where it is timed on real GPUs. The other reduction kernels are collected in the [Triton Kernels](https://www.tensortonic.com/study-plans/triton-basics?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) study plan.
