# 05. Max reduction

The kernel finds the largest element of a vector and writes it as a single number. A max reduction is the first step of a stable softmax and of max pooling, and it is a good test of whether masked lanes are handled correctly.

## Task
```python
def solve(x, out)
```

`x` is a contiguous float32 tensor with `n` elements and `out` is a float32 tensor with one element. After `solve` returns, `out[0]` must hold the maximum of `x`.

You write the kernel, the grid and the launch. The vector can be longer than one block. Lanes past the end of the vector must never win the comparison, even when every real value is negative.

## What the checker runs
| Case | Why it exists |
| --- | --- |
| n = 1 | A single negative element. |
| n = 1000 | Every value is negative, so a masked lane that reads as 0 gives the wrong answer. |
| n = 4096 | Several full blocks of mixed values. |
| n = 5000 | All negative, and the max is the last element of a partly used block. |
| n = 3000 | The max is the very first element. |

## Ideas you need
- The identity of a max reduction is negative infinity, and it belongs in `other=` for every masked load.
- The same identity is the right starting value for the running maximum.
- `tl.maximum` compares two blocks lane by lane, and `tl.max(x, axis=0)` reduces one block to a single value.
- A running value inside a loop must start as a tensor, for example `tl.full((BLOCK,), -float("inf"), dtype=tl.float32)`.

<details><summary>Hint</summary>

Keep a block shaped running maximum, fold each loaded block into it with `tl.maximum`, and reduce it to one value with `tl.max` only once at the end.

</details>

## Check it
`python3 check.py triton 05`

## Next
The same kernel is on TensorTonic as [Vector Max Reduction in Triton](https://www.tensortonic.com/problems/triton-max?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), where it is timed on real GPUs. The other reduction kernels are collected in the [Triton Kernels](https://www.tensortonic.com/study-plans/triton-basics?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) study plan.
