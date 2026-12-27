# 03. GELU

The kernel applies the exact GELU activation, `0.5 * x * (1 + erf(x / sqrt(2)))`, to every element. GELU is the activation inside the feed-forward block of most transformers, so it runs once per layer on every token.

## Task
```python
def solve(x, out)
```

`x` and `out` are contiguous float32 tensors with `n` elements each. After `solve` returns, `out[i]` must equal the exact GELU of `x[i]`.

The launch code is given and the whole kernel body is yours. Use `tl.erf` for the error function. The tanh and sigmoid approximations of GELU differ from the exact form by more than the tolerance of `1e-5`, so they fail the checker.

## What the checker runs
| Case | Why it exists |
| --- | --- |
| n = 1 | A single negative element. |
| n = 9 | Zero and both tails, where GELU approaches 0 on the left and x on the right. |
| n = 1000 | Shorter than one block, so the tail must be masked. |
| n = 5000 | Full blocks followed by a partly used block. |

## Ideas you need
- Offsets and a mask work exactly as they did in vector addition and ReLU.
- `tl.erf` evaluates the error function on a whole block.
- Constants such as `1 / sqrt(2)` can be written as plain Python floats inside the kernel.
- Several operations on the same block fuse into one kernel, so the data is read once and written once.

<details><summary>Hint</summary>

Write the constant `0.7071067811865476` for `1 / sqrt(2)` and multiply `x` by it before calling `tl.erf`.

</details>

## Check it
`python3 check.py triton 03`

## Next
The same kernel is on TensorTonic as [GELU in Triton](https://www.tensortonic.com/problems/triton-gelu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), where it is timed on real GPUs. [How to Learn Triton](https://www.tensortonic.com/guides/how-to-learn-triton?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) shows how elementwise kernels like this one are put together.
