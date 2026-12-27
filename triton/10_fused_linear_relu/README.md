# 10. Fused matmul, bias and ReLU

The kernel computes a full linear layer with its activation, `relu(x @ w + bias)`, in a single pass. Fusing the three steps means the product never travels to memory and back between them, which is how real inference kernels save time on a layer that is otherwise limited by memory traffic.

## Task
```python
def solve(x, w, bias, out)
```

`x` has shape `(M, K)`, `w` has shape `(K, N)`, `bias` has `N` elements and `out` has shape `(M, N)`. All are contiguous float32 tensors. After `solve` returns,

```
out = relu(x @ w + bias)
```

where the bias is added to every row. You write the kernel, the block sizes, the grid and the launch. Each program computes one tile of the output with a loop of `tl.dot` calls, then adds the bias and applies ReLU before its single store. No intermediate tensor may be allocated.

## What the checker runs
| Case | Why it exists |
| --- | --- |
| (1 x 1) @ (1 x 1) | A single element. |
| (5 x 7) @ (7 x 3) | Everything fits inside one block with padding on all sides. |
| (64 x 64) @ (64 x 64) | Every size is a multiple of the usual block sizes. |
| (33 x 50) @ (50 x 40) | No size is a multiple of the block. |
| (20 x 24) @ (24 x 37) | A small product with a bias of 3 or -3 per column, so the bias decides which outputs are zero. |

## Ideas you need
- The tile accumulation is the same as in tiled matrix multiplication.
- The bias is a 1D block indexed by the column offsets, and `bias[None, :]` broadcasts it across the rows of the tile.
- ReLU is applied to the accumulator while it is still in registers, after the bias has been added.
- One masked store at the end is the only write the program makes.

<details><summary>Hint</summary>

Start from your solution to puzzle 09. The new work is one masked load for the bias and one `tl.maximum` between the loop and the store.

</details>

## Check it
`python3 check.py triton 10`

## Next
The same kernel is on TensorTonic as [Fused Matmul + Bias + ReLU in Triton](https://www.tensortonic.com/problems/triton-fused-matmul-bias-relu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), where it is timed on real GPUs. [How to Learn Triton](https://www.tensortonic.com/guides/how-to-learn-triton?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) discusses why fused kernels are worth writing.
