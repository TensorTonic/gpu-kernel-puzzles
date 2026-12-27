# 09. Tiled matrix multiplication

The kernel multiplies two matrices and writes the product. Each program computes one tile of the output by walking along the shared dimension in blocks and accumulating small block products. Matrix multiplication is where most of the compute in a neural network goes, since every linear layer and every attention score is one.

## Task
```python
def solve(a, b, c)
```

`a` has shape `(M, K)`, `b` has shape `(K, N)` and `c` has shape `(M, N)`. All three are contiguous float32 tensors. After `solve` returns, `c` must equal `a @ b`.

You write the kernel, the block sizes, the grid and the launch. Use a 2D grid in which program `(i, j)` owns the tile of `c` that starts at row `i * BLOCK_M` and column `j * BLOCK_N`. Inside the program, loop over `K` in steps of `BLOCK_K` and combine the loaded blocks with `tl.dot`. None of `M`, `K` and `N` has to be a multiple of a block size.

## What the checker runs
| Case | Why it exists |
| --- | --- |
| (1 x 1) @ (1 x 1) | A single element, so nearly every lane of every block is masked. |
| (5 x 7) @ (7 x 3) | Everything fits inside one block with padding on all sides. |
| (64 x 64) @ (64 x 64) | Every size is a multiple of the usual block sizes. |
| (33 x 50) @ (50 x 40) | No size is a multiple of the block, so all three masks matter. |
| (70 x 129) @ (129 x 17) | A long loop over K that ends with a single leftover column. |

## Ideas you need
- A 2D block of pointers comes from broadcasting row offsets `offs_m[:, None]` against column offsets `offs_k[None, :]`.
- A row-major matrix stores element `(r, c)` at `r * number_of_columns + c`, and the stride is different for `a`, `b` and `c`.
- `tl.dot` multiplies two 2D blocks, and the accumulator keeps the running tile across the loop over `K`.
- Masked lanes of `a` and `b` must load as 0 so that padding adds nothing to the product.
- The grid has `triton.cdiv(M, BLOCK_M)` by `triton.cdiv(N, BLOCK_N)` programs.

<details><summary>Hint</summary>

Build each 2D mask from two 1D comparisons joined with `&`, for example `(offs_m[:, None] < M) & (offs_k[None, :] < K)`. Triton versions differ on the smallest block that `tl.dot` accepts, and block sizes of 16 or more work on all of them.

</details>

## Check it
`python3 check.py triton 09`

## Next
The same kernel is on TensorTonic as [Tiled Matrix Multiplication in Triton](https://www.tensortonic.com/problems/triton-matmul?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), where it is timed on real GPUs. [Matrix Multiplication for Deep Learning](https://www.tensortonic.com/ml-math/linear-algebra/matrix-multiplication?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) explains the product this kernel computes.
