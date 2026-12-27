# 09. Matrix transpose

The kernel writes the transpose of a matrix, so the element at row `r` and column `c` of the input lands at row `c` and column `r` of the output. Transposes appear whenever a framework reorders tensor axes, for example when the key matrix is flipped before the attention score product.

## Task

```cpp
extern "C" void solve(const float* a, float* out, int rows, int cols);
```

- `a` is a row-major matrix with `rows` rows and `cols` columns.
- `out` is a row-major matrix with `cols` rows and `rows` columns, and `out[c][r]` must equal `a[r][c]`.
- Use a 2D grid of 2D blocks with one thread per element.
- The matrix is usually not square and its sides are usually not multiples of the block size.
- You write the grid and the launch yourself, using `dim3` for both.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| 1 x 1 | A single element inside a full block. |
| 1 x 7 | A row vector becomes a column vector. |
| 5 x 3 | A matrix smaller than one block. |
| 33 x 70 | A wide matrix that needs several blocks in both directions, with partly used blocks on two edges. |
| 70 x 33 | The tall version of the same shape, which catches rows and columns that were swapped in the grid. |

A square matrix hides most indexing mistakes, because the row stride of the input and of the output are the same. Every case with more than one element is non-square for that reason.

## Ideas you need

- A `dim3` block and a `dim3` grid give each thread an x and a y coordinate.
- The global column comes from the x parts of `blockIdx`, `blockDim` and `threadIdx`, and the global row comes from the y parts.
- A row-major matrix stores element `[r][c]` at `r * width + c`, and the input and the output have different widths.
- The bounds test now has two conditions, one for each direction.

<details><summary>Hint</summary>
Write down the flat index of `a[r][c]` and of `out[c][r]` on paper for a 2 by 3 matrix before coding. The stride in the output index is the number of columns of the output, which is `rows`.
</details>

## Check it

`python3 check.py cuda 09`

## Next

The same kernel is timed on real GPUs at [Matrix transpose on TensorTonic](https://www.tensortonic.com/problems/cuda-matrix-transpose?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles). The guide [How to learn CUDA](https://www.tensortonic.com/guides/how-to-learn-cuda?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) explains where 2D indexing fits in the larger path.
