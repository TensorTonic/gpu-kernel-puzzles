# 11. Tiled matrix multiplication

The kernel computes the same matrix product as the previous puzzle, and this time each block first copies small square tiles of the inputs into shared memory and multiplies from there. Tiling cuts the number of slow global memory reads by the tile width, and it is the idea behind every fast matrix multiplication on a GPU.

## Task

```cpp
extern "C" void solve(const float* a, const float* b, float* c, int m, int k, int n);
```

- `a` is row-major with `m` rows and `k` columns, `b` is row-major with `k` rows and `n` columns, and `c` is row-major with `m` rows and `n` columns.
- `c[i][j]` must equal the sum over `p` of `a[i][p] * b[p][j]`.
- Use blocks of `TILE` by `TILE` threads, where `TILE` is 16 in the starter. Each block owns one tile of `c`.
- For every step along `k`, the block loads one tile of `a` and one tile of `b` into `__shared__` arrays, calls `__syncthreads`, and adds the partial products from shared memory.
- None of `m`, `k` and `n` has to be a multiple of `TILE`, so tiles on the edges are only partly inside the matrices.
- You write the grid and the launch yourself.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| 1 x 1 times 1 x 1 | Three scalars inside one mostly empty tile. |
| 5 x 3 times 3 x 7 | Every matrix is smaller than one tile. |
| 16 x 16 times 16 x 16 | Exactly one full tile in every dimension. |
| 19 x 21 times 21 x 18 | Each dimension runs three to five elements past a tile, so the second tile along `k` is mostly outside the matrices. |
| 33 x 50 times 50 x 40 | Several tiles in every direction, with no size a multiple of 16. |

The checker compares the output and also requires `__shared__` and `__syncthreads` to appear in the file, so repeating the previous puzzle does not pass. The benefit of tiling only shows up as speed on a real GPU. Each case stays small because the CPU checker starts one OS thread for every GPU thread when the file calls `__syncthreads`.

## Ideas you need

- A thread's position inside the block selects which element of each tile it loads, and one load per thread fills both tiles.
- The first barrier makes sure both tiles are complete before any thread reads them.
- The second barrier makes sure every thread has finished reading before the next load overwrites the tiles.
- Tile elements that fall outside `a` or `b` must hold zero, because shared memory keeps whatever the previous step left there.
- Threads outside `c` still help load the tiles and only skip the final write.

<details><summary>Hint</summary>
Keep the bounds test away from the top of the kernel. A thread that returns early stops loading its tile element, and the threads that depend on that element read stale data.
</details>

## Check it

`python3 check.py cuda 11`

## Next

The same kernel is timed on real GPUs at [Tiled matrix multiplication on TensorTonic](https://www.tensortonic.com/problems/tiled-matmul?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles). Tiling and shared memory come up often in [CUDA interview questions](https://www.tensortonic.com/guides/cuda-interview-questions?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles).
