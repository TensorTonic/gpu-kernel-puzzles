# 01. Vector addition

The kernel adds two float arrays element by element and writes the result to a third array. Every elementwise operation in a neural network, from residual connections to bias adds, has this shape, so it is the usual first CUDA kernel.

## Task

```cpp
extern "C" void solve(const float* a, const float* b, float* out, int n);
```

- `a` and `b` are input arrays of `n` floats.
- `out` has room for exactly `n` floats and must end up holding `a[i] + b[i]` at every index.
- Use one thread per element. The launch in `solve` is already written and uses blocks of 256 threads.
- The grid is rounded up to whole blocks, so some threads in the last block have no element. Those threads must not read or write anything.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| n = 1 | One element inside a block of 256 threads, so 255 threads must do nothing. |
| n = 1000 | The size is not a multiple of the block size. |
| n = 4096 | Sixteen full blocks with no spare threads. |
| n = 5000 | Full blocks followed by a partly used block. |

The checker places guard values on both sides of `out` and reports any write that lands outside the array.

## Ideas you need

- Each thread finds its own global index from `blockIdx.x`, `blockDim.x` and `threadIdx.x`.
- The number of blocks is `n / threads` rounded up, which launches more threads than there are elements.
- A bounds test keeps the extra threads away from memory that the array does not own.

<details><summary>Hint</summary>
The starter already computes the index and does the addition. Look at what happens when the index is `n` or larger.
</details>

## Check it

`python3 check.py cuda 01`

## Next

The same kernel is timed on real GPUs at [Vector addition on TensorTonic](https://www.tensortonic.com/problems/vector-addition?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles). For a wider map of what to study after this, read [How to learn CUDA](https://www.tensortonic.com/guides/how-to-learn-cuda?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles).
