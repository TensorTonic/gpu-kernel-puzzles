# 06. Multi-block dot product

The kernel multiplies two arrays element by element and adds up the products into a single number. Dot products are the building block of matrix multiplication, cosine similarity and attention scores, and this puzzle joins an elementwise map with a reduction across many blocks.

## Task

```cpp
extern "C" void solve(const float* a, const float* b, float* out, int n);
```

- `a` and `b` are input arrays of `n` floats.
- `out` has room for one float and must end up holding the sum of `a[i] * b[i]` over all `n` elements.
- Each thread computes one product and stores it in a `__shared__` array. The block then reduces that array as a tree, with `__syncthreads` between the levels.
- The arrays are longer than one block in most cases, so every block writes a partial result and the partial results are combined at the end.
- You write the grid and the launch yourself.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| n = 1 | One real product and 255 padding threads. |
| n = 255 | One thread in the block has no element and must contribute zero. |
| n = 257 | A second block that holds a single product. |
| n = 1024 | Four full blocks whose partial results must all be added. |
| n = 3000 | Many blocks plus a partly used block. |

The checker surrounds both inputs with very large guard values, so a product that is read from past the end of the arrays makes the result obviously wrong.

## A limit of the CPU checker

The CPU checker runs the threads of a kernel one after another unless the kernel calls `__syncthreads`, so it cannot observe a data race between threads that never synchronize. To cover the most common case, the checker rejects a kernel in this puzzle that uses neither `__syncthreads` nor an atomic, even when its output is right. Other races can still slip through here. The TensorTonic problem linked below runs your kernel on real hardware, where every race shows up.

## Ideas you need

- The map step and the reduce step can live in one kernel, with the product going straight into shared memory.
- A tree reduction with `__syncthreads` between levels gives one partial result per block.
- Blocks cannot see each other's shared memory, so partial results travel through an array in global memory.
- The final combine can be a short loop in `solve` or a second, smaller kernel launch.

<details><summary>Hint</summary>
This is the sum puzzle with a different value loaded into the cache. If n = 1024 fails while n = 255 passes, check that every block's partial result reaches the final total.
</details>

## Check it

`python3 check.py cuda 06`

## Next

The same kernel is timed on real GPUs at [Multi-block dot product on TensorTonic](https://www.tensortonic.com/problems/cuda-dot-product?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles). The math behind the operation is covered in [Dot product and norms](https://www.tensortonic.com/ml-math/linear-algebra/dot-norm?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles).
