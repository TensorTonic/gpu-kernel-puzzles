# 04. Sum of an array

The kernel adds up every element of an array and returns a single number. Reductions like this sit behind loss values, means, norms and the denominators of softmax, and they are the first place where GPU threads have to cooperate instead of working alone.

## Task

```cpp
extern "C" void solve(const float* a, float* out, int n);
```

- `a` is an input array of `n` floats.
- `out` has room for one float and must end up holding the sum of all `n` elements.
- Inside each block, load one element per thread into a `__shared__` array and reduce it as a tree, with `__syncthreads` between the levels.
- Each block produces one partial sum. Combine the partial sums in `solve`, or with a second kernel launch, and write the total to `out[0]`.
- You write the grid and the launch yourself in this puzzle.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| n = 1 | One real element and 255 padding threads. |
| n = 255 | One thread in the block has no element and must contribute zero. |
| n = 256 | Exactly one full block. |
| n = 257 | A second block that holds a single element. |
| n = 3000 | Many blocks plus a partly used block, so the partial sums must all be combined. |

The checker surrounds `a` with very large guard values, so a thread that reads past the end of the array turns the sum into an obviously wrong number.

## A limit of the CPU checker

The CPU checker runs the threads of a kernel one after another unless the kernel calls `__syncthreads`, so it cannot observe a data race between threads that never synchronize. To cover the most common case, the checker rejects a kernel in this puzzle that uses neither `__syncthreads` nor an atomic, even when its output is right. Other races can still slip through here. The TensorTonic problem linked below runs your kernel on real hardware, where every race shows up.

## Ideas you need

- Shared memory is visible to every thread in one block and to no other block.
- A tree reduction halves the number of active threads at every level, so 256 values need eight levels.
- `__syncthreads` is a barrier that makes every thread in the block finish one level before any thread starts the next.
- Threads past the end of the array still take part in the tree, so they need a value that does not change the sum.

<details><summary>Hint</summary>
Start with a stride of half the block size. Every thread whose index is below the stride adds in the value that sits one stride above it, then the stride is halved. When the stride reaches zero, slot 0 holds the block total.
</details>

## Check it

`python3 check.py cuda 04`

## Next

The same kernel is timed on real GPUs at [Sum of an array on TensorTonic](https://www.tensortonic.com/problems/sum-of-array?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles). Reductions are a regular topic in [CUDA interview questions](https://www.tensortonic.com/guides/cuda-interview-questions?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles).
