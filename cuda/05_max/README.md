# 05. Max of an array

The kernel finds the largest element of an array and returns it as a single number. A max reduction is the first step of a numerically stable softmax and of max pooling, and it has the same structure as a sum with a different combining rule.

## Task

```cpp
extern "C" void solve(const float* a, float* out, int n);
```

- `a` is an input array of `n` floats, with `n` at least 1. The values may all be negative.
- `out` has room for one float and must end up holding the largest element.
- Inside each block, load one element per thread into a `__shared__` array and reduce it as a tree, with `__syncthreads` between the levels.
- Each block produces one partial max. Combine the partial results in `solve`, or with a second kernel launch, and write the answer to `out[0]`.
- You write the grid and the launch yourself.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| n = 1, the value is -3.5 | One real element and 255 padding threads, and the answer is negative. |
| n = 255, every value negative | A single padding thread must not win the reduction. |
| n = 256 | Exactly one full block. |
| n = 1000, every value negative | Several blocks plus a partly used block, with no positive value anywhere. |
| n = 3000, the max is the last element | The winner sits in the partly used last block. |

## A limit of the CPU checker

The CPU checker runs the threads of a kernel one after another unless the kernel calls `__syncthreads`, so it cannot observe a data race between threads that never synchronize. To cover the most common case, the checker rejects a kernel in this puzzle that uses neither `__syncthreads` nor an atomic, even when its output is right. Other races can still slip through here. The TensorTonic problem linked below runs your kernel on real hardware, where every race shows up.

## Ideas you need

- Shared memory holds one candidate per thread, and a tree reduction keeps the larger of each pair.
- `__syncthreads` separates the levels of the tree so that no thread reads a slot that is still being updated.
- Threads past the end of the array need a padding value that can never be the largest.
- The identity element of a reduction depends on the operation, and zero is the identity for a sum only.

<details><summary>Hint</summary>
Ask what the padding threads should hold when every real value is below zero. Negative infinity loses to any float, and so does a copy of a real element such as `a[0]`.
</details>

## Check it

`python3 check.py cuda 05`

## Next

The same kernel is timed on real GPUs at [Max of an array on TensorTonic](https://www.tensortonic.com/problems/max-of-array?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles). More reductions to practice on are listed in [CUDA practice problems](https://www.tensortonic.com/guides/cuda-practice-problems?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles).
