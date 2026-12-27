# 02. ReLU

The kernel applies the rectified linear unit to every element of an array, which means negative values become zero and everything else passes through unchanged. ReLU is the most common activation function in deep networks and it runs after almost every convolution or linear layer in classic architectures.

## Task

```cpp
extern "C" void solve(const float* x, float* out, int n);
```

- `x` is an input array of `n` floats.
- `out` has room for exactly `n` floats and must end up holding `max(x[i], 0)` at every index.
- Use one thread per element. The launch in `solve` is already written and uses blocks of 256 threads.
- Every element of `out` must be written, including the ones whose result is zero.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| n = 1 | One element inside a block of 256 threads. |
| n = 1000 | The size is not a multiple of the block size. |
| n = 4096 | Sixteen full blocks with no spare threads. |
| n = 5000 | Full blocks followed by a partly used block. |
| n = 300, every value negative | The whole output is zero, which catches a kernel that only writes the positive elements. |

The output buffer starts out filled with a marker value, so the checker can tell you which index was never written.

## Ideas you need

- Each thread finds its own global index from `blockIdx.x`, `blockDim.x` and `threadIdx.x`.
- The last block usually has threads with no element, and a bounds test keeps them from touching memory.
- A thread owns one output slot and writes it unconditionally, whatever the sign of the input.

<details><summary>Hint</summary>
A conditional expression or `fmaxf` gives the result in one line. The bounds test is the same one you wrote for vector addition.
</details>

## Check it

`python3 check.py cuda 02`

## Next

The same kernel is timed on real GPUs at [ReLU on TensorTonic](https://www.tensortonic.com/problems/relu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles). The [CUDA basics study plan](https://www.tensortonic.com/study-plans/cuda-basics?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) lists the elementwise kernels that follow this one.
