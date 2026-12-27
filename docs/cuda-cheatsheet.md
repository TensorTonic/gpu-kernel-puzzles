# CUDA cheat sheet for the puzzles

This page covers the CUDA syntax the puzzles use. The guide on [how to learn CUDA](https://www.tensortonic.com/guides/how-to-learn-cuda?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) explains the ideas behind it.

## The shape of a solution

```cuda
__global__ void my_kernel(const float* x, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = x[i] * 2.0f;
}

extern "C" void solve(const float* x, float* out, int n) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  my_kernel<<<blocks, threads>>>(x, out, n);
}
```

The checker calls `solve`. A `__global__` function is a kernel, and its body runs once for every thread.

## Finding your element

| Layout | Index |
| --- | --- |
| 1D | `int i = blockIdx.x * blockDim.x + threadIdx.x;` |
| 2D column | `int col = blockIdx.x * blockDim.x + threadIdx.x;` |
| 2D row | `int row = blockIdx.y * blockDim.y + threadIdx.y;` |
| Row-major element | `x[row * cols + col]` |

A 2D launch uses `dim3`, for example `dim3 block(16, 16); dim3 grid((cols + 15) / 16, (rows + 15) / 16);`.

## Rules that the test cases enforce

| Rule | Why |
| --- | --- |
| Test `i < n` before reading or writing | The last block usually has more threads than elements |
| A block holds at most 1024 threads | The launch is rejected otherwise |
| Write every output element | Outputs start as a sentinel, and untouched elements fail |
| Never write to an input | Inputs are compared after the run |

## Shared memory and synchronization

```cuda
__shared__ float cache[256];
cache[threadIdx.x] = value;
__syncthreads();
```

A `__shared__` array belongs to one block. Call `__syncthreads()` after a group of writes and before any thread reads what another thread wrote.

A tree reduction halves the number of active threads at each step, with a barrier between steps:

```cuda
for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
  if (threadIdx.x < stride) cache[threadIdx.x] += cache[threadIdx.x + stride];
  __syncthreads();
}
```

## Atomics and device memory

| Call | Use |
| --- | --- |
| `atomicAdd(&total, value)` | Add to a location that many threads share |
| `atomicMax(&best, value)` | Keep the largest value seen |
| `cudaMalloc(&buffer, bytes)` and `cudaFree(buffer)` | Temporary buffers such as one partial result per block |

## Math

Use the single precision functions: `expf`, `logf`, `sqrtf`, `erff`, `tanhf`, `fabsf`, `fmaxf` and `fminf`.

More practice in a set order is in the [CUDA Kernels study plan](https://www.tensortonic.com/study-plans/cuda-basics?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), and common interview questions are in the [CUDA interview questions guide](https://www.tensortonic.com/guides/cuda-interview-questions?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles).
