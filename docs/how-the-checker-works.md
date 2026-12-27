# How the checker works

`python3 check.py` runs your kernel source on the CPU and compares its output with a NumPy reference. This page explains what is simulated, what is checked and where the limits are.

## One puzzle, one process

Each puzzle runs in its own Python process with a time limit of 120 seconds. A kernel that crashes or waits forever at a barrier is reported as an error for that puzzle, and the other puzzles still run.

## CUDA on a CPU

`checker/cuda_cpu/build.py` reads your `kernel.cu`, rewrites every `name<<<grid, block>>>(args)` launch into a function call, and compiles the file as C++17 with `checker/cuda_cpu/cuda_cpu.h` included first. The compiled library is cached in `.build/`, so a puzzle is only rebuilt when the file changes.

The header supplies the parts of CUDA the puzzles use.

| CUDA feature | What the checker does |
| --- | --- |
| `__global__`, `__device__`, `__host__` | Accepted and ignored, because everything runs on the host |
| `threadIdx`, `blockIdx`, `blockDim`, `gridDim` | Set for every thread before the kernel body runs |
| `dim3` | Supported, so 1D, 2D and 3D grids and blocks work |
| `kernel<<<grid, block>>>(...)` | Runs the body once per thread of every block |
| `__shared__` arrays | One array per block, shared by the threads of that block |
| `__syncthreads()` | A real barrier between real threads |
| `atomicAdd`, `atomicMax`, `atomicMin`, `atomicExch` | Supported for `int`, `unsigned int`, `float` and `double` |
| `cudaMalloc`, `cudaFree`, `cudaMemcpy`, `cudaMemset` | Backed by host memory |

A launch with more than 1024 threads in a block is rejected, as it is on a GPU.

A kernel that never calls `__syncthreads` runs its threads one after another, which is fast and deterministic. A kernel that does call it runs each block with one operating system thread per GPU thread, and every `__syncthreads` call waits until all threads of the block that are still running have arrived. Blocks run one at a time.

## Triton on a CPU

The checker registers its own `triton` and `triton.language` modules before it imports your `kernel.py`, so the file uses the same imports as real Triton code. `@triton.jit` wraps your function, and `kernel[grid](...)` calls it once for every program in the grid with `tl.program_id` set.

Tensors passed to a kernel become pointers into their flat memory. `pointer + offsets` builds a block of addresses, and `tl.load` and `tl.store` read and write those addresses.

| Triton rule | What the checker does |
| --- | --- |
| Loads and stores must stay in bounds | An active lane outside the tensor raises an error that names the tensor and the index |
| `mask=` skips lanes | Masked lanes are not read or written. A masked load returns `other`, and NaN when `other` is not given, because real Triton leaves those lanes undefined |
| Block shapes are powers of two | `tl.arange`, `tl.zeros` and `tl.full` reject other sizes |
| `tl.dot` takes 2D blocks | Other shapes are rejected |
| Kernels are launched with a grid | Calling a kernel without `[grid]` is rejected |

The supported functions are listed in [triton-cheatsheet.md](triton-cheatsheet.md). Functions that real Triton does not have are left out on purpose, so a kernel that passes here uses only the real API.

## Guarded memory

Every output buffer is filled with a sentinel value before your code runs. If an element still holds the sentinel afterward, the checker reports the first index that was never written. For CUDA, each buffer also sits between two guard regions of 4096 elements, and a changed guard is reported as a write outside the buffer. Input buffers are compared with a copy after the run.

Results are compared with a tolerance that each puzzle sets in `tests.py`. A failure names the first wrong index, the value you produced, the expected value and how many elements were wrong.

## What the checker cannot tell you

The checker measures correctness. It does not measure time, so a PASS says nothing about how fast a kernel is on a GPU.

CUDA threads that never synchronize run one after another here. A data race, such as many threads adding into the same output element without an atomic, can therefore produce the right answer on the CPU and the wrong one on a GPU. The reduction puzzles ask for a shared-memory reduction for this reason.

Floating point results can differ slightly between a CPU and a GPU, which is why comparisons use a tolerance.

To see timings, races and real memory behavior, run the same kernel on [TensorTonic](https://www.tensortonic.com/study-plans/cuda-basics?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), where every puzzle in this repository exists as a problem that executes on GPU hardware.
