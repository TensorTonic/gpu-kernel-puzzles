![GPU Kernel Puzzles](images/banner.svg)

<div align="center">

# GPU Kernel Puzzles

![Puzzles](https://img.shields.io/badge/puzzles-24-1fc16b) ![CUDA](https://img.shields.io/badge/CUDA-12-1fc16b) ![Triton](https://img.shields.io/badge/Triton-12-1fc16b) ![GPU](https://img.shields.io/badge/GPU-not%20needed-0a0a0a) ![Python](https://img.shields.io/badge/python-3.9%2B-lightgrey) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

**[Quick start](#quick-start)** · **[The puzzles](#the-puzzles)** · **[How the checker works](#how-the-checker-works-without-a-gpu)** · **[FAQ](#faq)**

</div>

GPU Kernel Puzzles is a set of 24 exercises for practicing CUDA and Triton kernel programming without a GPU. You write the kernel, run one command, and a checker on your laptop tells you which test cases pass and why the others fail.

The puzzles are the operations that machine learning models are built from. They start with vector addition and ReLU, move through reductions, softmax, normalization and matrix multiplication, and end with a FlashAttention forward pass. Every puzzle exists in the same form on [TensorTonic](https://www.tensortonic.com/study-plans/cuda-basics?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), where your kernel runs on real GPUs and is timed against a reference.

![The checker running in a terminal](images/checker.svg)

## Table of Contents

- [Quick start](#quick-start)
- [The puzzles](#the-puzzles)
- [What a puzzle looks like](#what-a-puzzle-looks-like)
- [How the checker works without a GPU](#how-the-checker-works-without-a-gpu)
- [Repository layout](#repository-layout)
- [Who this is for](#who-this-is-for)
- [FAQ](#faq)
- [Where to go next](#where-to-go-next)
- [Contributing](#contributing)

## Quick start

You need Python 3.9 or newer and a C++ compiler (clang or g++) for the CUDA puzzles. You do not need an NVIDIA GPU, the CUDA toolkit or a Triton install.

```bash
git clone https://github.com/TensorTonic/gpu-kernel-puzzles.git
cd gpu-kernel-puzzles
pip install -r requirements.txt
```

See every puzzle and your progress:

```bash
python3 check.py
```

Open `triton/01_vector_add/kernel.py` or `cuda/01_vector_add/kernel.cu`, fill in the kernel, and check it:

```bash
python3 check.py triton 01
python3 check.py cuda 01
```

| Command | What it does |
| --- | --- |
| `python3 check.py` | Runs all 24 puzzles and prints PASS, FAIL or TODO for each |
| `python3 check.py cuda` | Runs the 12 CUDA puzzles |
| `python3 check.py triton 07` | Runs one puzzle and prints every test case |
| `python3 check.py list` | Lists the puzzles |
| `python3 check.py --solutions` | Checks the reference solutions that ship with stage 1 |

## The puzzles

![Five stages, 24 puzzles](images/roadmap.svg)

Each row is one puzzle. The Open column goes to the puzzle folder in this repository, and the last column goes to the same kernel on TensorTonic, where it is timed on real GPUs.

### Stage 1: Elementwise kernels

Every kernel starts by working out which element each thread or program owns. These puzzles cover indexing, bounds checks and masks, and they ship with reference solutions.

| Puzzle | Language | Open | Run it on a real GPU |
| --- | --- | --- | --- |
| Vector addition | CUDA | [cuda/01_vector_add](cuda/01_vector_add) | [TensorTonic problem](https://www.tensortonic.com/problems/vector-addition?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| ReLU | CUDA | [cuda/02_relu](cuda/02_relu) | [TensorTonic problem](https://www.tensortonic.com/problems/relu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Exact GELU | CUDA | [cuda/03_gelu](cuda/03_gelu) | [TensorTonic problem](https://www.tensortonic.com/problems/cuda-gelu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Vector addition | Triton | [triton/01_vector_add](triton/01_vector_add) | [TensorTonic problem](https://www.tensortonic.com/problems/triton-vector-addition?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| ReLU | Triton | [triton/02_relu](triton/02_relu) | [TensorTonic problem](https://www.tensortonic.com/problems/triton-relu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| GELU | Triton | [triton/03_gelu](triton/03_gelu) | [TensorTonic problem](https://www.tensortonic.com/problems/triton-gelu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |

### Stage 2: Reductions

A reduction turns many values into one, so threads have to cooperate. You will write tree reductions in shared memory in CUDA and blocked reductions in Triton.

| Puzzle | Language | Open | Run it on a real GPU |
| --- | --- | --- | --- |
| Sum of an array | CUDA | [cuda/04_sum](cuda/04_sum) | [TensorTonic problem](https://www.tensortonic.com/problems/sum-of-array?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Max of an array | CUDA | [cuda/05_max](cuda/05_max) | [TensorTonic problem](https://www.tensortonic.com/problems/max-of-array?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Multi-block dot product | CUDA | [cuda/06_dot_product](cuda/06_dot_product) | [TensorTonic problem](https://www.tensortonic.com/problems/cuda-dot-product?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Sum reduction | Triton | [triton/04_sum](triton/04_sum) | [TensorTonic problem](https://www.tensortonic.com/problems/triton-sum?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Max reduction | Triton | [triton/05_max](triton/05_max) | [TensorTonic problem](https://www.tensortonic.com/problems/triton-max?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| L2 norm | Triton | [triton/06_l2_norm](triton/06_l2_norm) | [TensorTonic problem](https://www.tensortonic.com/problems/triton-l2-norm?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |

### Stage 3: Softmax and normalization

These kernels run one reduction per row and then rescale the row. The test cases include logits near 1000, so a softmax that skips the max subtraction returns NaN and fails.

| Puzzle | Language | Open | Run it on a real GPU |
| --- | --- | --- | --- |
| Row-wise softmax | CUDA | [cuda/07_softmax](cuda/07_softmax) | [TensorTonic problem](https://www.tensortonic.com/problems/softmax?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Layer normalization | CUDA | [cuda/08_layer_norm](cuda/08_layer_norm) | [TensorTonic problem](https://www.tensortonic.com/problems/layer-norm?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Fused row-wise softmax | Triton | [triton/07_softmax](triton/07_softmax) | [TensorTonic problem](https://www.tensortonic.com/problems/triton-fused-softmax?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| RMSNorm | Triton | [triton/08_rms_norm](triton/08_rms_norm) | [TensorTonic problem](https://www.tensortonic.com/problems/triton-rmsnorm?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |

### Stage 4: Matrix multiplication

Matrix multiplication is where most of the compute in a neural network goes. This stage goes from a transpose on a 2D grid to shared-memory tiles in CUDA, and from block matmul to a fused linear layer in Triton.

| Puzzle | Language | Open | Run it on a real GPU |
| --- | --- | --- | --- |
| Matrix transpose | CUDA | [cuda/09_transpose](cuda/09_transpose) | [TensorTonic problem](https://www.tensortonic.com/problems/cuda-matrix-transpose?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Matrix multiplication | CUDA | [cuda/10_matmul](cuda/10_matmul) | [TensorTonic problem](https://www.tensortonic.com/problems/matrix-multiplication?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Tiled matrix multiplication | CUDA | [cuda/11_tiled_matmul](cuda/11_tiled_matmul) | [TensorTonic problem](https://www.tensortonic.com/problems/tiled-matmul?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Tiled matrix multiplication | Triton | [triton/09_matmul](triton/09_matmul) | [TensorTonic problem](https://www.tensortonic.com/problems/triton-matmul?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Fused matmul, bias and ReLU | Triton | [triton/10_fused_linear_relu](triton/10_fused_linear_relu) | [TensorTonic problem](https://www.tensortonic.com/problems/triton-fused-matmul-bias-relu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |

### Stage 5: Attention

Attention reuses everything from the earlier stages. The CUDA puzzle is scaled dot-product attention, and the Triton puzzles build up to the FlashAttention forward pass, which never stores the full score matrix.

| Puzzle | Language | Open | Run it on a real GPU |
| --- | --- | --- | --- |
| Scaled dot-product attention | CUDA | [cuda/12_attention](cuda/12_attention) | [TensorTonic problem](https://www.tensortonic.com/problems/scaled-dot-product-attention?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Online softmax | Triton | [triton/11_online_softmax](triton/11_online_softmax) | [TensorTonic problem](https://www.tensortonic.com/problems/triton-online-softmax?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| FlashAttention forward | Triton | [triton/12_flash_attention](triton/12_flash_attention) | [TensorTonic problem](https://www.tensortonic.com/problems/triton-flash-attention-fwd?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |

The 24 puzzles are a starting set. [docs/all-kernel-topics.md](docs/all-kernel-topics.md) lists 49 kernel topics with reading and practice links for each, including convolutions, split-K matmul, autotuning and memory coalescing.

## What a puzzle looks like

Every puzzle folder holds three files. `README.md` states the task, `tests.py` holds the test cases, and `kernel.cu` or `kernel.py` is the file you edit. This is the CUDA starter for the first puzzle:

```cuda
__global__ void add_kernel(const float* a, const float* b, float* out, int n) {
  // TODO: this kernel has a bug. Run the checker to find it.
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = a[i] + b[i];
}

extern "C" void solve(const float* a, const float* b, float* out, int n) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  add_kernel<<<blocks, threads>>>(a, b, out, n);
}
```

It compiles and runs, and it has the most common bug in GPU programming. The last block has more threads than there are elements left, so those threads write past the end of the array. The checker reports it:

```text
cuda/01_vector_add  Vector addition
  FAIL  n = 1 (a single element)
        wrote outside the output buffer. Check the bounds test, for example if (i < n).
  FAIL  n = 1000 (not a multiple of the block size)
        wrote outside the output buffer. Check the bounds test, for example if (i < n).
  PASS  n = 4096 (several full blocks)   [4096 threads]
  1 of 4 cases passed
```

The Triton version of the same puzzle fails for the same reason, and the checker names the tensor and the index that was read out of bounds.

## How the checker works without a GPU

![How the checker runs a kernel without a GPU](images/how-it-works.svg)

The checker runs your real kernel source on the CPU. Nothing is rewritten by hand and nothing is mocked per puzzle.

For CUDA, your `kernel.cu` is compiled as C++ with a small header that supplies `threadIdx`, `blockIdx`, `blockDim`, `gridDim`, `__shared__`, `__syncthreads`, the atomics and the `<<<grid, block>>>` launch. The kernel body runs once for every thread of every block. When a kernel calls `__syncthreads`, each GPU thread becomes a real CPU thread and the barrier is a real barrier, so shared-memory tiles and tree reductions behave as they do on a GPU.

For Triton, the checker provides the `triton` and `triton.language` modules backed by NumPy. Your `@triton.jit` function runs once per program in the launch grid. Every `tl.load` and `tl.store` is bounds-checked, and block shapes must be powers of two, as they must be in Triton.

Memory is guarded on both sides. Output buffers start filled with a sentinel so untouched elements are reported, canaries around each buffer catch writes past the end, and inputs are compared after the run.

The checker tests correctness and says nothing about speed. A kernel that passes here can still be slow on a GPU, and a CUDA kernel with a data race between threads that never synchronize can pass here and fail on real hardware. Timing, races and real memory behavior are what the same problem on TensorTonic checks, on GPUs from a T4 to an H200. The details are in [docs/how-the-checker-works.md](docs/how-the-checker-works.md).

## Repository layout

```text
gpu-kernel-puzzles/
├── check.py                  the one command you run
├── cuda/                     12 CUDA puzzles
│   └── 01_vector_add/
│       ├── README.md         the task, the cases and a hint
│       ├── kernel.cu         the file you edit
│       └── tests.py          the test cases
├── triton/                   12 Triton puzzles, same layout with kernel.py
├── solutions/                reference solutions for stage 1
├── checker/
│   ├── cuda_cpu/             the header and build step that run CUDA on a CPU
│   ├── triton_cpu/           the NumPy stand-in for triton and triton.language
│   ├── run_one.py            runs one puzzle with guarded memory
│   └── cli.py                the command line
├── docs/
│   ├── how-the-checker-works.md
│   ├── cuda-cheatsheet.md
│   ├── triton-cheatsheet.md
│   ├── faq.md
│   └── all-kernel-topics.md  49 topics with reading and practice links
└── images/
```

## Who this is for

These puzzles are for anyone who uses PyTorch and wants to know what happens on the GPU when a layer runs.

- If you are a **student**, do the stages in order and solve each puzzle in both languages.
- If you are **preparing for interviews** for inference, GPU performance or ML systems roles, the reductions, softmax, tiled matmul and attention puzzles cover most of the kernel questions that come up. The [CUDA interview questions](https://www.tensortonic.com/guides/cuda-interview-questions?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) guide lists them.
- If you already **work in ML**, start with the kernels you have only ever called from a library.

You need Python and a little C. The two cheat sheets, [docs/cuda-cheatsheet.md](docs/cuda-cheatsheet.md) and [docs/triton-cheatsheet.md](docs/triton-cheatsheet.md), cover the syntax the puzzles use.

## FAQ

### Can I learn CUDA without an NVIDIA GPU?

Yes. The indexing, bounds, shared memory and synchronization that make up most of CUDA programming can be practiced on any laptop with this repository, because the checker runs your kernel source on the CPU. When you want real timings, the same kernels run on real GPUs in the browser on [TensorTonic](https://www.tensortonic.com/study-plans/cuda-basics?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), so you still do not need your own hardware.

### Do I need to install the CUDA toolkit or Triton?

No. You need Python, NumPy, PyTorch (the CPU build is enough) and a C++ compiler. The checker supplies its own stand-ins for both.

### Should I start with CUDA or Triton?

Start with CUDA if you want to see threads, blocks and shared memory directly. Start with Triton if you write PyTorch every day and want to get to fused kernels quickly. Doing each puzzle in both shows what Triton handles for you. The guides on [how to learn CUDA](https://www.tensortonic.com/guides/how-to-learn-cuda?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) and [how to learn Triton](https://www.tensortonic.com/guides/how-to-learn-triton?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) go deeper on the order.

### Does a PASS mean my kernel is fast?

No. A PASS means the kernel is correct on every test case. Speed depends on memory access patterns, occupancy and fusion, and you can only measure those on a GPU.

### Where are the solutions?

Stage 1 has reference solutions in [solutions/](solutions). For the later puzzles, each puzzle README has a hint, and the linked TensorTonic problem has the full explanation.

More questions are answered in [docs/faq.md](docs/faq.md).

## Where to go next

Once these puzzles pass, the [CUDA Kernels](https://www.tensortonic.com/study-plans/cuda-basics?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) and [Triton Kernels](https://www.tensortonic.com/study-plans/triton-basics?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) study plans continue with more kernels in a set order, each timed on real GPUs. The [CUDA practice problems](https://www.tensortonic.com/guides/cuda-practice-problems?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) guide lays out a learning path, the [Inference Engineering](https://www.tensortonic.com/guides/inference-engineering?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) guide shows where these kernels fit in serving large language models, and [Write FlashAttention Step by Step](https://www.tensortonic.com/projects/flash-attention-from-scratch?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) turns the last puzzle into a full project.

## Contributing

Bug reports and new puzzles are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how a puzzle is structured and how to test one.

## License

MIT
