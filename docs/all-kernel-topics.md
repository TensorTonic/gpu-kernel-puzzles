# Every kernel topic, with reading and practice links

The 24 puzzles in this repository are a starting set. This page lists 49 kernel topics across seven stages, and each one links to an explanation where one exists and to practice problems on TensorTonic where you write the kernel in CUDA or Triton and it is checked and timed on real GPUs.

## Stage 1: Threads and Elementwise Kernels

Every kernel starts by working out which element each thread owns. This stage covers thread and block indexing, bounds checks and 2D grids, then applies them to the activation functions and dropout that run after nearly every layer.

| Topic | Read | Practice |
| --- | --- | --- |
| Thread and block indexing | [How to Learn CUDA: From C to Fused Kernels](https://www.tensortonic.com/guides/how-to-learn-cuda?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [Vector Addition as a CUDA Kernel](https://www.tensortonic.com/problems/vector-addition?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [Vector Addition in Triton](https://www.tensortonic.com/problems/triton-vector-addition?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Bounds checks and masks | [CUDA Practice Problems: A Learning Path](https://www.tensortonic.com/guides/cuda-practice-problems?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [Vector Subtraction as a CUDA Kernel](https://www.tensortonic.com/problems/vector-subtract?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [Masked Triton GELU Kernel](https://www.tensortonic.com/problems/cs336-l06-triton-masked-gelu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| 2D grids | | [Matrix Addition as a CUDA Kernel](https://www.tensortonic.com/problems/matrix-addition?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [Hadamard Product as a CUDA Kernel](https://www.tensortonic.com/problems/hadamard-product?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| ReLU and Leaky ReLU | | [ReLU as a CUDA Kernel](https://www.tensortonic.com/problems/relu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [ReLU in Triton](https://www.tensortonic.com/problems/triton-relu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Sigmoid and tanh | | [Sigmoid as a CUDA Kernel](https://www.tensortonic.com/problems/sigmoid?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [Tanh as a CUDA Kernel](https://www.tensortonic.com/problems/tanh?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| GELU | | [Exact GELU as a CUDA Kernel](https://www.tensortonic.com/problems/cuda-gelu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [GELU in Triton](https://www.tensortonic.com/problems/triton-gelu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| SiLU | | [Swish (SiLU) as a CUDA Kernel](https://www.tensortonic.com/problems/swish?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [SiLU in Triton](https://www.tensortonic.com/problems/triton-silu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Dropout | | [Dropout as a CUDA Kernel](https://www.tensortonic.com/problems/dropout?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [Dropout (Inverted Scaling) in Triton](https://www.tensortonic.com/problems/triton-dropout?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |

## Stage 2: Reductions

A reduction turns many values into one, so threads have to cooperate instead of working alone. This stage starts with a parallel sum and builds up to multi-block reductions, norms and statistics that later kernels depend on.

| Topic | Read | Practice |
| --- | --- | --- |
| Parallel sum | [CUDA Interview Questions for ML Engineers](https://www.tensortonic.com/guides/cuda-interview-questions?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [Sum of Array as a CUDA Kernel](https://www.tensortonic.com/problems/sum-of-array?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [Vector Sum Reduction in Triton](https://www.tensortonic.com/problems/triton-sum?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Max and min | | [Max of Array as a CUDA Kernel](https://www.tensortonic.com/problems/max-of-array?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [Vector Max Reduction in Triton](https://www.tensortonic.com/problems/triton-max?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Argmax and argmin | | [Argmax as a CUDA Kernel](https://www.tensortonic.com/problems/argmax?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [Argmin as a CUDA Kernel](https://www.tensortonic.com/problems/argmin?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Multi-block dot product | [Dot Product and Vector Norms: L1, L2 and Cosine](https://www.tensortonic.com/ml-math/linear-algebra/dot-norm?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [CUDA Dot Product: Multi-Block Reduction](https://www.tensortonic.com/problems/cuda-dot-product?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Vector norms | [Dot Product and Vector Norms: L1, L2 and Cosine](https://www.tensortonic.com/ml-math/linear-algebra/dot-norm?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [L2 Vector Norm in Triton](https://www.tensortonic.com/problems/triton-l2-norm?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [L2 Normalization as a CUDA Kernel](https://www.tensortonic.com/problems/l2-normalize?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| L1 normalization | | [L1 Normalization as a CUDA Kernel](https://www.tensortonic.com/problems/l1-normalize?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Cosine similarity | [Dot Product and Vector Norms: L1, L2 and Cosine](https://www.tensortonic.com/ml-math/linear-algebra/dot-norm?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [Cosine Similarity as a CUDA Kernel](https://www.tensortonic.com/problems/cuda-cosine-similarity?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Mean and variance | | [Mean and Variance as a CUDA Kernel](https://www.tensortonic.com/problems/mean-variance?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [Single-Pass Mean and Variance in Triton](https://www.tensortonic.com/problems/triton-mean-variance?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |

## Stage 3: Softmax and Normalization

Softmax and normalization layers run one reduction per row and then rescale that row. Getting them right means handling numerical stability, and getting them fast means reading each row from memory as few times as possible.

| Topic | Read | Practice |
| --- | --- | --- |
| Stable softmax | | [Softmax as a CUDA Kernel](https://www.tensortonic.com/problems/softmax?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [Fused Row-Wise Softmax in Triton](https://www.tensortonic.com/problems/triton-fused-softmax?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Row-wise LogSumExp | | [Row-Wise LogSumExp in Triton](https://www.tensortonic.com/problems/triton-logsumexp?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [Tiled Triton Row Sum](https://www.tensortonic.com/problems/cs336-l06-triton-tiled-row-sum?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Online softmax | [FlashAttention Explained: Tiling and Memory](https://www.tensortonic.com/llm-internals/flash-attention?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [Online Softmax Kernel in Triton](https://www.tensortonic.com/problems/triton-online-softmax?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Cross-entropy loss | [Cross-Entropy Loss: Formula and BCE vs MSE](https://www.tensortonic.com/ml-math/information-theory/cross-entropy?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [Cross-Entropy Loss as a CUDA Kernel](https://www.tensortonic.com/problems/cross-entropy?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [Cross Entropy Loss (Mean Reduction) in Triton](https://www.tensortonic.com/problems/triton-cross-entropy?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Layer normalization | | [Layer Normalization as a CUDA Kernel](https://www.tensortonic.com/problems/layer-norm?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [LayerNorm Forward in Triton](https://www.tensortonic.com/problems/triton-layernorm?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| RMS normalization | | [RMS Normalization as a CUDA Kernel](https://www.tensortonic.com/problems/rms-norm?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [RMSNorm Forward in Triton](https://www.tensortonic.com/problems/triton-rmsnorm?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| LayerNorm backward | | [LayerNorm Backward in Triton](https://www.tensortonic.com/problems/triton-layernorm-backward?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |

## Stage 4: Matrix Multiplication

Matrix multiplication is where most of the compute in a neural network goes. This stage moves from transposes and matrix-vector products to a naive matmul, then to shared-memory tiling and the launch tricks used in production Triton kernels.

| Topic | Read | Practice |
| --- | --- | --- |
| Matrix transpose | | [Matrix Transpose as a CUDA Kernel](https://www.tensortonic.com/problems/cuda-matrix-transpose?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [Tiled Transpose in Triton](https://www.tensortonic.com/problems/triton-transpose?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Outer product | [Matrix Multiplication for Deep Learning](https://www.tensortonic.com/ml-math/linear-algebra/matrix-multiplication?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [Outer Product as a CUDA Kernel](https://www.tensortonic.com/problems/outer-product?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Matrix-vector product | | [Matrix-Vector Multiplication as a CUDA Kernel](https://www.tensortonic.com/problems/gemv?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [GEMV: Matrix Vector Product in Triton](https://www.tensortonic.com/problems/triton-gemv?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Naive matrix multiplication | [Matrix Multiplication for Deep Learning](https://www.tensortonic.com/ml-math/linear-algebra/matrix-multiplication?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [Matrix Multiplication as a CUDA Kernel](https://www.tensortonic.com/problems/matrix-multiplication?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Shared-memory tiling | [How to Learn CUDA: From C to Fused Kernels](https://www.tensortonic.com/guides/how-to-learn-cuda?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [Tiled Matrix Multiplication as a CUDA Kernel](https://www.tensortonic.com/problems/tiled-matmul?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [Tiled Matrix Multiplication in Triton](https://www.tensortonic.com/problems/triton-matmul?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Block pointers | | [Block-Pointer Matmul in Triton](https://www.tensortonic.com/problems/triton-block-pointer-matmul?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Grouped launch order | | [Grouped Program-ID Matmul in Triton](https://www.tensortonic.com/problems/triton-grouped-matmul?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Split-K | | [Split-K Matmul in Triton](https://www.tensortonic.com/problems/triton-split-k-matmul?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Autotuning | | [Autotuned Matrix Multiplication in Triton](https://www.tensortonic.com/problems/triton-matmul-autotune?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |

## Stage 5: Convolution and Fusion

Convolutions slide a small filter over an input, which makes them a good exercise in reusing neighbouring data. Fusion combines several operations into one kernel so that intermediate results never go back to global memory.

| Topic | Read | Practice |
| --- | --- | --- |
| 1D convolution | | [1D Convolution as a CUDA Kernel](https://www.tensortonic.com/problems/conv-1d?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| 2D convolution | | [2D Convolution as a CUDA Kernel](https://www.tensortonic.com/problems/conv-2d?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| 3D convolution | | [3D Convolution as a CUDA Kernel](https://www.tensortonic.com/problems/conv-3d?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Max pooling | | [Max Pool 2D as a CUDA Kernel](https://www.tensortonic.com/problems/max-pool-2d?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Fused multiply-add | [How to Learn CUDA: From C to Fused Kernels](https://www.tensortonic.com/guides/how-to-learn-cuda?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [Fused Multiply-Add in Triton](https://www.tensortonic.com/problems/triton-fused-multiply-add?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Fused matmul, bias and ReLU | | [Fused Matmul + Bias + ReLU in Triton](https://www.tensortonic.com/problems/triton-fused-matmul-bias-relu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [Fused Tiled Matmul and ReLU](https://www.tensortonic.com/problems/cs336-l06-triton-matmul-relu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |

## Stage 6: Attention Kernels

Attention is the kernel that matters most for transformers, and it reuses almost everything from the earlier stages. This stage covers plain scaled dot-product attention, rotary embeddings and the KV cache, then the blockwise softmax that lets FlashAttention avoid storing the full score matrix.

| Topic | Read | Practice |
| --- | --- | --- |
| Scaled dot-product attention | [Attention in LLMs: Queries, Keys and Values Explained](https://www.tensortonic.com/llm-internals/attention-mechanism?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [Scaled Dot-Product Attention in CUDA](https://www.tensortonic.com/problems/scaled-dot-product-attention?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), [Scaled Dot-Product Attention in Triton](https://www.tensortonic.com/problems/triton-scaled-dot-product-attention?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Rotary position embedding | [RoPE: Rotary Position Embedding Explained](https://www.tensortonic.com/llm-internals/rope?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [Rotary Position Embedding in Triton](https://www.tensortonic.com/problems/triton-rope?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| KV cache append | [KV Cache in LLMs: How It Makes Inference Fast](https://www.tensortonic.com/llm-internals/kv-cache?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [KV Cache Append in Triton](https://www.tensortonic.com/problems/triton-kv-append?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Blockwise online softmax | [FlashAttention Explained: Tiling and Memory](https://www.tensortonic.com/llm-internals/flash-attention?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [Blockwise Online Softmax](https://www.tensortonic.com/problems/cs336-l05-blockwise-online-softmax?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| FlashAttention forward | [Write FlashAttention Step by Step](https://www.tensortonic.com/projects/flash-attention-from-scratch?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [FlashAttention Forward Kernel in Triton](https://www.tensortonic.com/problems/triton-flash-attention-fwd?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |

## Stage 7: Performance

A kernel that passes its tests can still be slow. This stage covers the memory access patterns, occupancy limits and measurements that explain why one correct kernel runs many times faster than another.

| Topic | Read | Practice |
| --- | --- | --- |
| Global memory coalescing | [How to Learn CUDA: From C to Fused Kernels](https://www.tensortonic.com/guides/how-to-learn-cuda?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [Global-Memory Coalescing Counter](https://www.tensortonic.com/problems/cs336-l05-global-memory-coalescing?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Shared memory bank conflicts | [CUDA Interview Questions for ML Engineers](https://www.tensortonic.com/guides/cuda-interview-questions?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [Shared-Memory Bank Conflict Analyzer](https://www.tensortonic.com/problems/cs336-l05-shared-memory-bank-conflicts?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Occupancy | [CUDA Interview Questions for ML Engineers](https://www.tensortonic.com/guides/cuda-interview-questions?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | [GPU Occupancy Calculator](https://www.tensortonic.com/problems/cs336-l05-gpu-occupancy-calculator?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Vectorized loads | | [Vectorized Vector Add in Triton](https://www.tensortonic.com/problems/triton-vectorized-load?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Kernel timeline utilization | | [Measure Kernel Timeline Utilization](https://www.tensortonic.com/problems/cs336-l18-kernel-timeline-utilization?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) |
| Benchmarking a kernel | [CUDA Practice Problems: A Learning Path](https://www.tensortonic.com/guides/cuda-practice-problems?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) | |
