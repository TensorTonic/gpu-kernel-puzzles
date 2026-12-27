# Frequently asked questions

## Which operating systems work?

macOS and Linux work with the system compiler. On Windows, use WSL, because the CUDA puzzles need clang or g++.

## Why does the checker need PyTorch if nothing runs on a GPU?

The Triton puzzles pass PyTorch tensors to your `solve` function, the same way a real Triton kernel is called. The CPU build of PyTorch is enough.

## The checker says no C++ compiler was found. What do I install?

On macOS, run `xcode-select --install`. On Ubuntu or WSL, run `sudo apt install g++`. You can also point the `CXX` environment variable at a compiler.

## My CUDA kernel passes here. Will it pass on a GPU?

It will if it has no data race. Threads that never call `__syncthreads` run one after another in the checker, so a race between them cannot show up here. Shared-memory code with `__syncthreads` runs on real threads and is checked more strictly. The linked TensorTonic problem for each puzzle runs your kernel on GPU hardware.

## My Triton kernel passes here. Will it compile with real Triton?

The stand-in only offers functions that real Triton has, and it enforces power-of-two block shapes and in-bounds memory access. Real Triton is stricter about types in a few places, so the final test is to run the kernel on a GPU.

## How do I see how fast my kernel is?

Speed can only be measured on a GPU. Each puzzle README links to the same kernel on TensorTonic, which times your submission against a reference on real hardware and shows the result per input size.

## Can I change the test cases?

Yes. Each puzzle has a `tests.py` that yields the cases, and adding one takes a few lines. See [CONTRIBUTING.md](../CONTRIBUTING.md).

## Why are there solutions for stage 1 only?

The first three puzzles in each language teach the mechanics, and seeing a finished kernel helps there. After that, working it out is the point. Each later puzzle has a hint, and the linked TensorTonic problem explains the kernel in full.

## Which puzzle should I do if I only have an hour?

Do vector addition in both languages, then the CUDA sum and the Triton softmax. Those four cover indexing, masking, shared memory and numerical stability.

## Where do I go after the 24 puzzles?

[all-kernel-topics.md](all-kernel-topics.md) lists 49 kernel topics with links, and the [CUDA Kernels](https://www.tensortonic.com/study-plans/cuda-basics?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) and [Triton Kernels](https://www.tensortonic.com/study-plans/triton-basics?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) study plans put them in order.
