#include <cuda_runtime.h>

__global__ void relu_kernel(const float* x, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  // TODO: write max(x[i], 0) to out[i], but only when i is inside the array
}

extern "C" void solve(const float* x, float* out, int n) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  relu_kernel<<<blocks, threads>>>(x, out, n);
}
