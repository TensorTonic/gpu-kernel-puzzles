#include <cuda_runtime.h>
#include <cmath>

__global__ void gelu_kernel(const float* x, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678118654752f));
}

extern "C" void solve(const float* x, float* out, int n) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  gelu_kernel<<<blocks, threads>>>(x, out, n);
}
