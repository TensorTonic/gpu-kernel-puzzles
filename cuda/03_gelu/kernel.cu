#include <cuda_runtime.h>
#include <cmath>

__global__ void gelu_kernel(const float* x, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  // TODO: write 0.5 * x * (1 + erf(x / sqrt(2))) to out[i] with erff, only when i is inside the array
}

extern "C" void solve(const float* x, float* out, int n) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  gelu_kernel<<<blocks, threads>>>(x, out, n);
}
