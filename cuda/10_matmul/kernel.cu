#include <cuda_runtime.h>

__global__ void matmul_kernel(const float* a, const float* b, float* c, int m, int k, int n) {
  // TODO: turn blockIdx and threadIdx into the row and column of c that this thread owns
  // TODO: take the dot product of that row of a with that column of b and store it in c
}

extern "C" void solve(const float* a, const float* b, float* c, int m, int k, int n) {
  // TODO: build a 2D block and a 2D grid that cover the m by n output, then launch matmul_kernel
}
