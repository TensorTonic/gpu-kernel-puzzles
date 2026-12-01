#include <cuda_runtime.h>
#include <cmath>

__global__ void layer_norm_rows(const float* x, const float* gamma, const float* beta, float* out, int rows, int cols, float eps) {
  // TODO: compute the mean of this thread's row
  // TODO: compute the variance of the row around that mean
  // TODO: write (x - mean) / sqrt(var + eps) * gamma[j] + beta[j] for every column j
}

extern "C" void solve(const float* x, const float* gamma, const float* beta, float* out, int rows, int cols, float eps) {
  // TODO: choose the grid and block sizes and launch layer_norm_rows
}
