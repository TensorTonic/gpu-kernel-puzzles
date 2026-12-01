#include <cuda_runtime.h>
#include <cmath>

__global__ void softmax_rows(const float* x, float* out, int rows, int cols) {
  // TODO: find the max of this thread's row
  // TODO: sum exp(x - max) over the row
  // TODO: write exp(x - max) / sum for every element of the row
}

extern "C" void solve(const float* x, float* out, int rows, int cols) {
  // TODO: choose the grid and block sizes and launch softmax_rows
}
