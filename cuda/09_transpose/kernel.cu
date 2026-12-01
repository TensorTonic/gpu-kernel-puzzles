#include <cuda_runtime.h>

__global__ void transpose_kernel(const float* a, float* out, int rows, int cols) {
  // TODO: turn blockIdx and threadIdx (x and y) into a row and a column of a
  // TODO: copy a[row][col] to out[col][row], only when both indices are inside the matrix
}

extern "C" void solve(const float* a, float* out, int rows, int cols) {
  // TODO: build a 2D block and a 2D grid with dim3 that cover the matrix, then launch transpose_kernel
}
