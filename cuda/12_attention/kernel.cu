#include <cuda_runtime.h>
#include <cmath>

__global__ void scores_kernel(const float* q, const float* k, float* scores, int n, int d) {
  // TODO: fill scores[i][j] with dot(q[i], k[j]) / sqrt(d)
}

__global__ void softmax_rows(float* scores, int n) {
  // TODO: turn every row of scores into weights with a softmax that subtracts the row max first
}

__global__ void weighted_sum_kernel(const float* weights, const float* v, float* out, int n, int d) {
  // TODO: fill out[i][c] with the sum over j of weights[i][j] * v[j][c]
}

extern "C" void solve(const float* q, const float* k, const float* v, float* out, int n, int d) {
  // TODO: allocate an n by n scratch buffer with cudaMalloc
  // TODO: launch the three kernels in order, each with its own grid, then free the buffer
}
