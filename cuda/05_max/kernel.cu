#include <cuda_runtime.h>
#include <cmath>

#define THREADS 256

__global__ void block_max(const float* a, float* partial, int n) {
  __shared__ float cache[THREADS];
  int t = threadIdx.x;
  // TODO: load this thread's element into cache[t], with a padding value that can never win
  // TODO: halve the active range in a loop until cache[0] holds the block max
  // TODO: let one thread store the block max in partial[blockIdx.x]
}

extern "C" void solve(const float* a, float* out, int n) {
  // TODO: choose the grid, allocate one partial per block and launch block_max
  // TODO: take the max of the partials and write it to out[0]
}
