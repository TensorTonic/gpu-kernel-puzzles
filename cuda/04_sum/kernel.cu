#include <cuda_runtime.h>

#define THREADS 256

__global__ void block_sum(const float* a, float* partial, int n) {
  __shared__ float cache[THREADS];
  int t = threadIdx.x;
  // TODO: load this thread's element into cache[t], using 0 past the end of the array
  // TODO: halve the active range in a loop until cache[0] holds the block total
  // TODO: let one thread store the block total in partial[blockIdx.x]
}

extern "C" void solve(const float* a, float* out, int n) {
  // TODO: choose the grid, allocate one partial per block and launch block_sum
  // TODO: add the partials together and write the result to out[0]
}
